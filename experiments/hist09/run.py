"""Deterministic paired training, append-only JSONL with checkpoint-boundary recovery."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from torch.nn import functional as F
from .data import ROOT,canon,sha,load
from .model import LM,Shape,SEEDS,CORE,CAUSES,CONTINUE,SPECIAL,SCALE,counts,flops_per_sequence
from .checks import diagnostics,functional,engine_hash


def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+"\n");os.replace(tmp,path)


def checkpoint(path,state):
    temp=path.with_suffix(".tmp")
    torch.save(state,temp);os.replace(temp,path)


def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()


def sync(device):
    if device.type=="cuda":torch.cuda.synchronize(device)


def hardware(device):
    return torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu"


def plan(profiles,tasks):
    jobs=[]
    for profile in profiles:
        for task in tasks:
            if profile=="diagnostic":
                for seed in SEEDS:
                    for v in CORE+(list(CAUSES) if seed in SEEDS[:5] else []):
                        jobs.append((profile,task,v,seed,10 if v in CONTINUE else 1))
            elif profile=="heads":
                jobs.extend((profile,task,v,seed,1) for seed in SEEDS[:5] for v in SPECIAL)
            else:
                jobs.extend((profile,task,v,seed,1) for seed in SEEDS[:3] for v in SCALE)
    return jobs


def tensors(cache,task):
    meta,arrays=load(cache,task)
    return meta,{k:torch.from_numpy(v) for k,v in arrays.items()}


@torch.no_grad()
def evaluate(model,x,y,dev,gates=None):
    model.eval();all_losses=[]
    for i in range(0,len(x),32):
        xx=x[i:i+32].to(dev);yy=y[i:i+32].to(dev)
        z=model(xx,gates=gates)
        losses=F.cross_entropy(z.transpose(1,2),yy,reduction="none").double()
        all_losses.append(losses.cpu().numpy())
    loss=np.concatenate(all_losses)
    target=y.numpy();ok=target!=0;known=target>1;unknown=target==1
    nll=float(loss[ok].mean())
    if not np.isfinite(loss).all():raise FloatingPointError("Nonfinite held-out losses")
    return dict(nll=nll,perplexity=math.exp(nll),tokens=int(ok.sum()),known_nll=float(loss[known].mean()),
                unknown_nll=float(loss[unknown].mean()) if unknown.any() else None,unknown_tokens=int(unknown.sum()),
                positions=loss.mean(0).tolist()),loss.sum(1)


def product_digest(arrays):
    h=hashlib.sha256()
    for t in arrays:h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(cache,out,meta,arrays,gate,profile,task,v,seed,multiple,dev,interrupt_at=0):
    if gate["engine"]!=engine_hash() or gate["profile"]!=profile or v not in gate["rows"] or gate["device"]!=str(dev):
        raise ValueError("Missing signed graph gate for this model and device")
    s=Shape.make(profile,meta["vocab_size"]);model=LM(s,v,seed).to(dev)
    root=out/profile/task/v/str(seed);root.mkdir(parents=True,exist_ok=True)
    core=dict(task=task,profile=profile,mode=v,seed=seed,engine=gate["engine"],data=sha(canon(meta)),device=str(dev),
              hardware=hardware(dev),torch=str(torch.__version__),batch=32,unit_tokens=65536)
    signature=sha(canon(core));target=64*multiple
    with (root/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return train_locked(root,model,arrays,core,signature,target,dev,interrupt_at)


def train_locked(root,model,arrays,core,signature,target,dev,interrupt_at):
    latest=root/"latest.pt";summary=root/"summary.json";journal=root/"events.jsonl"
    if summary.exists():
        old=json.loads(summary.read_text())
        if old["signature"]!=signature:raise ValueError("Incompatible run already exists")
        if old["step"]>=target:
            if hash_file(latest)!=old["checkpoint_sha256"]:raise ValueError("Checkpoint hash mismatch")
            return old
    s=model.s;v=model.variant;seed=core["seed"]
    initial={"embed":product_digest([model.embed]),"qk":product_digest([p for layer in model.layers for p in (layer.attn.query,layer.attn.key)]),
             "common_values":product_digest([layer.attn.value for layer in model.layers])}
    probe=arrays["valid_x"][:4].to(dev)
    pre=functional(model,dev)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003,weight_decay=0 if v.startswith("WD0-") else .01)
    checks={};step=0;seconds=0.;nll_sum=0.;seen=0;previous_order="";offset=0;peak_gpu=0
    proc=psutil.Process();peak_rss=proc.memory_info().rss;threshold=4.5 if core["task"]=="tiny" else 4.
    first_cross=None
    if latest.exists():
        saved=torch.load(latest,map_location="cpu",weights_only=True)
        if saved["signature"]!=signature:raise ValueError("Incompatible partial checkpoint")
        model.load_state_dict(saved["model"]);optimizer.load_state_dict(saved["optimizer"])
        step=saved["step"];seconds=saved["seconds"];seen=saved["seen"];nll_sum=saved["nll_sum"]
        previous_order=saved["order"];offset=saved["offset"];checks=saved["checks"]
        peak_rss=saved["peak_rss"];peak_gpu=saved["peak_gpu"];first_cross=saved["first_cross"]
    elif journal.exists():
        # An interruption before the very first checkpoint has no committed steps.
        offset=0
    if dev.type=="cuda":torch.cuda.reset_peak_memory_stats(dev)
    fn=flops_per_sequence(s,v)
    with journal.open("a+b") as log:
        if log.seek(0,2)<offset:raise ValueError("Journal truncated before the recorded checkpoint")
        log.truncate(offset)
        def emit(ev):
            log.write(canon(ev)+b"\n");log.flush()
        if step==0:emit(dict(event="start",**core,signature=signature,initialization=initial,
                             diagnostics=diagnostics(model,probe),preflight=pre))
        last_epoch=-1;order=None
        while step<target:
            epoch,within=divmod(step,32)
            if last_epoch!=epoch:
                order=np.random.default_rng(seed+10007*epoch).permutation(len(arrays["train_x"]));last_epoch=epoch
            ix=order[within*32:(within+1)*32]
            x=arrays["train_x"][ix].to(dev);y=arrays["train_y"][ix].to(dev)
            before=time.perf_counter();sync(dev);before=time.perf_counter()
            model.train();optimizer.zero_grad(set_to_none=True);z=model(x)
            loss=F.cross_entropy(z.flatten(0,1),y.flatten())
            loss.backward()
            qnorm=math.sqrt(sum(float(layer.attn.query.grad.detach().norm())**2 for layer in model.layers if layer.attn.query.grad is not None))
            knorm=math.sqrt(sum(float(layer.attn.key.grad.detach().norm())**2 for layer in model.layers if layer.attn.key.grad is not None))
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            optimizer.step();sync(dev);dt=time.perf_counter()-before
            val=float(loss.detach());nt=int(y.count_nonzero())
            if nt!=1024 or not math.isfinite(val):raise ValueError("Wrong target budget or nonfinite loss")
            previous_order=sha(bytes.fromhex(previous_order)+ix.astype("<i8").tobytes())
            seconds+=dt;seen+=nt;nll_sum+=val*nt;step+=1
            peak_rss=max(peak_rss,proc.memory_info().rss)
            if dev.type=="cuda":peak_gpu=max(peak_gpu,torch.cuda.max_memory_allocated(dev))
            emit(dict(event="update",step=step,tokens=seen,train_batch_nll=val,gradient_norm=norm,query_grad=qnorm,key_grad=knorm,
                      seconds_step=dt,training_seconds=seconds,flops_est=step*32*3*fn,order=previous_order))
            if step%32==0:
                valid,_=evaluate(model,arrays["valid_x"],arrays["valid_y"],dev)
                if first_cross is None and valid["nll"]<=threshold:first_cross=dict(step=step,seconds=seconds,tokens=seen)
                emit(dict(event="validation",step=step,tokens=seen,training_seconds=seconds,flops_est=step*32*3*fn,
                          validation=valid,time_to_threshold=first_cross))
                if step in (64,192,640):
                    train,_=evaluate(model,arrays["train_x"],arrays["train_y"],dev)
                    test,rows=evaluate(model,arrays["test_x"],arrays["test_y"],dev)
                    np.save(root/f"test-{step}.npy",rows,allow_pickle=False)
                    diag=diagnostics(model,probe)
                    post=functional(model,dev)
                    ablations={}
                    if s.profile=="heads":
                        g=torch.ones(s.layers,model.physical,device=dev)
                        for l in range(s.layers):
                            for j in range(model.physical):
                                g.fill_(1);g[l,j]=0
                                m,_=evaluate(model,arrays["test_x"],arrays["test_y"],dev,g)
                                ablations[f"L{l}H{j}"]=m["nll"]-test["nll"]
                            g.fill_(1);g[l]=0
                            m,_=evaluate(model,arrays["test_x"],arrays["test_y"],dev,g)
                            ablations[f"L{l}"]=m["nll"]-test["nll"]
                    record=dict(step=step,tokens=seen,train=train,valid=valid,test=test,online_training_nll=nll_sum/seen,
                        training_seconds=seconds,tokens_per_second=seen/seconds,flops_est=step*32*3*fn,order=previous_order,
                        peak_rss=peak_rss,peak_vram=peak_gpu if dev.type=="cuda" else None,threshold=threshold,first_cross=first_cross,
                        ablation_nll_change=ablations,test_rows_sha256=hash_file(root/f"test-{step}.npy"))
                    checks[str(step)]=record
                    emit(dict(event="milestone",**record,diagnostics=diag,postflight=post))
                os.fsync(log.fileno())
                state=dict(signature=signature,model=model.state_dict(),optimizer=optimizer.state_dict(),
                      step=step,seconds=seconds,seen=seen,nll_sum=nll_sum,order=previous_order,offset=log.tell(),checks=checks,
                      peak_rss=peak_rss,peak_gpu=peak_gpu,first_cross=first_cross)
                checkpoint(latest,state)
                if step in (64,192,640):
                    path=root/f"step-{step}.pt"
                    if not path.exists():
                        try:os.link(latest,path)
                        except OSError:
                            import shutil;shutil.copyfile(latest,path)
                if interrupt_at==step:raise InterruptedError("requested restart verification")
    result=dict(**core,signature=signature,step=step,params=counts(s,v)[0],trainable=counts(s,v)[1],milestones=checks,
          initialization=initial,finite_updates=step,checkpoint_sha256=hash_file(latest),events_sha256=hash_file(journal))
    atomic_json(summary,result)
    return result


def configure(threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--gates",type=Path,required=True)
    p.add_argument("--profiles",nargs="+",default=["diagnostic","heads","1m"]);p.add_argument("--tasks",nargs="+",default=["tiny","wiki"])
    p.add_argument("--modes",nargs="+");p.add_argument("--seeds",type=int,nargs="+");p.add_argument("--max-multiple",choices=[1,3,10],type=int,default=10)
    p.add_argument("--shard",default="0/1");p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=1)
    args=p.parse_args();configure(args.threads);dev=torch.device(args.device);i,n=map(int,args.shard.split("/"))
    if not 0<=i<n:raise ValueError("Invalid shard")
    jobs=[j for j in plan(args.profiles,args.tasks) if (args.modes is None or j[2] in args.modes) and (args.seeds is None or j[3] in args.seeds)]
    arr={};gates={}
    for profile,task,v,seed,m in jobs[i::n]:
        if task not in arr:arr[task]=tensors(args.cache,task)
        if profile not in gates:gates[profile]=json.loads((args.gates/(profile+".json")).read_text())
        row=fit(args.cache,args.out,*arr[task],gates[profile],profile,task,v,seed,min(m,args.max_multiple),dev)
        print(profile,task,v,seed,row["step"],row["milestones"][str(row["step"])]["valid"]["nll"],flush=True)
