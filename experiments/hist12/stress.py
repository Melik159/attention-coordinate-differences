"""Score equal-energy interventions on the actual projections of frozen language models."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.hist09.data import sha,canon
from experiments.hist09.model import mask_for,norm_map
from experiments.hist09.run import atomic_json,configure,hash_file
from .control import RESULT,base,old,make_center,directory

OPS=("standard","ye","path","center")
PROFILES=("uniform","slow","scramble","fast","isotropic")
AMPLITUDES=(.25,1.)
DRAWS=2
PERM=(3,0,6,1,5,2,7,4)


def profiles(dtype=torch.float32):
    x=(torch.arange(8,dtype=torch.float64)+.5)*math.pi/8
    def unit(w):return (w/w.square().mean().sqrt()).to(dtype)
    slow=unit(x.cos())
    return {"uniform":torch.ones(8,dtype=dtype),"slow":slow,"scramble":slow[list(PERM)],"fast":unit((7*x).cos())}


def fields(task,size):
    result=[]
    for draw in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([20261130,12,old.CORPORA.index(task),draw]))
        shape=(2,size,2,32,1)
        signs=torch.from_numpy((2*rng.integers(0,2,size=shape,dtype=np.int8)-1).astype(np.float32))
        iso=torch.from_numpy(rng.standard_normal((*shape[:-1],8),dtype=np.float32))
        iso=iso/iso.square().mean(-1,keepdim=True).sqrt()
        erase=torch.from_numpy(rng.random((size,32))<.15)
        result.append((signs,iso,erase))
    return result


def state(work,hist11,task,seed,op):
    if op=="center":
        b=json.loads((RESULT/"center-selection.json").read_text())["winners"][task]
        loc=directory(work,"confirm",task,seed,b)
        checkpoint_hash=json.loads((loc/"run.json").read_text())["checkpoint"]
        net=make_center(b,seed)
    else:
        b=json.loads((old.RESULTS/"selection.json").read_text())["winners"][task][op]
        loc=base.path_for(hist11,"confirm",task,"fresh",seed,op,b)
        checkpoint_hash=json.loads((loc/"run.json").read_text())["checkpoints"]["step-320.pt"]
        net=old.model(op,b,seed)
    file=loc/"step-320.pt"
    assert hash_file(file)==checkpoint_hash
    obj=torch.load(file,weights_only=True,map_location="cpu")
    assert obj["step"]==320
    net.load_state_dict(obj["model"]);net.eval()
    return net,b,checkpoint_hash,loc


def project(net,ids):
    assert not net.s.residual and net.s.layers==1
    x=F.embedding(ids,net.embed)+net.pos[:ids.shape[1]].to(net.embed)
    a=net.layers[0].attn
    def each(weight):
        return (x@weight).reshape(len(ids),ids.shape[1],net.s.heads,net.s.depth).transpose(1,2)
    return each(a.query),each(a.key),each(a.value)


def predict(net,op,beta,q,k,v,valid):
    b,h,t,d=q.shape
    if op=="center":
        q=q-q.mean(-1,keepdim=True);k=k-k.mean(-1,keepdim=True)
    if op=="path":
        z=q.diff(dim=-1)@k.diff(dim=-1).transpose(-1,-2)/math.sqrt(6*d-8)
    else:
        z=q@k.transpose(-1,-2)/math.sqrt(d-1 if op=="center" else d)
    p=norm_map(z*beta,mask_for(valid))
    a=net.layers[0].attn
    if op=="ye":
        lam=(a.lambda_q1@a.lambda_k1).exp()-(a.lambda_q2@a.lambda_k2).exp()+a.lambda_init
        wide=v.transpose(1,2).reshape(b,t,h//2,2*d).transpose(1,2)
        ctx=(p[:,::2]-lam*p[:,1::2])@wide
        ctx=ctx*torch.rsqrt(ctx.square().mean(-1,keepdim=True)+1e-5)*a.rms_gain*(1-a.lambda_init)
    else:
        ctx=p@v
    x=ctx.transpose(1,2).reshape(b,t,h*d)@a.out
    return (x*valid[:,:,None])@net.readout+net.bias


def measure(output,clean,y,answer):
    loss=F.cross_entropy(output.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
    return torch.stack((loss.double().mean(1),(output.argmax(-1)!=answer).double().mean(1),
                       (output-clean).abs().amax((1,2)).double()),-1).numpy()


def validation_rms(net,ids):
    q,k,_=project(net,ids)
    keep=(ids!=0)[:,None,:,None]
    denom=keep.sum()*q.shape[-1]
    return [((z.double().square()*keep).sum((0,2,3))/denom).sqrt().float().reshape(1,-1,1,1) for z in (q,k)]


def inputs(hist10,hist11,task):
    mark=json.loads((old.RESULTS/f"{task}-test.json").read_text())
    prev=json.loads((base.RESULT/f"{task}-freeze.json").read_text())
    with np.load(hist11/f"{task}-test.npz") as z:
        assert all(sha(z[k].tobytes())==mark[k] for k in ("test_x","test_y"))
        x,y=[torch.from_numpy(z[k].astype(np.int64)) for k in ("test_x","test_y")]
    with np.load(hist10/"data"/f"{task}.npz") as z:
        val=z["valid_x"]
        assert sha(val.tobytes())==prev["splits"]["valid"]["x"]
    return x,y,torch.from_numpy(val.astype(np.int64)),fields(task,len(x))


@torch.inference_mode()
def evaluate(work,hist11,task,seed,data):
    dest=work/"stress"/task/str(seed);dest.mkdir(parents=True,exist_ok=True)
    x,y,val,noise=data
    basis=profiles()
    standard,_,_,_=state(work,hist11,task,seed,"standard")
    qr,kr=validation_rms(standard,val)
    for op in OPS:
        model,beta,checkpoint_hash,loc=state(work,hist11,task,seed,op)
        signature=sha(canon([checkpoint_hash,hash_file(Path(__file__)),hash_file(Path(__file__).with_name("PROTOCOL.md"))]))
        receipt=dest/(op+".json");path=dest/(op+".npz")
        if receipt.exists():
            prior=json.loads(receipt.read_text())
            assert prior["signature"]==signature and hash_file(path)==prior["raw"]
            continue
        obs={"clean":np.empty((1,len(x),3))}
        for name in ["erase"]+[f"{s}_{a}" for s in PROFILES for a in AMPLITUDES]:
            obs[name]=np.empty((DRAWS,len(x),3))
        error=0.;erased=[0]*DRAWS
        for start in range(0,len(x),32):
            sl=slice(start,start+32)
            ids,target=x[sl],y[sl];valid=ids!=0
            q,k,v=project(model,ids)
            reference=model(ids)
            clean=predict(model,op,beta,q,k,v,valid)
            error=max(error,float((clean-reference).abs().max()))
            torch.testing.assert_close(clean,reference,atol=3e-5,rtol=1e-5)
            answer=reference.argmax(-1)
            obs["clean"][0,sl]=measure(reference,reference,target,answer)
            for j,(sign,iso,erase) in enumerate(noise):
                eligible=(ids>3)&erase[sl]
                erased[j]+=int(eligible.sum())
                obs["erase"][j,sl]=measure(model(ids.masked_fill(eligible,1)),reference,target,answer)
                for s in PROFILES:
                    u=sign[:,sl]*(iso[:,sl] if s=="isotropic" else basis[s])
                    for a in AMPLITUDES:
                        corrupted=predict(model,op,beta,q+a*qr*u[0],k+a*kr*u[1],v,valid)
                        obs[f"{s}_{a}"][j,sl]=measure(corrupted,reference,target,answer)
        assert all(np.isfinite(a).all() for a in obs.values())
        if op!="center":
            with np.load(loc/"raw.npz") as raw:np.testing.assert_array_equal(raw["320"],obs["clean"][0,:,0])
        if op in ("center","path"):
            assert obs["uniform_1.0"][:,:,2].max()<1e-3
        np.savez_compressed(path,**obs)
        atomic_json(receipt,dict(op=op,task=task,seed=seed,beta=beta,checkpoint=checkpoint_hash,signature=signature,
                                raw=hash_file(path),clean_parity=error,query_rms=qr.flatten().tolist(),key_rms=kr.flatten().tolist(),
                                erased=erased,eligible=int((x>3).sum()),test_rows=len(x)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path);p.add_argument("hist10",type=Path);p.add_argument("hist11",type=Path)
    p.add_argument("--shard",default="0/1");a=p.parse_args()
    configure(1);i,n=map(int,a.shard.split("/"));assert 0<=i<n
    cache={}
    jobs=[(t,s) for t in old.CORPORA for s in old.SEEDS]
    for t,s in jobs[i::n]:
        if t not in cache:cache[t]=inputs(a.hist10,a.hist11,t)
        evaluate(a.work,a.hist11,t,s,cache[t])
