"""Train the centered dot-product competitor with the HIST-11 clean training budget."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from experiments.hist09.data import ROOT, canon, sha
from experiments.hist09.checks import functional
from experiments.hist09.model import Attention, LM, Shape, mask_for, norm_map
from experiments.hist09.run import configure, atomic_json, checkpoint, hash_file
from experiments.hist11 import run as old
from experiments.hist10 import run as base

RESULT = ROOT / "results/hist12"


class Centered(Attention):
    def __init__(self, shape, beta, seed):
        super().__init__(shape, "RANK-MATCH", 0, seed)
        self.beta=beta

    def forward(self, x, valid, head_gate=None, details=False):
        b,t,w=x.shape
        def project(p):
            return (x@p).reshape(b,t,self.shape.heads,self.shape.depth).transpose(1,2)
        q,k,v=(project(p) for p in (self.query,self.key,self.value))
        cq=q-q.mean(-1,keepdim=True)
        ck=k-k.mean(-1,keepdim=True)
        z=(cq@ck.transpose(-1,-2))/math.sqrt(self.shape.depth-1)*self.beta
        mask=mask_for(valid);probs=norm_map(z,mask);ctx=probs@v
        if head_gate is not None:
            ctx=ctx*head_gate[None,:,None,None]
        out=ctx.transpose(1,2).reshape(b,t,w)@self.out
        return out, ((q,k,z,probs,mask,None) if details else None)


def make_center(beta,seed):
    shape=Shape.make("diagnostic")
    model=LM(shape,"RANK-MATCH",seed)
    model.layers[0].attn=Centered(shape,beta,seed)
    return model


def directory(work,stage,task,seed,beta):
    return work/"control"/stage/task/str(seed)/str(beta)


def fit(dest,data,stage,task,seed,beta,signature):
    receipt=dest/"run.json"
    if receipt.exists():
        r=json.loads(receipt.read_text())
        assert r["signature"]==signature
        if stage=="confirm":assert r["checkpoint"]==hash_file(dest/"step-320.pt")
        return
    dest.mkdir(parents=True,exist_ok=True)
    net=make_center(beta,seed)
    graph=functional(net,torch.device("cpu"))
    ref=old.model("standard",1.,seed)
    for name,p in ref.named_parameters():assert torch.equal(p,dict(net.named_parameters())[name])
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule=base.order(seed,True)
    train=[];valid=[]
    for step,idx in enumerate(torch.from_numpy(schedule),1):
        opt.zero_grad(set_to_none=True)
        logits=net(data["train_x"][idx])
        loss=F.cross_entropy(logits.flatten(0,1),data["train_y"][idx].flatten())
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();train.append([float(loss.detach()),float(grad)])
        if step%16==0:
            valid.append([step,float(base.document_losses(net,data,"valid").mean())])
    cp=None
    if stage=="confirm":
        f=dest/"step-320.pt"
        checkpoint(f,dict(model=net.state_dict(),optimizer=opt.state_dict(),step=320))
        cp=hash_file(f)
    np.savez_compressed(dest/"raw.npz",train=np.asarray(train))
    atomic_json(receipt,dict(beta=beta,seed=seed,corpus=task,signature=signature,graph=graph,checkpoint=cp,
                             raw=hash_file(dest/"raw.npz"),validation=valid,
                             order=sha(schedule.astype("<i8").tobytes()),targets=327680))


def main(stage,work,previous,shard):
    configure(1)
    if stage=="check":
        out={}
        for b in base.GRID:
            out[str(b)]=functional(make_center(b,41001),torch.device("cpu"),trace=True)
        atomic_json(RESULT/"center-graph.json",out)
        return
    if stage=="select":
        choices={};rows=[]
        for t in old.CORPORA:
            table=[]
            for b in base.GRID:
                values=[json.loads((directory(work,"pilot",t,s,b)/"run.json").read_text())["validation"][-1][1] for s in base.PILOTS]
                table.append((float(np.mean(values)),b))
                rows.append(dict(corpus=t,beta=b,validation=values))
            choices[t]=min(table)[1]
        old.seal(RESULT/"center-selection.json",dict(winners=choices,candidates=rows))
        return
    pilot=stage=="pilot"
    choices={} if pilot else json.loads((RESULT/"center-selection.json").read_text())["winners"]
    jobs=[(t,s,b) for t in old.CORPORA for s in (base.PILOTS if pilot else old.SEEDS)
          for b in (base.GRID if pilot else (choices[t],))]
    i,n=map(int,shard.split("/"));assert 0<=i<n
    datasets={}
    for t,s,b in jobs[i::n]:
        if t not in datasets:datasets[t]=base.inputs(previous,t,True)
        signature=sha(canon([hash_file(Path(__file__)),hash_file(Path(__file__).with_name("PROTOCOL.md")),
                             hash_file(base.RESULT/f"{t}-freeze.json"),torch.__version__,stage,t,s,b]))
        fit(directory(work,stage,t,s,b),datasets[t],stage,t,s,b,signature)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("check","pilot","select","confirm"))
    p.add_argument("work",type=Path);p.add_argument("hist10",type=Path);p.add_argument("--shard",default="0/1")
    a=p.parse_args();main(a.stage,a.work,a.hist10,a.shard)
