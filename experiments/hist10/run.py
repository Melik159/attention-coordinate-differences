"""Matched initializations, validation-only temperature selection and independent confirmation."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from experiments.hist09.model import LM,Shape,Attention,mask_for,norm_map,orthogonal,seed_for
from experiments.hist09.data import ROOT,sha,canon
from experiments.hist09.checks import functional
from experiments.hist09.run import atomic_json,hash_file,configure

GEOMETRIES={"standard":"A0","path":"H2024-N","spectral":"SPECTRAL-MATCH"}
GRID=(.5,1.,2.,4.,math.sqrt(40),10.)
RESULT=ROOT/"results/hist10"
PILOTS=tuple(range(21001,21004))

class MetricAttention(Attention):
    def __init__(self,shape,geometry,beta,seed):
        super().__init__(shape,GEOMETRIES[geometry],0,seed)
        self.geometry=geometry;self.beta=beta
        if geometry=="spectral":
            d=shape.depth
            L=np.diff(np.eye(d),axis=0);L=L.T@L
            for head in range(shape.heads):
                rng=np.random.default_rng(seed_for(f"HIST10/basis/{seed}/{head}"))
                u=orthogonal(rng,d);self.fixed[head].copy_(torch.from_numpy(u@L@u.T))
    def forward(self,x,valid,head_gate=None,details=False):
        s=self.shape;b,t,_=x.shape
        def project(p):return (x@p).reshape(b,t,s.heads,s.depth).transpose(1,2)
        q,k,v=(project(p) for p in (self.query,self.key,self.value))
        if self.geometry=="standard":z=(q@k.transpose(-1,-2))/math.sqrt(s.depth)
        elif self.geometry=="path":z=q.diff(dim=-1)@k.diff(dim=-1).transpose(-1,-2)/self.scale
        else:z=(q@self.fixed.to(q))@k.transpose(-1,-2)/self.scale
        z=z*self.beta;mask=mask_for(valid);prob=norm_map(z,mask);ctx=prob@v
        if head_gate is not None:ctx=ctx*head_gate[None,:,None,None]
        out=ctx.transpose(1,2).reshape(b,t,s.width)@self.out
        return out,((q,k,z,prob,mask,None) if details else None)

def model(geometry,beta,seed):
    s=Shape.make("diagnostic");m=LM(s,GEOMETRIES[geometry],seed)
    m.layers[0].attn=MetricAttention(s,geometry,beta,seed)
    return m

def order(seed,fresh):
    blocks=[]
    for epoch in range(20):
        permutation=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(512)
        blocks.append(permutation+(512*epoch if fresh else 0))
    return np.concatenate(blocks).reshape(320,32)

def inputs(work,task,pilot):
    meta=json.loads((RESULT/f"{task}-freeze.json").read_text())
    data={}
    with np.load(work/"data"/(task+".npz")) as f:
        for split in (("train","valid") if pilot else ("train","valid","test")):
            for key in ("x","y"):
                a=f[split+"_"+key];assert sha(a.tobytes())==meta["splits"][split][key]
                data[split+"_"+key]=torch.tensor(a,dtype=torch.long)
    return data

@torch.no_grad()
def document_losses(m,data,split):
    losses=[]
    for x,y in zip(data[split+"_x"].split(32),data[split+"_y"].split(32)):
        z=m(x);nll=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none")
        losses.append(nll.reshape(len(x),32).double().mean(1))
    result=torch.cat(losses).numpy()
    if not np.isfinite(result).all():raise FloatingPointError("nonfinite endpoint")
    return result

def path_for(work,stage,t,regime,seed,g,beta):
    return work/"runs"/stage/t/regime/str(seed)/(g+"-"+str(beta))

def fit(work,stage,task,regime,seed,g,beta,data,signature):
    dest=path_for(work,stage,task,regime,seed,g,beta);dest.mkdir(parents=True,exist_ok=True)
    end=dest/"run.json"
    if end.exists():
        prior=json.loads(end.read_text());assert prior["signature"]==signature
        return
    m=model(g,beta,seed);pre=functional(m,torch.device("cpu"))
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
    train_order=order(seed,regime=="fresh");il=torch.tensor(train_order)
    events=[];curves=[];tests={};seconds=0.
    for i,idx in enumerate(il,1):
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(data["train_x"][idx]).flatten(0,1),data["train_y"][idx].flatten())
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();seconds+=time.perf_counter()-start;events.append((float(loss.detach()),float(grad),seconds))
        if i%16==0:
            valid=float(document_losses(m,data,"valid").mean());curves.append([i,valid,seconds])
        if stage=="confirm" and i in (64,320):
            tests[str(i)]=document_losses(m,data,"test")
    np.savez_compressed(dest/"raw.npz",train=np.array(events),**tests)
    # Preserve final fitted weights and optimizer state for each confirmatory run.
    if stage=="confirm":
        torch.save({"model":m.state_dict(),"optimizer":opt.state_dict(),"step":320},dest/"final.pt")
    atomic_json(end,dict(stage=stage,task=task,regime=regime,seed=seed,geometry=g,beta=beta,signature=signature,
        order=sha(train_order.astype("<i8").tobytes()),targets=int(il.numel()*32),distinct=int(len(np.unique(train_order))),
        validation=curves,early_valid=float(np.mean([v for _,v,_ in curves[:4]])),test={s:float(v.mean()) for s,v in tests.items()},
        sha256=hash_file(dest/"raw.npz"),preflight=pre,training_seconds=seconds))

def key(t,e,g):return "/".join((t,e,g))
def select(work):
    chosen={};table=[]
    for t in ("tiny","wiki"):
        for e in ("repeat","fresh"):
            for g in GEOMETRIES:
                scores=[]
                for b in GRID:
                    rows=[json.loads((path_for(work,"pilot",t,e,s,g,b)/"run.json").read_text()) for s in PILOTS]
                    assert all(not x["test"] for x in rows)
                    v=float(np.mean([x["validation"][-1][1] for x in rows]))
                    scores.append((v,b));table.append(dict(corpus=t,regime=e,geometry=g,beta=b,mean_validation=v))
                chosen[key(t,e,g)]=min(scores)[1]
    result=dict(winners=chosen,candidates=table)
    path=RESULT/"selection.json"
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError("Changed temperature selection")
    atomic_json(path,result)

def main(work,stage,i,n):
    configure(1)
    if stage=="select":select(work);return
    winners=json.loads((RESULT/"selection.json").read_text())["winners"] if stage=="confirm" else {}
    jobs=[]
    for t in ("tiny","wiki"):
        for e in ("repeat","fresh"):
            for seed in (PILOTS if stage=="pilot" else range(31001,31001+(80 if t=="tiny" else 20))):
                for g in GEOMETRIES:
                    betas=GRID if stage=="pilot" else sorted({winners[key(t,e,g)]}|({1.} if g=="standard" else set()))
                    jobs.extend((t,e,seed,g,b) for b in betas)
    device=torch.device("cpu")
    data={}
    signatures={}
    for t,e,s,g,b in jobs[i::n]:
        if t not in data:
            data[t]=inputs(work,t,stage=="pilot")
            signatures[t]=sha(canon([hash_file(Path(__file__)),hash_file(RESULT/f"{t}-freeze.json"),hash_file(Path(__file__).with_name("PROTOCOL.md")),str(torch.__version__)]))
        fit(work,stage,t,e,s,g,b,data[t],signatures[t])
    print(stage,i,n,"finished",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path);p.add_argument("stage",choices=["pilot","select","confirm"])
    p.add_argument("--shard",default="0/1");a=p.parse_args();i,n=map(int,a.shard.split("/"));assert 0<=i<n
    main(a.work,a.stage,i,n)
