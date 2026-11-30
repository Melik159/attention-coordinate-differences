"""Exact greedy full-word decoding, including alternative segmentations of the same word."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from experiments.hist09.run import configure
from experiments.hist12 import stress
from .common import OPS, projected, sha, signs
from .wiki import END, SEEDS, make


def advance(piece, built, target):
    """Return (new prefix, match status); None means that more model output is needed."""
    terminal=piece.endswith(END)
    fragment=piece[:-len(END)] if terminal else piece
    text=built+fragment
    if not fragment or not target.startswith(text):return text,False
    if terminal:return text,text==target
    return text,None if len(text)<len(target) else False


@torch.inference_mode()
def greedy(net,op,beta,contexts,targets,pieces,field,calibration,profile):
    correct=np.zeros(len(contexts),dtype=np.uint8)
    for start in range(0,len(contexts),48):
        end=min(start+48,len(contexts))
        active=np.arange(start,end)
        ids=contexts[start:end].clone()
        lens=(ids!=0).sum(1)
        built=[""]*len(active)
        dropped=torch.zeros(len(active),dtype=torch.long)
        while len(active):
            if field is None:
                logits=net(ids)
            else:
                base=field[:,active]
                index=(dropped[:,None]+torch.arange(ids.shape[1]))[None,:,None,:,None]
                noise=base.gather(3,index.expand(2,-1,2,-1,1))
                logits=projected(net,op,beta,ids,noise,calibration,profile,1.)
            selection=logits[torch.arange(len(ids)),lens-1].argmax(-1).tolist()
            keep=[];prefixes=[]
            for j,token in enumerate(selection):
                if token<4:continue
                prefix,done=advance(pieces[token],built[j],targets[active[j]])
                if done is True:correct[active[j]]=1
                if done is None:
                    keep.append(j);prefixes.append(prefix)
            if not keep:break
            ids=ids[keep].clone();lens=lens[keep];dropped=dropped[keep]
            full=lens==ids.shape[1]
            ids[full,:-1]=ids[full,1:].clone();lens[full]-=1;dropped[full]+=1
            ids[torch.arange(len(ids)),lens]=torch.tensor(selection)[keep]
            lens+=1;active=active[keep];built=prefixes
    return correct


def run(work,seed):
    with np.load(work/"data.npz",allow_pickle=False) as z:
        contexts=torch.from_numpy(z["contexts"]);targets=z["targets"]
        val=torch.from_numpy(z["valid_x"])
        assert sha(z["contexts"].tobytes())==json.loads((work/"freeze.json").read_text())["hashes"]["contexts"]
    tok=Tokenizer.from_file(str(work/"tokenizer.json"));pieces=[tok.id_to_token(i) for i in range(1024)]
    selected=json.loads((work/"selection.json").read_text())["winners"]
    def load(op):
        beta=selected[op]
        net=make(op,beta,seed);net.load_state_dict(torch.load(work/"confirm"/f"{op}-{seed}-{beta}"/"weights.pt",weights_only=True))
        return net.eval()
    with torch.no_grad():calibration=stress.validation_rms(load("standard"),val)
    profiles=stress.profiles()
    fields=[signs(130902,j,len(contexts),32+max(map(len,targets))) for j in range(2)]
    counts=np.empty((len(OPS),3,2,len(contexts)),dtype=np.uint8)
    for i,op in enumerate(OPS):
        model=load(op)
        counts[i,0]=greedy(model,op,selected[op],contexts,targets,pieces,None,calibration,None)
        for j,mode in enumerate(("slow","scramble"),1):
            for d,field in enumerate(fields):
                counts[i,j,d]=greedy(model,op,selected[op],contexts,targets,pieces,field,calibration,profiles[mode])
    np.save(work/f"wiki-{seed}.npy",counts)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path);p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1)
    a=p.parse_args();configure(1)
    for seed in SEEDS[a.shard::a.shards]:run(a.work,seed)
