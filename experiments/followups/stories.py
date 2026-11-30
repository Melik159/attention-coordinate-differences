"""Score the frozen paired models on independent stories and independent draws."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from experiments.hist09.run import configure
from experiments.hist12 import stress
from .common import OPS, fresh_tiny, projected, sha, signs

CONDITIONS=("clean","smooth_quarter","smooth","shuffled")
DRAWS=4

@torch.inference_mode()
def score(work,h10,h11,h12,seed):
    receipt=json.loads((work/"tiny-freeze.json").read_text())
    with np.load(work/"tiny.npz") as ar:
        for k,digest in receipt["sha256"].items():
            assert sha(ar[k].tobytes())==digest
        x,y,words=[torch.from_numpy(ar[k]) for k in ("x","y","words")]
    _,_,validation,_=stress.inputs(h10,h11,"tiny")
    std=stress.state(h12,h11,"tiny",seed,"standard")[0]
    calibration=stress.validation_rms(std,validation)
    profiles=stress.profiles()
    noise=[signs(130901,j,len(x)) for j in range(DRAWS)]
    result=np.zeros((len(OPS),len(CONDITIONS),len(x),2),dtype=np.uint16)
    for oi,op in enumerate(OPS):
        net,beta,_,_=stress.state(h12,h11,"tiny",seed,op)
        for begin in range(0,len(x),32):
            sl=slice(begin,begin+32)
            ids=x[sl]; eligible=words[sl] & (y[sl]>3)
            clean=(net(ids).argmax(-1)==y[sl]) & eligible
            result[oi,0,sl,:]=clean.sum(1).numpy()[:,None]*DRAWS
            for ci,(mode,a) in enumerate((("slow",.25),("slow",1.),("scramble",1.)),1):
                for field in noise:
                    logits=projected(net,op,beta,ids,field[:,sl],calibration,profiles[mode],a)
                    correct=(logits.argmax(-1)==y[sl]) & eligible
                    result[oi,ci,sl]+=torch.stack((correct.sum(1),(correct&clean).sum(1)),1).numpy().astype(np.uint16)
    np.save(work/f"tiny-{seed}.npy",result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","score"])
    for a in ("work","raw","h10","h11","h12"):p.add_argument(a,type=Path)
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1)
    a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.stage=="prepare":fresh_tiny(a.raw,a.work)
    else:
        configure(1)
        for seed in stress.old.SEEDS[a.shard::a.shards]:
            score(a.work,a.h10,a.h11,a.h12,seed)
