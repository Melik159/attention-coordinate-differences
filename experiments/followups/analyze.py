"""Pack anonymous per-case observations and replay the two language decisions."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.hist10.analyze import write_csv
from experiments.hist12.stress import OPS
from .stories import CONDITIONS, DRAWS

TS=tuple(range(41001,41031))
WS=tuple(range(52001,52011))


def pack(work,out):
    with np.load(work/"tiny/tiny.npz") as d: words=d["words"].sum(1)
    tiny=np.stack([np.load(work/f"tiny/tiny-{s}.npy") for s in TS])
    with np.load(work/"wiki/data.npz") as d: oov=d["oov"];groups=d["groups"]
    wiki=np.stack([np.load(work/f"wiki/wiki-{s}.npy") for s in WS])
    np.savez_compressed(out/"language-observations.npz",tiny=tiny,word_counts=words,wiki=wiki,previous_oov=oov,rows=groups)


def analyze(archive,out):
    with np.load(archive,allow_pickle=False) as z:
        ts=z["tiny"];words=z["word_counts"];wk=z["wiki"];oov=z["previous_oov"];groups=z["rows"]
    assert ts.shape==(30,4,4,len(words),2) and np.all(ts[...,0]<=DRAWS*words)
    assert wk.shape==(10,4,3,2,len(oov)) and wk.max()<=1
    out.mkdir(parents=True,exist_ok=True);rows=[];by_seed=[]
    summary=dict(tiny_stories=len(words),tiny_words=int(words.sum()),wiki_rows=len(np.unique(groups)),
                 wiki_words=len(groups),wiki_old_unknown=int(oov.sum()),tiny_contrasts=[],wiki_contrasts=[])
    for i,op in enumerate(OPS):
        for j,condition in enumerate(CONDITIONS):
            clean=ts[:,i,0,:,0].sum(1)
            hit=ts[:,i,j,:,0].sum(1);kept=ts[:,i,j,:,1].sum(1)
            per=hit/(DRAWS*words.sum())
            rows.append(dict(test="tiny",operator=op,condition=condition,subset="all",accuracy=per.mean(),
                             retention=np.mean(kept/clean),lost_share=(clean-kept).mean()/(DRAWS*words.sum()),
                             fixed_share=(hit-kept).mean()/(DRAWS*words.sum())))
            for seed,a in zip(TS,per):by_seed.append(dict(test="tiny",seed=seed,operator=op,condition=condition,subset="all",accuracy=a))
        for j,condition in enumerate(("clean","smooth","shuffled")):
            for name,mask in (("all",np.ones(len(oov),bool)),("previous_oov",oov),("previous_known",~oov)):
                per=wk[:,i,j][:,:,mask].mean((1,2))
                rows.append(dict(test="wiki",operator=op,condition=condition,subset=name,accuracy=per.mean(),retention="",lost_share="",fixed_share=""))
                for seed,a in zip(WS,per):by_seed.append(dict(test="wiki",seed=seed,operator=op,condition=condition,subset=name,accuracy=a))
    rng=np.random.default_rng(130904);ns,nd=len(TS),len(words)
    sw=rng.multinomial(ns,np.full(ns,1/ns),size=2000)
    dw=rng.multinomial(nd,np.full(nd,1/nd),size=2000)
    denom=DRAWS*ns*(dw@words)
    path=OPS.index("path");main=CONDITIONS.index("smooth")
    for comparator in ("standard","ye","center","path_shuffled"):
        i,j=(path,CONDITIONS.index("shuffled")) if comparator=="path_shuffled" else (OPS.index(comparator),main)
        diff=ts[:,path,main,:,0].astype(float)-ts[:,i,j,:,0]
        changes=np.einsum("bi,ij,bj->b",sw,diff,dw,optimize=True)/denom
        summary["tiny_contrasts"].append(dict(comparator=comparator,delta=float(diff.sum()/(ns*DRAWS*words.sum())),
                                             lower_family95=float(np.quantile(changes,.05/4))))
    for comparator in ("standard","ye","center"):
        diff=(wk[:,path,1].astype(float)-wk[:,OPS.index(comparator),1]).mean((1,2))
        se=diff.std(ddof=1)/np.sqrt(len(WS));d=diff.mean()
        summary["wiki_contrasts"].append(dict(comparator=comparator,delta=d,low95=d-t.ppf(.975,9)*se,
                                             high95=d+t.ppf(.975,9)*se,lower_family95=d-t.ppf(1-.05/3,9)*se))
    for task in ("tiny","wiki"):
        summary[task+"_decision"]="SUPPORTED" if all(r["lower_family95"]>.01 for r in summary[task+"_contrasts"]) else "NOT_CONFIRMED"
    write_csv(out/"language-means.csv",rows);write_csv(out/"language-seeds.csv",by_seed)
    (out/"language-decisions.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("--pack",type=Path,help="Collect fresh measurements from a local run")
    p.add_argument("--archive",type=Path,help="Read a previously packed observation archive")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.pack:pack(a.pack,a.output)
    analyze(a.archive or a.output/"language-observations.npz",a.output)
