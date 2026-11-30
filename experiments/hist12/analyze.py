"""Aggregate the full intervention matrix and test the prospectively fixed conjunctions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

from experiments.hist09.run import hash_file
from experiments.hist10.analyze import write_csv
from experiments.hist11.analyze import holm, interval
from .stress import RESULT, OPS, PROFILES, AMPLITUDES, DRAWS, old

CONDITIONS=("clean","erase",*(f"{profile}_{a}" for profile in PROFILES for a in AMPLITUDES))
MARGIN=.010


def p_greater(x):
    sd=float(np.std(x,ddof=1))
    if sd==0:
        return float(np.mean(x)<=MARGIN)
    return float(t.sf((np.mean(x)-MARGIN)/(sd/np.sqrt(len(x))),len(x)-1))


def analyze(work,out):
    out.mkdir(exist_ok=True,parents=True)
    series=defaultdict(list)
    individual=[];means=[];contrasts=[];parts=[]
    totals=dict(models=0,document_evaluations=0,max_clean_parity=0.,max_uniform_prediction_change={})
    for corpus in old.CORPORA:
        rows=json.loads((old.RESULTS/f"{corpus}-test.json").read_text())["rows"]
        for seed in old.SEEDS:
            folder=work/"stress"/corpus/str(seed)
            calibration=None
            for op in OPS:
                r=json.loads((folder/(op+".json")).read_text());file=folder/(op+".npz")
                assert r["op"]==op and r["seed"]==seed and r["task"]==corpus and r["test_rows"]==rows
                assert hash_file(file)==r["raw"]
                scales=(r["query_rms"],r["key_rms"],r["erased"],r["eligible"])
                if calibration is None:calibration=scales
                assert calibration==scales
                totals["models"]+=1
                totals["max_clean_parity"]=max(totals["max_clean_parity"],r["clean_parity"])
                with np.load(file) as z:
                    assert set(z.files)==set(CONDITIONS)
                    clean=float(z["clean"][:,:,0].mean())
                    for name in CONDITIONS:
                        a=z[name]
                        assert a.shape==(1 if name=="clean" else DRAWS,rows,3)
                        assert np.isfinite(a).all() and (a[:,:,0]>=0).all()
                        assert ((a[:,:,1]>=0)&(a[:,:,1]<=1)).all()
                        nll=float(a[:,:,0].mean());flip=float(a[:,:,1].mean());degradation=nll-clean
                        maximum=float(a[:,:,2].max())
                        row=dict(corpus=corpus,seed=seed,operator=op,beta=r["beta"],condition=name,
                                 nll=nll,degradation=degradation,flip_fraction=flip,max_logit_change=maximum)
                        individual.append(row)
                        for k in ("nll","degradation","flip_fraction","max_logit_change"):
                            series[corpus,op,name,k].append(row[k])
                        totals["document_evaluations"]+=a.shape[0]*rows
                        if name=="uniform_1.0":
                            m=totals["max_uniform_prediction_change"]
                            m[op]=max(m.get(op,0.),maximum)
    for c in old.CORPORA:
        for name in CONDITIONS:
            for op in OPS:
                row=dict(corpus=c,condition=name,operator=op,seeds=len(old.SEEDS))
                for metric in ("nll","degradation","flip_fraction"):
                    vec=np.array(series[c,op,name,metric])
                    mu,sd,lo,hi=interval(vec)
                    row.update({metric:mu,metric+"_lo95":lo,metric+"_hi95":hi})
                means.append(row)
            for op in ("standard","ye","center"):
                for metric in ("nll","degradation"):
                    x=np.array(series[c,op,name,metric])-np.array(series[c,"path",name,metric])
                    mu,sd,lo,hi=interval(x)
                    row=dict(corpus=c,condition=name,comparator=op,metric=metric,
                             benefit=mu,low95=lo,high95=hi,seed_sd=sd,favors_path=int((x>0).sum()))
                    contrasts.append(row)
                    hypothesis=None
                    if name=="uniform_1.0" and op in ("standard","ye") and metric=="nll":hypothesis="H1"
                    if name=="slow_1.0" and op=="center":hypothesis="H2"
                    if name=="erase" and metric=="nll":hypothesis="H3"
                    if hypothesis:parts.append(dict(hypothesis=hypothesis,**row,p_greater_margin=p_greater(x)))
    raw={h:max(r["p_greater_margin"] for r in parts if r["hypothesis"]==h) for h in ("H1","H2","H3")}
    assert len(parts)==14 and totals["models"]==240
    corrected=holm(raw)
    claims={h:dict(p_conjunction=raw[h],p_holm=corrected[h],
                   verdict="CONFIRMED" if corrected[h]<=.05 else "NOT_CONFIRMED") for h in raw}
    for name,records in (("individual",individual),("means",means),("contrasts",contrasts),("components",parts)):
        write_csv(out/(name+".csv"),records)
    (out/"decision.json").write_text(json.dumps(dict(claims=claims,checks=totals),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path)
    p.add_argument("--output",type=Path,default=RESULT)
    a=p.parse_args();analyze(a.work,a.output)
