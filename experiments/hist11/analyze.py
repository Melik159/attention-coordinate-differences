"""Verify measurements, calculate three head-to-head contrasts, and export per-seed results."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel

from experiments.hist09.data import sha
from experiments.hist09.model import Shape, flops_per_sequence
from experiments.hist09.run import hash_file
from experiments.hist10.analyze import write_csv
from .run import RESULTS, CORPORA, NATIVE, SEEDS, previous

PAIRS = (("path","standard"),("path","ye"),("standard","ye"))
LABELS = {"standard":"A0","path":"H2024-N","ye":"DIFF-TRANSFORMER"}


def holm(values):
    corrected = {}
    running = 0.
    for i,(key,p) in enumerate(sorted(values.items(),key=lambda item:item[1])):
        running=max(running,min(1.,(len(values)-i)*p))
        corrected[key]=running
    return corrected


def interval(x):
    mean=float(np.mean(x));sd=float(np.std(x,ddof=1))
    half=t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x))
    return mean,sd,mean-half,mean+half


def read_run(work, task, op, beta, seed, size):
    dest=previous.path_for(work,"confirm",task,"fresh",seed,op,beta)
    record=json.loads((dest/"run.json").read_text())
    expected=sha(previous.order(seed,True).astype("<i8").tobytes())
    assert record["op"]==op and record["beta"]==beta and record["seed"]==seed
    assert record["targets"]==327680 and record["order"]==expected
    assert hash_file(dest/"raw.npz")==record["raw_sha256"]
    with np.load(dest/"raw.npz") as raw:
        assert raw["train"].shape==(320,3) and np.isfinite(raw["train"]).all()
        for step in ("64","320"):
            assert raw[step].shape==(size,) and np.isfinite(raw[step]).all()
            assert float(raw[step].mean())==record["test"][step]
    return record


def analyze(work, output=RESULTS):
    output.mkdir(parents=True,exist_ok=True)
    choices=json.loads((RESULTS/"selection.json").read_text())["winners"]
    graph=json.loads((RESULTS/"preflight.json").read_text())
    cells={};individual=[];means=[];contrasts=[];files=set()
    for task in CORPORA:
        freeze=json.loads((RESULTS/f"{task}-test.json").read_text())
        for regime in ("native","tuned"):
            for op in NATIVE:
                beta=(NATIVE if regime=="native" else choices[task])[op]
                runs=[]
                for seed in SEEDS:
                    r=read_run(work,task,op,beta,seed,freeze["rows"])
                    runs.append(r)
                    files.add((task,op,seed,beta))
                    for step in (64,320):
                        individual.append(dict(corpus=task,regime=regime,operator=op,beta=beta,seed=seed,step=step,
                                    targets=step*1024,test_nll=r["test"][str(step)],
                                    validation_nll=dict(r["validation"])[step]))
                for step in (64,320):
                    scores=np.array([r["test"][str(step)] for r in runs])
                    cells[task,regime,op,step]=scores
                    m,s,lo,hi=interval(scores)
                    means.append(dict(corpus=task,regime=regime,operator=op,beta=beta,step=step,seeds=len(SEEDS),
                               targets=step*1024,test_rows=freeze["rows"],test_nll=m,seed_sd=s,low95=lo,high95=hi,
                               parameters=graph[op]["parameters"],train_matmul_flops_est=3*step*32*flops_per_sequence(Shape.make("diagnostic"),LABELS[op]),
                               mean_train_seconds_320=np.mean([r["seconds"] for r in runs])))
            for step in (64,320):
                for first,second in PAIRS:
                    a,b=[cells[task,regime,k,step] for k in (first,second)]
                    d=a-b
                    mu,sd,lo,hi=interval(d)
                    contrasts.append(dict(corpus=task,regime=regime,step=step,first=first,second=second,seeds=len(d),
                             mean_first_minus_second=mu,sd=sd,low95=lo,high95=hi,first_wins=int((d<0).sum()),
                             ties=int((d==0).sum()),p_two=float(ttest_rel(a,b).pvalue),
                             p_holm=None,practical_winner=None))
    primary=[(i,row) for i,row in enumerate(contrasts) if row["regime"]=="tuned" and row["step"]==320]
    assert len(primary)==6 and all(r["test_rows"]>=64 for r in means)
    adj=holm({i:r["p_two"] for i,r in primary})
    for i,row in primary:
        row["p_holm"]=adj[i]
        row["practical_winner"]="unresolved"
        if adj[i] <=.05:
            if row["high95"]<-.010:
                row["practical_winner"]=row["first"]
            elif row["low95"]>.010:
                row["practical_winner"]=row["second"]
    for name,records in (("individual",individual),("means",means),("contrasts",contrasts)):
        write_csv(output/(name+".csv"),records)
    out=dict(distinct_confirmatory_fits=len(files),pilot_fits_new=36,pilot_fits_reused=72,
             primary=[r for _,r in primary])
    (output/"decisions.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path)
    p.add_argument("--output",type=Path,default=RESULTS)
    args=p.parse_args();analyze(args.work,args.output)
