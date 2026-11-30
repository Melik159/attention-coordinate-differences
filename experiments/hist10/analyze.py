"""Reconstruct losses from document rows and apply the prospectively registered joint tests."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from .run import RESULT,GRID,GEOMETRIES,PILOTS,path_for,order,key
from experiments.hist09.data import sha
from experiments.hist09.run import hash_file

MARGIN=.01
POLICIES=("default","standard","path","spectral")

def paired(d,margin=0.):
    x=np.asarray(d,dtype=float);n=len(x);mu=float(x.mean());sd=float(x.std(ddof=1));se=sd/np.sqrt(n)
    def greater(delta):
        if se==0:return 0. if delta>0 else 1.
        return float(student.sf(delta/se,n-1))
    half=float(student.ppf(.975,n-1)*se)
    return dict(n=n,mean=mu,sd=sd,lo=mu-half,hi=mu+half,p_superior=greater(mu-margin),
        p_equivalent=max(greater(mu+MARGIN),greater(MARGIN-mu)),positive=int((x>0).sum()))

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)

def analyze(work):
    winners=json.loads((RESULT/"selection.json").read_text())["winners"]
    series=defaultdict(list);rows=[];summary=[];curves=[];raw_count=set()
    for t in ("tiny","wiki"):
        for e in ("repeat","fresh"):
            for pol in POLICIES:
                geom="standard" if pol=="default" else pol
                beta=1. if pol=="default" else winners[key(t,e,geom)]
                block=[]
                for seed in range(31001,31001+(80 if t=="tiny" else 20)):
                    path=path_for(work,"confirm",t,e,seed,geom,beta);raw_count.add(path)
                    info=json.loads((path/"run.json").read_text())
                    assert info["targets"]==327680 and info["distinct"]==(512 if e=="repeat" else 10240)
                    assert info["order"]==sha(order(seed,e=="fresh").astype("<i8").tobytes())
                    assert hash_file(path/"raw.npz")==info["sha256"]
                    val=np.array(info["validation"]);assert np.array_equal(val[:,0],np.arange(16,321,16))
                    crossed=val[val[:,1]<=(4.5 if t=="tiny" else 4.)]
                    with np.load(path/"raw.npz") as raw:
                        assert all(raw[k].shape==(512,) for k in ("64","320")) and raw["train"].shape==(320,3)
                        assert all(np.isfinite(raw[k]).all() for k in raw.files)
                        endpoints=[float(raw[k].mean()) for k in ("64","320")]
                        assert endpoints==[info["test"][k] for k in ("64","320")]
                    row=dict(corpus=t,regime=e,policy=pol,seed=seed,beta=beta,
                        early_test=endpoints[0],final_test=endpoints[1],early_valid=float(val[:4,1].mean()),
                        threshold_step=int(crossed[0,0]) if crossed.size else None,
                        threshold_seconds=float(crossed[0,2]) if crossed.size else None,total_seconds=info["training_seconds"])
                    block.append(row);rows.append(row)
                    for j,y,seconds in val:curves.append(dict(corpus=t,regime=e,policy=pol,seed=seed,step=int(j),validation=y,seconds=seconds))
                    for k in ("early_test","final_test","early_valid"):series[t,e,pol,k].append(row[k])
                hit=[x for x in block if x["threshold_step"] is not None]
                summary.append(dict(corpus=t,regime=e,policy=pol,beta=beta,n=len(block),
                         **{k:np.mean([x[k] for x in block]) for k in ("early_test","final_test","early_valid","total_seconds")},
                         threshold_reached=len(hit),median_step=np.median([x["threshold_step"] for x in hit]) if hit else None,
                         median_seconds=np.median([x["threshold_seconds"] for x in hit]) if hit else None))
    vec=lambda t,e,p,k:np.array(series[t,e,p,k])
    contrasts=[];components=[];exposure=[];timing=[]
    for corpus in ("tiny", "wiki"):
        for regime in ("repeat", "fresh"):
            runs = {(row["policy"], row["seed"]): row for row in rows
                    if row["corpus"] == corpus and row["regime"] == regime}
            seeds = sorted(seed for policy, seed in runs if policy == "path")
            for control in ("default", "standard"):
                ratios = [runs[control, seed]["total_seconds"] / runs["path", seed]["total_seconds"]
                          for seed in seeds]
                log_ratio = paired(np.log(ratios))
                timing.append(dict(corpus=corpus, regime=regime, comparator=control,
                                   n=len(seeds), ratio_standard_over_path=np.exp(log_ratio["mean"]),
                                   lo95=np.exp(log_ratio["lo"]), hi95=np.exp(log_ratio["hi"])))
    def add_component(t,h,name,values,equiv=False,margin=0.):
        out=paired(values,margin)
        components.append(dict(corpus=t,h=h,component=name,p=out["p_equivalent" if equiv else "p_superior"],**out))
    for t in ("tiny","wiki"):
        for policy in POLICIES:
            for metric in ("early_test","final_test","early_valid"):
                exposure.append(dict(corpus=t,policy=policy,metric=metric,
                    **paired(vec(t,"repeat",policy,metric)-vec(t,"fresh",policy,metric))))
        for control in ("default","standard","spectral"):
            for k in ("early_test","final_test","early_valid"):
                effects={}
                for e in ("fresh","repeat"):
                    effects[e]=vec(t,e,control,k)-vec(t,e,"path",k)
                    contrasts.append(dict(corpus=t,regime=e,comparator=control,metric=k,**paired(effects[e])))
                contrasts.append(dict(corpus=t,regime="fresh-minus-repeat",comparator=control,metric=k,**paired(effects["fresh"]-effects["repeat"])))
        def gain(control,metric):return vec(t,"fresh",control,metric)-vec(t,"fresh","path",metric)
        add_component(t,"H1","early sample efficiency",gain("standard","early_valid"))
        add_component(t,"H1","final equivalence",gain("standard","final_test"),True)
        add_component(t,"H2","path beats default early",gain("default","early_test"))
        add_component(t,"H2","tuned standard beats default early",vec(t,"fresh","default","early_test")-vec(t,"fresh","standard","early_test"))
        add_component(t,"H2","early equivalence",gain("standard","early_test"),True)
        for control in ("standard","spectral"):add_component(t,"H3","final benefit over "+control,gain(control,"final_test"),margin=MARGIN)
    tests=[dict(h=h,p=max(c["p"] for c in components if c["h"]==h)) for h in ("H1","H2","H3")]
    previous=0.
    for i,x in enumerate(sorted(tests,key=lambda a:a["p"])):
        previous=max(previous,min(1.,x["p"]*(3-i)));x["holm"]=previous
        x["verdict"]="CONFIRMED" if previous<=.05 else "NOT_CONFIRMED"
    for file,data in [("individual",rows),("curves",curves),("means",summary),("contrasts",contrasts),("tests",components),("exposure",exposure),("timing",timing)]:
        write_csv(RESULT/(file+".csv"),data)
    result=dict(primary=tests,independent_fits=len(raw_count),pilot_fits=len(list((work/"runs/pilot").rglob("run.json"))),policy_rows=len(rows),targets_per_fit=327680)
    (RESULT/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("work",type=Path);analyze(p.parse_args().work)
