"""Adenine detection on the original measured SERS spectra, whole labs held out."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
from scipy.stats import t
from experiments.hist10.analyze import write_csv

DIGEST="dbd03d2973c42d44c60a9d12d0c878cf3ea17902443a8febc056706610baab7d"
URL="https://zenodo.org/api/records/3572359/files/ILSdata.csv/content"
AXIS=np.arange(691,773,3)
BAND=(AXIS>=715)&(AXIS<=750)
OPERATORS=("standard","path","permuted_path","baseline_area")
FPR=.05


def acquire(folder):
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/"ILSdata.csv"
    if not dest.is_file():
        tmp=dest.with_suffix(".download")
        urllib.request.urlretrieve(URL,tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=DIGEST:
            raise ValueError("Spectral source checksum mismatch")
        tmp.replace(dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Spectral source checksum mismatch")
    return dest


def pairs(path):
    groups=defaultdict(list);levels=defaultdict(set);nraw=0;eligible=0
    with path.open() as f:
        for r in csv.DictReader(f):
            nraw+=1
            c=float(r["conc"]);method=r["method"]
            if c>0:levels[method].add(c)
            if (c==0)!=(r["type"]=="blank"):raise ValueError("Inconsistent blank")
            try:v=np.array([float(r[str(b)]) for b in AXIS])
            except ValueError:continue
            if not np.isfinite(v).all():continue
            eligible+=1
            groups[r["labcode"],method,r["sample"],c,int(r["batch"])].append(v)
    med={k:np.median(v,axis=0) for k,v in groups.items()}
    weak={m:sorted(v)[:2] for m,v in levels.items()}
    data=[]
    for (lab,method,sample,conc,batch),v in sorted(med.items()):
        ref=med.get((lab,method,sample,conc,1))
        if ref is None or batch==1 or (conc and conc not in weak[method]):continue
        rms=np.sqrt(np.mean(ref**2))
        if rms==0:raise ValueError("Zero reference spectrum")
        shift=abs(np.median(v[~BAND])-np.median(ref[~BAND]))/rms
        data.append((lab,method,sample,conc,batch,shift,v))
    return data,dict(raw_spectra=nraw,with_complete_window=eligible,paired_batch_observations=len(data),
                     weak_levels_by_method=weak,axis=AXIS.tolist(),source_sha256=DIGEST)


def roc_sensitivity(y, score):
    y=np.asarray(y,dtype=bool);score=np.asarray(score)
    if not y.any() or y.all():return None
    idx=np.argsort(-score,kind="stable");s=score[idx];order=y[idx]
    last=np.r_[s[:-1]!=s[1:],True]
    f=np.r_[0,np.cumsum(~order)[last]/(~y).sum()]
    h=np.r_[0,np.cumsum(order)[last]/y.sum()]
    return float(np.interp(FPR,f,h))


def score_spectra(v, labels, train, labs):
    norm=np.sqrt(np.mean(v*v,axis=1,keepdims=True))
    if (norm<=0).any():raise ValueError("Zero spectrum")
    q=v/norm
    means=[]
    for label in (0,1):
        means.append(np.mean([q[train&(labs==l)&(labels==label)].mean(0) for l in np.unique(labs[train])
                              if np.any(train&(labs==l)&(labels==label))],axis=0))
    key=means[1]-means[0]
    perm=np.random.default_rng(130903).permutation(len(key))
    design=np.column_stack([np.ones(len(AXIS)),AXIS-AXIS.mean()])
    coefficients=np.linalg.lstsq(design[~BAND],q[:,~BAND].T,rcond=None)[0]
    corrected=q-(design@coefficients).T
    return dict(standard=q@key,path=np.diff(q,axis=1)@np.diff(key),
                permuted_path=np.diff(q[:,perm],axis=1)@np.diff(key[perm]),
                baseline_area=corrected[:,BAND].sum(1)*3)


def run(cache,out):
    out.mkdir(parents=True,exist_ok=True)
    data,notes=pairs(acquire(cache))
    labs=np.array([r[0] for r in data]);labels=np.array([r[3]>0 for r in data])
    drift=np.array([r[5] for r in data]);spectra=np.stack([r[-1] for r in data])
    rows=[];raw=[]
    for lab in sorted(set(labs)):
        test=labs==lab;train=~test
        scores=score_spectra(spectra,labels,train,labs)
        cutoff=float(np.median(drift[train]))
        for op,pred in scores.items():
            for i in np.where(test)[0]:
                l,m,s,c,b,shift,_=data[i]
                raw.append(dict(lab=l,method=m,sample=s,concentration=c,batch=b,background_change=shift,
                                high_shift=int(shift>=cutoff),operator=op,score=pred[i]))
            for stratum,subset in (("all",np.ones(len(labs),dtype=bool)),("high_shift",drift>=cutoff)):
                ref=pred[train&subset&~labels]
                threshold=float(np.quantile(ref,1-FPR,method="higher"))
                mask=test&subset;y=labels[mask];p=pred[mask];hit=p>threshold
                if not y.any() or y.all():continue
                rows.append(dict(lab=lab,stratum=stratum,operator=op,positives=int(y.sum()),blanks=int((~y).sum()),
                                 tpr_at_fpr05=roc_sensitivity(y,p),calibration_threshold=threshold,
                                 test_fpr=float(hit[~y].mean()),test_tpr=float(hit[y].mean())))
    notes["summary"]=[]
    for stratum in ("all","high_shift"):
        vectors={}
        for op in OPERATORS:
            group=[r for r in rows if r["stratum"]==stratum and r["operator"]==op]
            vectors[op]=np.array([r["tpr_at_fpr05"] for r in group])
            notes["summary"].append(dict(stratum=stratum,operator=op,labs=len(group),
                tpr_at_fpr05=float(vectors[op].mean()),test_fpr=float(np.mean([r["test_fpr"] for r in group])),
                test_tpr=float(np.mean([r["test_tpr"] for r in group])),positives=sum(r["positives"] for r in group),
                blanks=sum(r["blanks"] for r in group)))
        if stratum=="high_shift":
            notes["contrasts"]={}
            for op in ("standard","baseline_area"):
                d=vectors["path"]-vectors[op];n=len(d)
                se=float(d.std(ddof=1)/np.sqrt(n)) if n>1 else None
                lo=float(d.mean()-t.ppf(.975,n-1)*se) if n>1 else None
                notes["contrasts"][op]=dict(labs=n,path_minus_other=float(d.mean()),lower_family95=lo)
            notes["decision"]="INCONCLUSIVE" if n<5 else ("SUPPORTED" if all(v["lower_family95"]>0 for v in notes["contrasts"].values()) else "NOT_CONFIRMED")
    write_csv(out/"spectral-folds.csv",rows);write_csv(out/"spectral-scores.csv",raw)
    (out/"spectroscopy.json").write_text(json.dumps(notes,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cache",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.cache,a.output)
