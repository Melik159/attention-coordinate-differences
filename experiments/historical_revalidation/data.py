"""Pinned corpora, source-disjoint synthetic groups and train-only word vocabularies."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import urllib.request
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA_SEED=20240103
TASKS=("imdb","sst2","ag","tiny","wiki","relation","change")
PROFILES={
    "smoke": (32,4,64,96,32,64,1),
    "primary": (32,4,64,4096,768,2048,3),
    "secondary": (16,2,32,1536,256,512,3),
    "sensitivity": (48,6,96,1024,256,512,3),
    "long": (64,8,128,12288,1024,4096,5),
}
def setup(profile,task):
    w,h,t,n,v,e,epochs=PROFILES[profile]
    if task in ("tiny","wiki") and profile=="secondary": n,v,e,epochs=1024,128,256,2
    if task=="sst2":e=min(e,800)
    if task=="wiki" and profile=="long":v,e=min(v,512),min(e,1024)
    return w,h,t,n,v,e,epochs

def hash_file(path):
    with open(path,"rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def tag(s):return hashlib.sha256(s.encode()).hexdigest()
def tokenize(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[.,!?;:]",s.lower().replace("<br />"," "))

def acquire(datadir,task):
    cfg=json.loads((ROOT/"configs/historical_revalidation/sources.json").read_text())
    names=["aclImdb_v1.tar.gz"] if task=="imdb" else [n for n in cfg if n.startswith(task+"-")]
    datadir.mkdir(parents=True,exist_ok=True)
    for name in names:
        url,expected=cfg[name];dest=datadir/name
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=datadir,delete=False) as f:
                tmp=Path(f.name)
                try:
                    with urllib.request.urlopen(url,timeout=120) as request:
                        shutil.copyfileobj(request,f)
                except BaseException:
                    tmp.unlink(missing_ok=True);raise
            if hash_file(tmp)!=expected:
                tmp.unlink();raise ValueError("Source digest mismatch: "+name)
            tmp.replace(dest)
        if hash_file(dest)!=expected:raise ValueError("Source digest mismatch: "+name)
    return {n:cfg[n][1] for n in names}

def official(root,task):
    groups=defaultdict(list)
    if task=="imdb":
        pattern=r"aclImdb/(train|test)/(pos|neg)/([^/]+\.txt)"
        with tarfile.open(root/"aclImdb_v1.tar.gz","r|gz") as tar:
            for item in tar:
                m=re.fullmatch(pattern,item.name)
                if m:
                    groups[m[1]].append((item.name,tar.extractfile(item).read().decode("utf-8"),int(m[2]=="pos")))
    else:
        import pyarrow.parquet as pq
        for path in sorted(root.glob(task+"-*.parquet")):
            split=path.stem.split("-")[-1]; table=pq.ParquetFile(path)
            textcol="sentence" if task=="sst2" else "text"
            columns=[textcol]+(["label"] if task in ("ag","sst2") else [])
            # A fixed uniform candidate subset of the pinned first TinyStories train shard.
            indices=None
            if task=="tiny":
                total=table.metadata.num_rows
                indices=set(np.random.default_rng(DATA_SEED).choice(total,min(total,32768),replace=False).tolist())
            offset=0
            for batch in table.iter_batches(batch_size=8192,columns=columns):
                data=batch.to_pydict()
                for i,s in enumerate(data[textcol]):
                    idx=offset+i
                    if indices is not None and idx not in indices:continue
                    s=s.strip()
                    if not s or (task=="wiki" and (s.startswith("=") or len(s.split())<6)):continue
                    label=data["label"][i] if "label" in data else 0
                    groups[split].append((f"{task}/{split}/{idx}",s,label))
                offset+=batch.num_rows
    return groups

def select(rows,count,taken,length,signature=None):
    classes=defaultdict(list)
    for uid,s,y in rows:classes[y].append((tag(f"{DATA_SEED}/{uid}"),uid,s,y))
    options=[iter(sorted(items)) for _,items in sorted(classes.items())];result=[]
    for idx in range(count):
        for _,uid,s,y in options[idx%len(options)]:
            tokens=tokenize(s)[:length]
            sig=signature(tokens) if signature else tag(" ".join(tokens))
            if sig not in taken:
                result.append((uid,s,y));taken.add(sig);break
        else:raise ValueError(f"Too few unique documents for requested size {count}")
    return result

