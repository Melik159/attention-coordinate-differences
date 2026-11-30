"""Rebuild old memberships, exclude them, and freeze new equal-token autoregressive partitions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from experiments.historical_revalidation import data as old

ROOT=Path(__file__).resolve().parents[2]
LENGTH=32
SIZES={"train":1024,"valid":256,"test":512}
SALT="HIST09/2026-11-29/v1"

def sha(b): return hashlib.sha256(b).hexdigest()
def canon(obj): return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def previous(corpus,task):
    """Recreate exactly the old selection, validating every ordered ID fingerprint."""
    with zipfile.ZipFile(ROOT/"results/historical_revalidation/measurements.zip") as z:
        meta=json.loads(z.read(f"prepared/secondary/{task}/data.json"))
    test_source="validation" if task=="tiny" else "test"
    taken=set()
    old.select(corpus[test_source],256,taken,LENGTH)
    old.select(corpus["validation"],128,taken,LENGTH)
    train=old.select(corpus["train"],1024,taken,LENGTH)
    freq=Counter(t for _,s,_ in train for t in old.tokenize(s)[:LENGTH])
    words=sorted(freq,key=lambda s:(-freq[s],s))[:1020];voc={t:i+4 for i,t in enumerate(words)}
    def sig(tokens):
        return tuple(voc.get(t,1) for t in tokens[:LENGTH-1 if len(tokens)>=LENGTH else LENGTH])
    reserved={sig(old.tokenize(s)) for _,s,_ in train}
    test=old.select(corpus[test_source],256,reserved,LENGTH,sig)
    valid=old.select(corpus["validation"],128,reserved,LENGTH,sig)
    for split,group in (("train",train),("valid",valid),("test",test)):
        assert old.tag("\n".join(r[0] for r in group))==meta["splits"][split]["ids_sha256"]
    return [(uid,old.tokenize(s)[:LENGTH]) for uid,s,_ in train+valid+test]


def build(cache,task,freeze=False):
    sources=old.acquire(cache/"raw",task)
    corpus=old.official(cache/"raw",task)
    earlier=previous(corpus,task)
    old_ids={uid for uid,_ in earlier}
    old_prefix={tuple(t[:LENGTH-1]) for _,t in earlier}
    group_source={"train":"train","valid":"validation","test":"validation" if task=="tiny" else "test"}
    candidates={}
    for split,source in group_source.items():
        rows=sorted(corpus[source],key=lambda r:old.tag(f"{SALT}/{task}/{split}/{r[0]}"))
        candidates[split]=rows
    def select(split,blocked_ids,blocked_prefix,blocked_encoded=None,vocab=None):
        group=[]
        for uid,s,_ in candidates[split]:
            if uid in blocked_ids: continue
            tokens=old.tokenize(s)[:LENGTH];prefix=tuple(tokens[:-1])
            if len(tokens)!=LENGTH or prefix in blocked_prefix:continue
            if vocab is not None:
                encoded=tuple(vocab.get(t,1) for t in prefix)
                if encoded in blocked_encoded:continue
                blocked_encoded.add(encoded)
            group.append((uid,tokens));blocked_ids.add(uid);blocked_prefix.add(prefix)
            if len(group)==SIZES[split]:return group
        raise ValueError(f"Not enough unique full windows for {task}/{split}")
    rejected=set()
    while True:
        ids=old_ids|rejected;prefixes=set(old_prefix)
        train=select("train",ids,prefixes)
        counts=Counter(t for _,ts in train for t in ts)
        words=sorted(counts,key=lambda t:(-counts[t],t))[:1020]
        vocab={t:i+4 for i,t in enumerate(words)}
        enc_seen={tuple(vocab.get(t,1) for t in ts[:31]) for _,ts in earlier}
        collided=set()
        for uid,ts in train:
            enc=tuple(vocab.get(t,1) for t in ts[:-1])
            if enc in enc_seen:collided.add(uid)
            enc_seen.add(enc)
        if not collided:break
        rejected.update(collided)
    groups={"train":train}
    for split in ("valid","test"):
        groups[split]=select(split,ids,prefixes,enc_seen,vocab)
    arrays={};receipts={}
    for split,group in groups.items():
        ys=np.array([[vocab.get(t,1) for t in ts] for _,ts in group],np.int32)
        xs=np.concatenate([np.full((len(ys),1),2,np.int32),ys[:,:-1]],axis=1)
        arrays[split+"_x"]=xs;arrays[split+"_y"]=ys
        receipts[split]=dict(ids=[u for u,_ in group],ids_sha256=old.tag("\n".join(u for u,_ in group)),
            x_sha256=sha(xs.tobytes()),y_sha256=sha(ys.tobytes()),target_tokens=int(ys.size),
            unknown_targets=int((ys==1).sum()),normalized_prefix_sha256=sha(canon([ts[:-1] for _,ts in group])))
    manifest=dict(schema=1,task=task,salt=SALT,sources=sources,length=LENGTH,vocab_size=len(vocab)+4,
                  vocabulary_sha256=old.tag("\n".join(words)),prior_excluded_ids=len(old_ids),splits=receipts)
    ref=ROOT/f"configs/hist09/freeze/{task}.json"
    if freeze:
        if ref.exists() and json.loads(ref.read_text())!=manifest:raise ValueError("Refuse to change frozen partition")
        ref.parent.mkdir(parents=True,exist_ok=True);ref.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    elif not ref.is_file() or manifest!=json.loads(ref.read_text()):
        raise ValueError("Dataset does not match preregistered freeze")
    out=cache/"data"/task;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"vocab.json").write_text(json.dumps(words))
    (out/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    return manifest

def load(cache,task):
    root=cache/"data"/task;meta=json.loads((root/"manifest.json").read_text())
    frozen=json.loads((ROOT/f"configs/hist09/freeze/{task}.json").read_text())
    if meta!=frozen:raise ValueError("Changed frozen membership")
    with np.load(root/"arrays.npz",allow_pickle=False) as f:
        arrays={}
        for split,n in SIZES.items():
            for col in ("x","y"):
                key=f"{split}_{col}";a=f[key]
                if a.shape!=(n,LENGTH) or a.dtype!=np.int32 or sha(a.tobytes())!=meta["splits"][split][col+"_sha256"]:
                    raise ValueError(key+" failed budget or content check")
                arrays[key]=a.astype(np.int64)
    return meta,arrays

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--tasks",nargs="+",choices=("tiny","wiki"),default=["tiny","wiki"]);p.add_argument("--freeze",action="store_true")
    args=p.parse_args()
    for task in args.tasks:
        m=build(args.cache,task,args.freeze);print(task,sha(canon(m)),{s:v["target_tokens"] for s,v in m["splits"].items()},flush=True)
