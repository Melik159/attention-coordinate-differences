"""Construct a fresh, immutable pair of exposure regimes from the pinned original corpora."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from experiments.hist09.data import previous, ROOT, canon, sha
from experiments.historical_revalidation import data as source

class SimilarityIndex:
    def __init__(self):
        self.sets=[]
        self.index=defaultdict(list)

    def add(self, seq):
        grams={tuple(seq[i:i+5]) for i in range(len(seq)-4)}
        for g in grams:self.index[g].append(len(self.sets))
        self.sets.append(grams)

    def near(self, seq):
        grams={tuple(seq[i:i+5]) for i in range(len(seq)-4)}
        # At Jaccard >= 4/5 at most floor(|grams|/5) query grams can be absent.
        keys=sorted(grams,key=lambda g:(len(self.index.get(g,())),g))[:len(grams)//5+1]
        candidates={j for g in keys for j in self.index.get(g,())}
        return any(5*len(grams & self.sets[j])>=4*len(grams | self.sets[j]) for j in candidates)

def build(task,raw,cache):
    hashes=source.acquire(raw,task)
    corpus=source.official(raw,task)
    earlier=previous(corpus,task)
    prev=json.loads((ROOT/f"configs/hist09/freeze/{task}.json").read_text())
    ids={u for s in prev["splits"].values() for u in s["ids"]}
    identifier=set(ids)|{u for u,_ in earlier}
    old=[tuple(tokens[:31]) for _,tokens in earlier]
    old.extend(tuple(source.tokenize(text)[:31]) for rows in corpus.values() for u,text,_ in rows if u in ids)
    candidates={}
    for split,origin in (("train","train"),("valid","validation"),("test","validation" if task=="tiny" else "test")):
        candidates[split]=[(u,source.tokenize(txt)[:32]) for u,txt,_ in sorted(corpus[origin],key=lambda row:sha(("HIST10/"+split+"/"+row[0]).encode())) if u not in identifier]
    rejected=set()
    while True:
        base=[];words_seen=set(old)
        for u,x in candidates["train"]:
            pre=tuple(x[:31])
            if len(x)<32 or pre in words_seen or u in rejected:continue
            words_seen.add(pre);base.append((u,x))
            if len(base)==512:break
        freq=Counter(t for _,x in base for t in x)
        words=sorted(freq,key=lambda t:(-freq[t],t))[:1020]
        assert len(words)==1020
        voc={t:i+4 for i,t in enumerate(words)}
        encode=lambda x:tuple(voc.get(t,1) for t in x)
        encoded={encode(x) for x in old};collisions=[]
        for u,x in base:
            e=encode(x[:31])
            if e in encoded:collisions.append(u)
            encoded.add(e)
        if not collisions:break
        rejected.update(collisions)
    records={"train":base,"valid":[],"test":[]}
    used=identifier|{u for u,_ in base}
    index=SimilarityIndex()
    for _,x in base:index.add(x[:31])
    for split,size in (("train",10240),("valid",256),("test",512)):
        for u,x in candidates[split]:
            if u in used or len(x)<32:continue
            pre=tuple(x[:31]);enc=encode(pre)
            if pre in words_seen or enc in encoded or (split!="train" and index.near(pre)):continue
            used.add(u);words_seen.add(pre);encoded.add(enc);index.add(pre)
            records[split].append((u,x))
            if len(records[split])==size:break
        if len(records[split])!=size:raise ValueError((task,split,len(records[split])))
    arrays={};manifest=dict(corpus=task,sources=hashes,vocab_sha256=sha(canon(words)),excluded_ids=len(identifier),splits={})
    for split,rows in records.items():
        y=np.array([encode(x) for _,x in rows],dtype=np.int32)
        x=np.column_stack([np.full(len(rows),2,dtype=np.int32),y[:,:-1]])
        arrays[split+"_x"]=x;arrays[split+"_y"]=y
        manifest["splits"][split]=dict(ids=[u for u,_ in rows],x=sha(x.tobytes()),y=sha(y.tobytes()),unk=int((y==1).sum()))
    dest=ROOT/"results/hist10"/(task+"-freeze.json")
    if dest.exists() and json.loads(dest.read_text())!=manifest:raise ValueError("Existing freeze differs")
    dest.write_text(json.dumps(manifest,separators=(",",":"))+"\n")
    cache.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache/(task+".npz"),**arrays)
    print(task,{s:len(v) for s,v in records.items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("cache",type=Path);a=p.parse_args()
    for task in ("tiny","wiki"):build(task,a.raw,a.cache)
