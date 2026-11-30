"""Freeze unused test prefixes with the historical tokenizer and HIST-10 vocabulary."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from experiments.hist09.data import previous, sha, canon
from experiments.hist10.data import SimilarityIndex
from experiments.historical_revalidation import data as source
from .run import RESULTS, ROOT, CORPORA, seal


def freeze(raw, work, task):
    hashes = source.acquire(raw,task)
    corpus = source.official(raw,task)
    previous_rows = dict(previous(corpus,task))
    old = json.loads((ROOT/f"configs/hist09/freeze/{task}.json").read_text())["splits"]
    recent = json.loads((ROOT/f"results/hist10/{task}-freeze.json").read_text())
    used = {uid for group in [old,recent["splits"]] for part in group.values() for uid in part["ids"]}
    texts = {u:source.tokenize(s)[:32] for rows in corpus.values() for u,s,_ in rows if u in used}
    assert set(texts)==used
    texts.update(previous_rows)
    freq = Counter(w for u in recent["splits"]["train"]["ids"][:512] for w in texts[u])
    words = sorted(freq,key=lambda w:(-freq[w],w))[:1020]
    assert sha(canon(words))==recent["vocab_sha256"]
    voc = {w:i+4 for i,w in enumerate(words)}
    def encode(tokens):
        return tuple(voc.get(w,1) for w in tokens)
    index=SimilarityIndex()
    encoded=set()
    for tokens in texts.values():
        if len(tokens)>=6:
            index.add(tokens[:31])
        encoded.add(encode(tokens[:31]))
    part="validation" if task=="tiny" else "test"
    candidates=sorted(corpus[part],key=lambda v:sha(("HIST11/test/"+v[0]).encode()))
    ids, seqs = [], []
    for uid,s,_ in candidates:
        if uid in texts:
            continue
        tokens=source.tokenize(s)[:32]
        if len(tokens)<32 or encode(tokens[:31]) in encoded or index.near(tokens[:31]):
            continue
        ids.append(uid)
        seqs.append(encode(tokens))
        index.add(tokens[:31])
        encoded.add(seqs[-1][:31])
        if len(ids)==512:
            break
    if not ids:
        raise ValueError(f"no test data for {task}")
    y=np.array(seqs,dtype=np.int32)
    x=np.column_stack([np.full(len(y),2,dtype=np.int32),y[:,:-1]])
    seal(RESULTS/f"{task}-test.json",dict(ids=ids,corpus=task,rows=len(ids),excluded_prior_ids=len(texts),
         sources=hashes,test_x=sha(x.tobytes()),test_y=sha(y.tobytes()),unknown=int((y==1).sum()),
         targets=int(y.size),vocab_sha256=recent["vocab_sha256"]))
    np.savez_compressed(work/f"{task}-test.npz",test_x=x,test_y=y)
    print(task,len(ids),int((y==1).sum()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    for task in CORPORA:
        freeze(a.raw,a.work,task)
