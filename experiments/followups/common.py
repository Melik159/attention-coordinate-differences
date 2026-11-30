"""Data preparation shared across the two language-model tests."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from experiments.hist09.data import ROOT, canon, sha, previous
from experiments.hist10.data import SimilarityIndex
from experiments.historical_revalidation import data as source
from experiments.hist12 import stress

OUT = ROOT / "results/followups"
OPS = stress.OPS


def prepare_rows(raw, task):
    source.acquire(raw, task)
    corpus = source.official(raw, task)
    old = json.loads((ROOT/f"configs/hist09/freeze/{task}.json").read_text())["splits"]
    recent = json.loads((ROOT/f"results/hist10/{task}-freeze.json").read_text())
    test = json.loads((ROOT/f"results/hist11/{task}-test.json").read_text())
    rows = {uid:source.tokenize(text)[:32] for group in corpus.values() for uid,text,_ in group}
    freq = Counter(t for uid in recent["splits"]["train"]["ids"][:512] for t in rows[uid])
    words = sorted(freq, key=lambda t:(-freq[t],t))[:1020]
    assert sha(canon(words)) == test["vocab_sha256"]
    vocab = {w:i+4 for i,w in enumerate(words)}
    prior = {uid for split in (old,recent["splits"]) for s in split.values() for uid in s["ids"]}
    prior.update(test["ids"])
    prior.update(uid for uid,_ in previous(corpus,task))
    return rows,vocab,recent["splits"],test,prior


def word(t):
    return any(ch.isalpha() for ch in t)


def fresh_tiny(raw, out):
    rows, voc, _, _, prior = prepare_rows(raw, "tiny")
    index = SimilarityIndex()
    encoded = set()
    def signature(tokens):
        return tuple(voc.get(t,1) for t in tokens[:31])
    for uid in sorted(prior):
        tokens = rows[uid][:31]
        if len(tokens)>=5:
            index.add(tokens)
        encoded.add(signature(tokens))
    candidates = sorted((uid for uid in rows if uid.startswith("tiny/validation/") and uid not in prior),
                        key=lambda uid:sha(("T1-FRESH-v1/"+uid).encode()))
    accepted = []
    for uid in candidates:
        tokens = rows[uid]
        if len(tokens)!=32 or signature(tokens) in encoded or index.near(tokens[:31]):
            continue
        accepted.append(uid)
        index.add(tokens[:31])
        encoded.add(signature(tokens))
        if len(accepted)==512:
            break
    if len(accepted)<256:
        raise ValueError("Too few independent stories")
    y=np.array([[voc.get(t,1) for t in rows[u]] for u in accepted],dtype=np.int64)
    x=np.column_stack([np.full(len(y),2), y[:,:-1]])
    mask=np.array([[word(t) for t in rows[u]] for u in accepted])
    np.savez_compressed(out/"tiny.npz",x=x,y=y,words=mask)
    receipt=dict(ids=accepted,excluded_prior_ids=len(prior),words=int(mask.sum()),unknown_words=int(((y==1)&mask).sum()),
                 sha256={k:sha(a.tobytes()) for k,a in dict(x=x,y=y,words=mask).items()})
    if (OUT/"tiny-freeze.json").is_file() and receipt!=json.loads((OUT/"tiny-freeze.json").read_text()):
        raise ValueError("Fresh story membership differs from release")
    (out/"tiny-freeze.json").write_text(json.dumps(receipt,indent=2)+"\n")


def signs(seed, draw, size, width=32):
    rng=np.random.default_rng(np.random.SeedSequence([seed,draw]))
    return torch.from_numpy((2*rng.integers(0,2,(2,size,2,width,1),dtype=np.int8)-1).astype(np.float32))


def projected(net,op,beta,ids,field,calibration,profile,amplitude):
    q,k,v=stress.project(net,ids)
    u=field*profile
    qr,kr=calibration
    return stress.predict(net,op,beta,q+amplitude*qr*u[0],k+amplitude*kr*u[1],v,ids!=0)
