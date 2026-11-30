"""Lossless word-final BPE and matched WikiText-2 fitting."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import string
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, models, trainers
from experiments.hist09.run import configure
from experiments.hist10.run import order
from experiments.hist12 import control, stress
from .common import OPS, OUT, canon, prepare_rows, sha, word

PILOTS=(51001,51002)
SEEDS=tuple(range(52001,52011))
GRID=(.5,2.,4.)
END="</w>"
ALPHABET=string.ascii_lowercase+string.digits+"',.!?;:"


def prepare(raw,work,train_tokenizer=False):
    rows, oldvoc, splits, test, _=prepare_rows(raw,"wiki")
    freq=Counter(t for u in splits["train"]["ids"] for t in rows[u])
    tok=Tokenizer(models.BPE(unk_token="[UNK]",end_of_word_suffix=END))
    tr=trainers.BpeTrainer(vocab_size=1024,min_frequency=2,initial_alphabet=list(ALPHABET),
                           special_tokens=["[PAD]","[UNK]","[BOS]","[RES]"],end_of_word_suffix=END,show_progress=False)
    # Fixed alphabet singles and doubles guarantee terminal and medial base pieces.
    def tokens():
        yield from ALPHABET
        yield from (c+c for c in ALPHABET)
        for t,n in sorted(freq.items()):
            for _ in range(n):yield t
    if train_tokenizer:
        tok.train_from_iterator(tokens(),trainer=tr)
    else:
        # BPE trainers can assign tied terminal alphabet pieces different numeric IDs.
        # Match the exact IDs used for all training and evaluation in this release.
        frozen=OUT.parents[1]/"configs/followups/wiki-tokenizer.json"
        if sha(frozen.read_bytes())!=json.loads((OUT/"wiki-freeze.json").read_text())["tokenizer"]:
            raise ValueError("Frozen tokenizer checksum mismatch")
        tok=Tokenizer.from_file(str(frozen))
    assert tok.get_vocab_size()==1024
    tok.save(str(work/"tokenizer.json"))
    @lru_cache(None)
    def pieces(t):
        ids=tok.encode(t,add_special_tokens=False).ids
        strings=[tok.id_to_token(i) for i in ids]
        assert min(ids)>=4 and strings[-1].endswith(END) and not any(s.endswith(END) for s in strings[:-1])
        assert "".join(strings)[:-len(END)]==t
        return tuple(ids)
    arrays={}
    for split in ("train","valid"):
        y=np.array([[i for t in rows[u] for i in pieces(t)][:32] for u in splits[split]["ids"]],dtype=np.int64)
        arrays[split+"_y"]=y
        arrays[split+"_x"]=np.column_stack([np.full(len(y),2),y[:,:-1]])
    contexts=[];targets=[];previously_unknown=[];groups=[]
    for group,u in enumerate(test["ids"]):
        ts=rows[u]
        choices=sorted([j for j,t in enumerate(ts) if j and word(t)],
                       key=lambda j:sha(f"wiki-bpe-eval-v1/{u}/{j}".encode()))[:4]
        for j in choices:
            pieces(ts[j])  # also verify round trip for unseen lexical items
            prefix=([2]+[i for t in ts[:j] for i in pieces(t)])[-32:]
            contexts.append(prefix+[0]*(32-len(prefix)))
            targets.append(ts[j]);previously_unknown.append(ts[j] not in oldvoc);groups.append(group)
    arrays.update(contexts=np.array(contexts),targets=np.array(targets),oov=np.array(previously_unknown),groups=np.array(groups))
    np.savez_compressed(work/"data.npz",**arrays)
    receipt=dict(vocabulary=1024,train_rows=len(arrays["train_x"]),valid_rows=len(arrays["valid_x"]),test_rows=len(test["ids"]),
                 word_cases=len(targets),previously_unknown=sum(previously_unknown),unknown_pieces=0,
                 hashes={k:sha(v.tobytes()) for k,v in arrays.items()},
                 tokenizer=sha((work/"tokenizer.json").read_bytes()))
    if not train_tokenizer and receipt!=json.loads((OUT/"wiki-freeze.json").read_text()):
        raise ValueError("Reconstructed WikiText split differs from release")
    (work/"freeze.json").write_text(json.dumps(receipt,indent=2)+"\n")


def make(op,beta,seed):
    return control.make_center(beta,seed) if op=="center" else stress.old.model(op,beta,seed)


def fit(work,stage,op,beta,seed,dataset):
    dest=work/stage/f"{op}-{seed}-{beta}";dest.mkdir(parents=True,exist_ok=True)
    net=make(op,beta,seed)
    control.functional(net,torch.device("cpu"))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule=order(seed,True)
    for idx in torch.from_numpy(schedule):
        opt.zero_grad(set_to_none=True)
        logits=net(dataset["train_x"][idx])
        loss=F.cross_entropy(logits.flatten(0,1),dataset["train_y"][idx].flatten())
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    with torch.no_grad():
        total=sum(F.cross_entropy(net(x).flatten(0,1),y.flatten(),reduction="sum").item()
                  for x,y in zip(dataset["valid_x"].split(32),dataset["valid_y"].split(32)))
    if stage=="confirm":
        tmp=dest/"weights.tmp";torch.save(net.state_dict(),tmp);tmp.replace(dest/"weights.pt")
    report=dict(validation_piece_nll=total/dataset["valid_y"].numel(),parameters=sum(p.numel() for p in net.parameters()),
                seed=seed,beta=beta,operator=op,schedule_sha256=sha(schedule.astype("<i8").tobytes()),pieces=327680)
    (dest/"validation.json").write_text(json.dumps(report)+"\n")


def select(work):
    rows=[]
    for op in OPS:
        for beta in GRID:
            rows.extend(json.loads((work/"pilot"/f"{op}-{s}-{beta}"/"validation.json").read_text()) for s in PILOTS)
    winners={op:min(GRID,key=lambda b:np.mean([r["validation_piece_nll"] for r in rows if r["operator"]==op and r["beta"]==b])) for op in OPS}
    (work/"selection.json").write_text(json.dumps(dict(winners=winners,pilots=rows),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","pilot","select","confirm"));p.add_argument("work",type=Path)
    p.add_argument("--raw",type=Path);p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1)
    p.add_argument("--train-tokenizer",action="store_true",help="Fit a separate tokenizer from training text; native ID tie order may differ")
    a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.stage=="prepare":prepare(a.raw,a.work,a.train_tokenizer)
    elif a.stage=="select":select(a.work)
    else:
        configure(1)
        with np.load(a.work/"data.npz") as z:
            data={k:torch.from_numpy(z[k]) for k in ("train_x","train_y","valid_x","valid_y")}
        winners={} if a.stage=="pilot" else json.loads((a.work/"selection.json").read_text())["winners"]
        jobs=[(o,b,s) for s in (PILOTS if a.stage=="pilot" else SEEDS) for o in OPS
              for b in (GRID if a.stage=="pilot" else (winners[o],))]
        for op,beta,seed in jobs[a.shard::a.shards]:fit(a.work,a.stage,op,beta,seed,data)
