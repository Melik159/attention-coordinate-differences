"""Three matched CPU operators with native and validation-selected scaling."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.hist09.checks import functional
from experiments.hist09.data import ROOT, canon, sha
from experiments.hist09.model import Attention, LM, Shape, mask_for, norm_map
from experiments.hist09.run import atomic_json, checkpoint, configure, hash_file
from experiments.hist10 import run as previous

RESULTS = ROOT / "results/hist11"
NATIVE = {"standard": 1., "ye": 1., "path": math.sqrt(40)}
SEEDS = range(41001,41031)
CORPORA = ("tiny", "wiki")


class YeAttention(Attention):
    """A single scoring temperature for the two component probability maps."""
    def __init__(self, shape, seed, beta):
        super().__init__(shape, "DIFF-TRANSFORMER", 0, seed)
        self.beta = beta

    def forward(self, x, valid, head_gate=None, details=False):
        batch, length, _ = x.shape
        shape = self.shape
        def project(weight, heads):
            return (x @ weight).reshape(batch, length, heads, -1).transpose(1, 2)
        q = project(self.query, shape.heads)
        k = project(self.key, shape.heads)
        wide_v = project(self.value, shape.heads // 2)
        logits = (q @ k.transpose(-1,-2)) / math.sqrt(shape.depth) * self.beta
        mask = mask_for(valid)
        maps = norm_map(logits, mask)
        lam = (self.lambda_q1 @ self.lambda_k1).exp() - (self.lambda_q2 @ self.lambda_k2).exp() + self.lambda_init
        signed = maps[:,::2] - lam * maps[:,1::2]
        context = signed @ wide_v
        context = context * torch.rsqrt(context.square().mean(-1,keepdim=True) + 1e-5)
        context = context * self.rms_gain * (1 - self.lambda_init)
        if head_gate is not None:
            context = context * head_gate[None,:,None,None]
        out = context.transpose(1,2).reshape(batch,length,shape.width) @ self.out
        return out, ((q,k,logits,maps,mask,signed) if details else None)


def model(op, beta, seed):
    shape = Shape.make("diagnostic")
    if op == "path" and beta == NATIVE["path"]:
        return LM(shape, "H2024", seed)
    if op != "ye":
        return previous.model(op, beta, seed)
    net = LM(shape, "DIFF-TRANSFORMER", seed)
    if beta != 1.:
        net.layers[0].attn = YeAttention(shape, seed, beta)
    return net


def preflight():
    ids = torch.tensor([[2,6,17,3,11,31]])
    shape = Shape.make("diagnostic")
    native = model("ye", 1., 17)
    clone = model("ye", 1., 17)
    clone.layers[0].attn = YeAttention(shape, 17, 1.)
    for m in (native, clone):
        m(ids).square().mean().backward()
    torch.testing.assert_close(native(ids), clone(ids), rtol=0, atol=0)
    for (a, p), (b, q) in zip(native.named_parameters(), clone.named_parameters(),strict=True):
        assert a == b
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-7)
    z = native(ids,details=True)[1][0][0][2]
    report = {}
    for beta in previous.GRID:
        m = model("ye",beta,17)
        torch.testing.assert_close(m(ids,details=True)[1][0][0][2], beta*z)
        report[str(beta)] = functional(m,torch.device("cpu"),trace=True)
    for op in NATIVE:
        m = model(op,NATIVE[op],17)
        for k, v in model("standard",1.,17).named_parameters():
            assert torch.equal(v,dict(m.named_parameters())[k])
        report[op] = {"parameters": sum(p.numel() for p in m.parameters()), "heads":m.physical}
    atomic_json(RESULTS/"preflight.json",report)


def select(work):
    old = json.loads((previous.RESULT/"selection.json").read_text())
    rows = [row for row in old["candidates"] if row["regime"]=="fresh" and row["geometry"] in ("standard","path")]
    for corpus in CORPORA:
        for beta in previous.GRID:
            losses = []
            for seed in previous.PILOTS:
                path = previous.path_for(work,"pilot",corpus,"fresh",seed,"ye",beta)
                meta = json.loads((path/"run.json").read_text())
                assert not meta["test"]
                losses.append(meta["validation"][-1][1])
            rows.append(dict(corpus=corpus,regime="fresh",geometry="ye",beta=beta,mean_validation=np.mean(losses)))
    winners = {t:{op:min((r["mean_validation"],r["beta"]) for r in rows if r["corpus"]==t and r["geometry"]==op)[1]
                  for op in NATIVE} for t in CORPORA}
    for t in CORPORA:
        for op in ("standard","path"):
            assert winners[t][op] == old["winners"][f"{t}/fresh/{op}"]
    result = dict(winners=winners,candidates=rows)
    seal(RESULTS/"selection.json",result)


def seal(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Existing freeze differs: {path}")
    atomic_json(path,value)


def fit(dest, dataset, op, beta, seed, confirm, signature):
    end = dest/"run.json"
    if end.exists():
        meta=json.loads(end.read_text())
        assert meta["signature"]==signature and hash_file(dest/"raw.npz")==meta["raw_sha256"]
        assert all(hash_file(dest/name)==h for name,h in meta["checkpoints"].items())
        return
    dest.mkdir(parents=True,exist_ok=True)
    net = model(op,beta,seed)
    graph = functional(net,torch.device("cpu"))
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    order = previous.order(seed, True)
    records, valid, test, checks = [], [], {}, {}
    elapsed = 0.
    for step, idx in enumerate(torch.from_numpy(order),1):
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        pred = net(dataset["train_x"][idx])
        loss = F.cross_entropy(pred.flatten(0,1), dataset["train_y"][idx].flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        elapsed += time.perf_counter()-start
        records.append((float(loss.detach()),float(grad),elapsed))
        if step % 16 == 0:
            valid.append([step,float(previous.document_losses(net,dataset,"valid").mean())])
        if confirm and step in (64,320):
            test[str(step)] = previous.document_losses(net,dataset,"test")
            name=f"step-{step}.pt"
            checkpoint(dest/name,dict(model=net.state_dict(),optimizer=opt.state_dict(),step=step))
            checks[name]=hash_file(dest/name)
    np.savez_compressed(dest/"raw.npz",train=np.array(records),**test)
    atomic_json(end,dict(signature=signature,op=op,beta=beta,seed=seed,order=sha(order.astype("<i8").tobytes()),
                         targets=int(order.size*32),validation=valid,test={k:float(a.mean()) for k,a in test.items()},
                         graph=graph,raw_sha256=hash_file(dest/"raw.npz"),checkpoints=checks,seconds=elapsed))


def main(stage, work, old, shard):
    configure(1)
    if stage=="check":
        preflight()
        return
    if stage=="select":
        select(work)
        return
    confirm = stage=="confirm"
    winners = json.loads((RESULTS/"selection.json").read_text())["winners"] if confirm else {}
    jobs = [(t,seed,op,beta) for t in CORPORA for seed in (SEEDS if confirm else previous.PILOTS)
            for op in (NATIVE if confirm else ("ye",))
            for beta in (sorted({NATIVE[op],winners[t][op]}) if confirm else previous.GRID)]
    cache = {}
    signatures = {}
    i,n = map(int,shard.split("/"))
    assert 0 <= i < n
    for t,seed,op,beta in jobs[i::n]:
        if t not in cache:
            cache[t]=previous.inputs(old,t,True)
            hashes=[hash_file(Path(__file__)),hash_file(previous.RESULT/f"{t}-freeze.json"),
                    hash_file(Path(__file__).with_name("PROTOCOL.md")),torch.__version__]
            if confirm:
                freeze=json.loads((RESULTS/f"{t}-test.json").read_text())
                with np.load(work/f"{t}-test.npz") as arrays:
                    for k in ("test_x","test_y"):
                        assert sha(arrays[k].tobytes())==freeze[k]
                        cache[t][k]=torch.tensor(arrays[k],dtype=torch.long)
                hashes += [hash_file(RESULTS/f"{t}-test.json"),hash_file(RESULTS/"selection.json")]
            signatures[t]=sha(canon(hashes))
        dest=previous.path_for(work,stage,t,"fresh",seed,op,beta)
        fit(dest,cache[t],op,beta,seed,confirm,signatures[t])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("check","pilot","select","confirm"))
    p.add_argument("work",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("--shard",default="0/1")
    a=p.parse_args()
    main(a.stage,a.work,a.old,a.shard)
