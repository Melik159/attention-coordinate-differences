"""Compare the native Ye attention on CPU with the pinned public Microsoft module."""
import argparse
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch
from urllib.request import urlopen
import importlib.util

import torch
from experiments.hist09.run import atomic_json, configure, hash_file
from .run import RESULTS, model

REV = "b3783e7d6c080cd682345aa80f3b2322e447da38"
DIGESTS = {"multihead_diffattn.py":"a49056a3227df0730d61c3ee547198a887539ca99e7aacb59585a3ca5ecece5d",
           "rms_norm.py":"c7857f1f0348592c9458452f802d41875f9e15f64b4d6bfb3e2e46856baea1c1"}


def read_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(folder):
    configure(1)
    folder.mkdir(exist_ok=True,parents=True)
    for name,h in DIGESTS.items():
        file=folder/name
        if not file.exists():
            with urlopen(f"https://raw.githubusercontent.com/microsoft/unilm/{REV}/Diff-Transformer/{name}",timeout=30) as source:
                file.write_bytes(source.read())
        if hash_file(file)!=h:
            raise ValueError(f"Upstream digest mismatch for {name}")
    rotary=ModuleType("kernel.rotary")
    # Shared backbone already adds positions. Identity rotation matches neutral cos=1, sin=0.
    rotary.apply_rotary_emb=lambda x,*args,**kwargs:x
    flash=ModuleType("flash_attn")
    def no_flash(*args):
        raise AssertionError("Unexpected flash attention execution")
    flash.flash_attn_func=no_flash
    modules={"kernel":ModuleType("kernel"),"kernel.rotary":rotary,"flash_attn":flash,
             "rms_norm":read_module("rms_norm",folder/"rms_norm.py"), "apex":None}
    with patch.dict(sys.modules,modules):
        cls=read_module("ye_upstream",folder/"multihead_diffattn.py").MultiheadDiffAttn
    rows=[]
    for seed in (7,17,37):
        ours=model("ye",1.,seed).layers[0].attn
        ref=cls(16,0,1)
        names={"query":"q_proj.weight","key":"k_proj.weight","value":"v_proj.weight","out":"out_proj.weight",
               "rms_gain":"subln.weight",**{k:k for k in ("lambda_q1","lambda_k1","lambda_q2","lambda_k2")}}
        ref_params=dict(ref.named_parameters())
        gen=torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for k,v in ours.named_parameters():
                ref_params[names[k]].copy_(v.T if v.ndim==2 else v)
        for length in (4,17,32):
            ours.zero_grad();ref.zero_grad()
            x=torch.randn(2,length,16,generator=gen,requires_grad=True)
            y=x.detach().clone().requires_grad_()
            target=torch.randn(x.shape,generator=gen)
            a=ours(x,torch.ones((2,length),dtype=torch.bool))[0]
            b=ref(y,(),None)
            torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
            (a*target).sum().backward();(b*target).sum().backward()
            torch.testing.assert_close(x.grad,y.grad,rtol=4e-4,atol=4e-5)
            max_grad=0.
            for k,v in ours.named_parameters():
                g=ref_params[names[k]].grad
                g=g.T if v.ndim==2 else g
                torch.testing.assert_close(v.grad,g,rtol=4e-4,atol=4e-5)
                max_grad=max(max_grad,(v.grad-g).abs().max().item())
            rows.append(dict(seed=seed,length=length,forward_max=(a-b).detach().abs().max().item(),
                        input_grad_max=(x.grad-y.grad).abs().max().item(),param_grad_max=max_grad))
    atomic_json(RESULTS/"upstream-parity.json",dict(revision=REV,sha256=DIGESTS,rotation="identity",cases=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    compare(p.parse_args().folder)
