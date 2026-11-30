import itertools
import math
import torch
from torch.nn import functional as F
from .run import NATIVE, model, previous
from .analyze import holm


def test_all_three_operators_against_independent_formulas():
    seed=41001
    gen=torch.Generator().manual_seed(19)
    inputs=torch.randn(2,9,16,generator=gen,dtype=torch.float64)
    valid=torch.ones(2,9,dtype=torch.bool)
    mask=torch.ones(9,9,dtype=torch.bool).tril()
    for op,beta in itertools.product(NATIVE,(1.,2.,NATIVE["path"])):
        a=model(op,beta,seed).double().layers[0].attn
        got,(_,_,_,_,_,_)=a(inputs,valid,details=True)
        def project(weight, heads):
            return (inputs@weight).reshape(2,9,heads,-1).transpose(1,2)
        q,k,v=[project(p,2) for p in (a.query,a.key,a.value)]
        if op=="path":
            D=torch.eye(8,dtype=q.dtype).diff(dim=0)
            logits=(q@(D.T@D))@k.transpose(-1,-2)*beta/math.sqrt(40)
            ctx=logits.masked_fill(~mask,-torch.inf).softmax(-1)@v
        elif op=="standard":
            ctx=F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=beta/math.sqrt(8))
        else:
            wide=project(a.value,1)
            ctxs=[F.scaled_dot_product_attention(q[:,i:i+1],k[:,i:i+1],wide,is_causal=True,
                                                 scale=beta/math.sqrt(8)) for i in (0,1)]
            lam=(a.lambda_q1*a.lambda_k1).sum().exp()-(a.lambda_q2*a.lambda_k2).sum().exp()+a.lambda_init
            ctx=F.rms_norm(ctxs[0]-lam*ctxs[1],(16,),a.rms_gain,1e-5)*(1-a.lambda_init)
        expected=ctx.transpose(1,2).reshape_as(inputs)@a.out
        torch.testing.assert_close(got,expected,rtol=1e-10,atol=1e-10)


def test_common_initialization_and_scaling():
    base=model("standard",1.,41001)
    for op in NATIVE:
        for beta in previous.GRID:
            m=model(op,beta,41001)
            for k,p in base.named_parameters():
                assert torch.equal(p,dict(m.named_parameters())[k])
            assert sum(p.numel() for p in m.parameters())==(34864 if op=="ye" else 34816)


def test_holm_order_and_bounds():
    assert holm({"a":.04,"b":.001,"c":.41})=={"b":.003,"a":.08,"c":.41}
    assert holm({"a":1.,"b":1.})=={"a":1.,"b":1.}
