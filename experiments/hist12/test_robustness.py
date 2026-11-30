import math
import torch
from experiments.hist09.model import mask_for
from .control import make_center,old
from .stress import fields,predict,profiles,project,validation_rms,PERM


def test_centered_matches_rank_projector_and_native_forward():
    ids=torch.tensor([[2,7,19,4,5],[2,0,6,13,11]])
    net=make_center(2.,51).double()
    q,k,v=project(net,ids)
    a=net.layers[0].attn
    native=net(ids,details=True)
    projector=torch.eye(8,dtype=q.dtype)-torch.ones(8,8,dtype=q.dtype)/8
    expected=2*((q@projector)@k.transpose(-1,-2))/math.sqrt(7)
    torch.testing.assert_close(native[1][0][0][2],expected)
    torch.testing.assert_close(predict(net,"center",2.,q,k,v,ids!=0),native[0])
    z=torch.randn(2,2,5,1,dtype=q.dtype)
    torch.testing.assert_close(predict(net,"center",2.,q+z,k-z.flip([2]),v,ids!=0),native[0])


def test_equal_energy_and_order_control():
    v=profiles(torch.float64)
    target=torch.tensor(1.,dtype=torch.float64)
    for name,p in v.items():
        torch.testing.assert_close(p.square().mean(),target)
        if name!="uniform":assert abs(float(p.mean()))<1e-14
    torch.testing.assert_close(v["scramble"],v["slow"][list(PERM)])
    assert v["slow"].diff().norm()<v["scramble"].diff().norm()<v["fast"].diff().norm()
    for sign,noise,_ in fields("tiny",10):
        torch.testing.assert_close(noise.square().mean(-1),torch.ones_like(noise[...,0]))
        assert set(sign.unique().tolist())=={-1.,1.}


def test_public_and_path_graphs_and_raw_offsets():
    ids=torch.tensor([[2,11,7,5],[2,9,4,6]])
    z=torch.linspace(-2.,2.,16,dtype=torch.float64).reshape(2,2,4,1)
    for op,beta in (("standard",2.),("ye",.5),("path",2.)):
        m=old.model(op,beta,7).double()
        q,k,v=project(m,ids)
        original=m(ids)
        torch.testing.assert_close(predict(m,op,beta,q,k,v,ids!=0),original)
        changed=predict(m,op,beta,q+z,k+z.flip([2]),v,ids!=0)
        if op=="path":
            torch.testing.assert_close(original,changed,rtol=1e-12,atol=1e-12)
        else:assert float((original-changed).detach().abs().max())>1e-3
    r=validation_rms(m,ids)
    torch.testing.assert_close(r[0].flatten().double(),q.square().mean((0,2,3)).sqrt(),rtol=1e-6,atol=1e-6)
