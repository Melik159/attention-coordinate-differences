"""Trace each scored geometry, test the temperature multiplier, validate both exposure schedules."""
import json
import numpy as np
import torch
from .run import model,order,GEOMETRIES,GRID,RESULT
from experiments.hist09.checks import functional
from experiments.hist09.run import configure

def verify():
    configure(1)
    out={};ids=torch.tensor([[2,9,3,7,11,8]])
    weights={}
    for g in GEOMETRIES:
        u=model(g,1.,31001);weights[g]=u.state_dict();rows={}
        z=u(ids,details=True)[1][0][0][2]
        for beta in GRID:
            m=model(g,beta,31001)
            rows[str(beta)]=functional(m,torch.device("cpu"),True)
            obs=m(ids,details=True)[1][0][0][2]
            torch.testing.assert_close(obs,beta*z)
        out[g]=rows
    assert all(torch.equal(p,weights["spectral"][k]) and torch.equal(p,weights["path"][k]) for k,p in weights["standard"].items())
    f=order(31001,True);r=order(31001,False)
    assert np.array_equal(f[:16],r[:16]) and np.unique(f).size==10240 and np.unique(r).size==512
    a=model("spectral",1.,31001).layers[0].attn.fixed;b=model("spectral",1.,31002).layers[0].attn.fixed
    assert not torch.allclose(a,b)
    torch.testing.assert_close(torch.linalg.eigvalsh(a),torch.linalg.eigvalsh(model("path",1.,31001).layers[0].attn.fixed))
    (RESULT/"preflight.json").write_text(json.dumps(out,sort_keys=True)+"\n")
if __name__=="__main__":verify()
