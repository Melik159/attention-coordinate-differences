import numpy as np
import torch
from .common import signs
from .spectra import AXIS, roc_sensitivity, score_spectra
from .word_decode import advance, greedy


def test_new_paired_noise_is_reproducible_and_independent():
    a=signs(130901,0,8)
    assert torch.equal(a,signs(130901,0,8))
    assert not torch.equal(a,signs(130901,1,8))
    assert torch.all(a.abs()==1)


def test_word_boundaries_and_greedy_alternative_segmentation():
    assert advance("hi</w>","","hill")==("hi",False)
    class Fake:
        def __call__(self,ids):
            # Predict 'h' after BOS and 'ill' after 'h', irrespective of target.
            out=torch.zeros(*ids.shape,8)
            out[:,:,4]=(ids==2)*5
            out[:,:,5]=(ids==4)*5
            return out
    x=torch.tensor([[2,0,0],[2,0,0]])
    got=greedy(Fake(),"standard",1,x,["hill","hills"],[""]*4+["h","ill</w>"],None,None,None)
    np.testing.assert_array_equal(got,[1,0])


def test_roc_ties_and_ordered_spectral_scores():
    assert roc_sensitivity([1,0],[.5,.5])==.05
    assert roc_sensitivity([1,0],[1.,0.])==1
    assert roc_sensitivity([0,0],[0.,1.]) is None
    rng=np.random.default_rng(8);x=rng.normal(size=(8,len(AXIS)))
    y=np.array([False,True]*4);labs=np.repeat(["a","b"],4);train=labs=="a"
    result=score_spectra(x,y,train,labs)
    q=x/np.sqrt((x*x).mean(1,keepdims=True));k=q[train&y].mean(0)-q[train&~y].mean(0)
    np.testing.assert_allclose(result["path"],np.diff(q)@np.diff(k))
