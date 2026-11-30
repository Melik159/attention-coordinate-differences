import numpy as np
import torch
from experiments.hist09.model import LM,Shape
from .data import SimilarityIndex
from .run import model,order
from .analyze import paired

def test_previous_architecture_at_unit_temperature():
    ids=torch.tensor([[2,7,5,0,1]])
    for geom,v in [("standard","A0"),("path","H2024-N")]:
        old=LM(Shape.make("diagnostic"),v,31001)
        new=model(geom,1.,31001)
        torch.testing.assert_close(old(ids),new(ids),atol=0,rtol=0)

def test_similarity_filter_matches_exhaustive():
    rng=np.random.default_rng(7);base=list(range(31))
    indexed=[rng.permutation(base).tolist() for _ in range(20)]+[base]
    def grams(seq):return {tuple(seq[i:i+5]) for i in range(len(seq)-4)}
    oracle=[grams(row) for row in indexed];fast=SimilarityIndex()
    for vec in indexed:fast.add(vec)
    for width in range(16):
        for j in range(20):
            x=base.copy();x[:width]=rng.integers(40,size=width).tolist()
            q=grams(x)
            assert fast.near(x)==any(len(q&s)/len(q|s)>=.8 for s in oracle)

def test_exposure_and_inference():
    for seed in (31001,31080):
        a=order(seed,False);b=order(seed,True)
        assert np.array_equal(a[:16],b[:16])
        assert np.array_equal(np.unique(a,return_counts=True)[1],np.full(512,20))
        assert np.array_equal(np.sort(b.ravel()),np.arange(10240))
    assert paired(np.zeros(20))["p_equivalent"]==0.
    assert paired(np.zeros(20))["p_superior"]==1.
    s=paired(np.linspace(-.002,.002,20));assert s["lo"]<0<s["hi"] and s["p_equivalent"]<.05
