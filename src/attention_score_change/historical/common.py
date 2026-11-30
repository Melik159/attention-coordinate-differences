"""Names, paired initialization, controls and explicit conventions."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import numpy as np

MODES = ("mean", "dot", "cos", "l1", "l2", "differential", "differential_sum",
         "feature_matrix", "april_cross", "hybrid", "mixed", "ye", "rank_control")
MIX = ("dot", "cos", "l1", "l2")
SEEDS = (1103, 2207, 3301, 4409, 5519)
CONTROLS = ("none", "permute", "rotate", "zero", "random")
LAMBDA_INIT = 0.2

@dataclass(frozen=True)
class Spec:
    mode: str
    width: int
    heads: int
    vocab: int
    outputs: int
    lm: bool = False

    def __post_init__(self):
        if self.mode not in MODES or self.heads < 1 or self.width % self.heads or self.depth < 2:
            raise ValueError("Unknown operator, or invalid head count/width (depth must be at least two)")
        if self.mode == "ye" and self.heads % 2:
            raise ValueError("Ye requires an even number of baseline heads")

    @property
    def depth(self):
        return self.width // self.heads

    @property
    def physical_heads(self):
        return self.heads // 2 if self.mode == "ye" else self.heads

def initial(spec, seed, dtype=np.float32):
    # Named streams keep the common parameters identical across architectures.
    def draw(key, shape, scale):
        key_seed = int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest()[:8], "big")
        return (np.random.default_rng(key_seed).standard_normal(shape) * scale).astype(dtype)
    w = spec.width
    params = {"embed": draw("embed",(spec.vocab,w),0.4),
              "readout": draw("readout",(w,spec.outputs),w**-0.5),
              "bias": np.zeros(spec.outputs,dtype=dtype)}
    params["embed"][0] = 0
    if spec.mode != "mean":
        for name in ("query","key","value","out"):
            params[name] = draw(name,(w,w),w**-0.5)
    if spec.mode == "ye":
        for key in ("lambda_q1","lambda_k1","lambda_q2","lambda_k2"):
            params[key] = draw(key,(spec.depth,),0.1)
        params["rms_gain"] = np.ones(2*spec.depth,dtype=dtype)
    return params

@lru_cache(maxsize=128)
def positions(length, width):
    times = np.arange(length)[:,None]
    phases = times * np.exp(-math.log(10000.)*np.arange(0,width,2)/width)
    x = np.zeros((length,width))
    x[:,::2] = np.sin(phases)
    x[:,1::2] = np.cos(phases[:,:width//2])
    return x * 0.25

@lru_cache(maxsize=128)
def basis(depth, control):
    rng = np.random.default_rng(1984 + depth)
    if control == "permute":
        return np.eye(depth)[:,rng.permutation(depth)].copy()
    q,r = np.linalg.qr(rng.normal(size=(depth,depth)))
    return q * np.where(np.diag(r) < 0,-1.,1.)

@lru_cache(maxsize=128)
def directions(length, depth, stream):
    x = np.random.default_rng(407 + stream + 1009*depth).normal(size=(length,depth))
    return x / np.linalg.norm(x,axis=-1,keepdims=True)

def work(spec, length):
    """Per-example dense forward scalar-op model at padded length, not hardware FLOPs.
    A multiply and an add each cost one; a transcendental costs one for this proxy.
    Include position-wise projections and task readout; report optimizer steps separately.
    """
    t,w,h,d = length,spec.width,spec.heads,spec.depth
    readout = 2*w*spec.outputs*(t if spec.lm else 1)
    if spec.mode == "mean":
        return int(readout+2*t*w)
    base = 8*t*w*w + readout + 2*t*w
    pair = t*t*d
    dot = 4*pair + 5*t*t
    feature = dot + 2*t*d + t*t
    head = {"dot":dot,"feature_matrix":feature,"cos":dot+6*t*d,"l1":5*pair+5*t*t,
            "l2":6*pair+6*t*t,"rank_control":dot+6*t*d,"hybrid":feature+2*pair+2*t*t,
            "differential":12*t*d,"differential_sum":8*t*d+2*pair+5*t*t,
            "april_cross":(8*pair if spec.lm else 9*t*d),"ye":dot+6*t*d+2*t*t}
    modes = [MIX[i%len(MIX)] for i in range(h)] if spec.mode=="mixed" else [spec.mode]*h
    return int(base + sum(head[m] for m in modes))
