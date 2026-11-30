"""Causal LM and auditable metric families. Q/K/V are [batch, head, token, channel]."""
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from attention_score_change.historical.common import initial, positions, Spec
from .data import ROOT

DESIGN=json.loads((ROOT/"configs/hist09/design.json").read_text())
SEEDS=DESIGN["seeds"]
CORE=["A0","H2024","H2024-N","H2024-P","H2024-R","RANK-MATCH","RANDOM-PSD","SPECTRAL-MATCH",
      "LEARNED-PSD","HYBRID-0.1","HYBRID-0.25","HYBRID-0.5","HYBRID-1","HYBRID-2",
      "HYBRID-LEARNED","MIXED-50","DIFF-TRANSFORMER"]
CONTINUE=("A0","H2024-N","RANK-MATCH","SPECTRAL-MATCH")
CAUSES=("TEMP-A0","REPARAM-A0","FROZEN-A0","FROZEN-H","WD0-A0","WD0-H")
SPECIAL=("A0","MIXED-25","MIXED-50","MIXED-75","H2024-N","ROUTED")
SCALE=("A0","H2024-N","SPECTRAL-MATCH")
ALIASES={"HYBRID-0":"A0","HYBRID-FIXED":"HYBRID-1","MIXED-0":"A0","MIXED-100":"H2024-N","MIXED-HEADS":"MIXED-50"}

@dataclass(frozen=True)
class Shape:
    profile:str
    width:int
    heads:int
    layers:int
    vocab:int=1024

    @classmethod
    def make(cls,name,vocab=1024):return cls(name,*DESIGN["profiles"][name],vocab)

    @property
    def depth(self):return self.width//self.heads

    @property
    def residual(self):return self.profile!="diagnostic"


def seed_for(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")


def orthogonal(rng,d):
    u,r=np.linalg.qr(rng.normal(size=(d,d)))
    return u*np.where(np.diag(r)<0,-1,1)


def metric_design(d,heads,layer,variant):
    """Return unscaled matrices, path stencil and deterministic orientation controls."""
    stencil=np.diff(np.eye(d),axis=0);L=stencil.T@stencil
    eig=np.linalg.eigvalsh(L).clip(0);eig[0]=0
    mats=[]
    for h in range(heads):
        rng=np.random.default_rng(seed_for(f"hist09/metric/{variant}/{layer}/{h}/{d}"))
        if variant=="H2024-P":
            u=np.eye(d)[:,rng.permutation(d)];m=u@L@u.T
        elif variant=="H2024-R":
            u=orthogonal(rng,d);m=u@L@u.T
        elif variant=="SPECTRAL-MATCH":
            u=orthogonal(rng,d);m=(u*eig)@u.T
        elif variant=="RANDOM-PSD":
            a=rng.normal(size=(d,d-1));m=a@a.T
        elif variant=="RANK-MATCH":
            m=np.eye(d)-np.ones((d,d))/d
        else:m=L
        mats.append(m)
    return np.stack(mats),stencil


def mask_for(valid):
    t=valid.shape[1]
    return valid[:,None,:,None]&valid[:,None,None,:]&torch.ones((t,t),dtype=torch.bool,device=valid.device).tril()


def norm_map(logits,mask):
    return torch.softmax(logits.masked_fill(~mask,torch.finfo(logits.dtype).min),-1)*mask


class Attention(nn.Module):
    def __init__(self,shape,variant,layer,seed):
        super().__init__()
        variant=ALIASES.get(variant,variant)
        if variant not in set(CORE+list(CAUSES)+list(SPECIAL)):raise ValueError(variant)
        self.shape=shape;self.variant=variant;self.layer=layer
        h,d,w=shape.heads,shape.depth,shape.width
        if variant=="DIFF-TRANSFORMER" and h%2:raise ValueError("Ye requires an even head count")
        params=initial(Spec("dot",w,h,1,1),seed+10007*layer)
        for name in ("query","key","value","out"):
            self.register_parameter(name,nn.Parameter(torch.from_numpy(params[name].copy())))
        m,stencil=metric_design(d,h,layer,variant)
        self.register_buffer("fixed",torch.tensor(m,dtype=torch.float64),persistent=False)
        self.register_buffer("identity",torch.eye(d,dtype=torch.float64),persistent=False)
        self.scale=math.sqrt(6*d-8)
        if variant=="LEARNED-PSD":
            self.factor=nn.Parameter(torch.tensor(np.stack([stencil.T]*h),dtype=torch.float32))
        if variant in ("HYBRID-LEARNED","ROUTED"):
            init=0. if variant=="ROUTED" else math.log(math.expm1(.5))
            self.rho=nn.Parameter(torch.full((h,),init))
        if variant.startswith("MIXED-"):
            n=round(h*int(variant.split("-")[1])/100)
            selection=[(i-layer)%h<n for i in range(h)]
            self.register_buffer("differential_heads",torch.tensor(selection),persistent=False)
        if variant=="DIFF-TRANSFORMER":
            self.lambda_init=.8-.6*math.exp(-.3*layer)
            yp=initial(Spec("ye",w,h,1,1),seed+layer*10007)
            for name in ("lambda_q1","lambda_k1","lambda_q2","lambda_k2","rms_gain"):
                self.register_parameter(name,nn.Parameter(torch.from_numpy(yp[name].copy())))
        if variant=="REPARAM-A0":
            val,u=np.linalg.eigh(m[0]);val[0]=0
            root=(u*np.sqrt(np.maximum(val,0)*math.sqrt(d)/self.scale))@u.T
            with torch.no_grad():
                for p in (self.query,self.key):
                    p.copy_((p.view(w,h,d).double()@torch.tensor(root)).reshape(w,w))
        if variant in ("FROZEN-A0","FROZEN-H"):
            self.query.requires_grad_(False);self.key.requires_grad_(False)

    def coefficient(self):
        if self.variant=="ROUTED":return torch.sigmoid(self.rho)
        if self.variant=="HYBRID-LEARNED":return F.softplus(self.rho)
        return None

    def matrix(self,ref):
        """Effective metric including theoretical temperature, one per head."""
        v=self.variant;h,d=self.shape.heads,self.shape.depth
        eye=self.identity.to(ref).expand(h,d,d);m=self.fixed.to(ref)
        if v in ("A0","TEMP-A0","REPARAM-A0","FROZEN-A0","WD0-A0","DIFF-TRANSFORMER"):
            return eye/math.sqrt(d)*(self.scale if v=="TEMP-A0" else 1)
        if v=="H2024":return m
        if v=="LEARNED-PSD":m=self.factor@self.factor.transpose(-1,-2)
        elif v.startswith("HYBRID-") or v=="ROUTED":
            alpha=self.coefficient()
            if alpha is None:alpha=float(v.split("-")[1])
            else:alpha=alpha[:,None,None]
            m=(1-alpha)*eye+alpha*m if v=="ROUTED" else eye+alpha*m
        elif v.startswith("MIXED-"):
            return torch.where(self.differential_heads[:,None,None],m/self.scale,eye/math.sqrt(d))
        return m/m.square().sum((-1,-2),keepdim=True).sqrt().clamp_min(1e-12)

    def forward(self,x,valid,head_gate=None,details=False):
        s=self.shape;v=self.variant;b,t,_=x.shape
        def project(p):return (x@p).reshape(b,t,s.heads,s.depth).transpose(1,2)
        q,k,values=project(self.query),project(self.key),project(self.value)
        mask=mask_for(valid)
        if v in ("H2024","H2024-N","FROZEN-H","WD0-H"):
            dq=q[...,1:]-q[...,:-1];dk=k[...,1:]-k[...,:-1]
            logits=dq@dk.transpose(-1,-2)
            if v!="H2024":logits=logits/self.scale
        elif v in ("A0","FROZEN-A0","WD0-A0","TEMP-A0","REPARAM-A0","DIFF-TRANSFORMER"):
            logits=(q@k.transpose(-1,-2))/math.sqrt(s.depth)
            if v=="TEMP-A0":logits=logits*self.scale
        else:
            logits=(q@self.matrix(q))@k.transpose(-1,-2)
        probs=norm_map(logits,mask)
        signed=None
        if v=="DIFF-TRANSFORMER":
            lam=(self.lambda_q1@self.lambda_k1).exp()-(self.lambda_q2@self.lambda_k2).exp()+self.lambda_init
            signed=probs[:,::2]-lam*probs[:,1::2]
            wide=values.transpose(1,2).reshape(b,t,s.heads//2,2*s.depth).transpose(1,2)
            context=signed@wide
            context=context*torch.rsqrt(context.square().mean(-1,keepdim=True)+1e-5)*self.rms_gain*(1-self.lambda_init)
        else:context=probs@values
        if head_gate is not None:context=context*head_gate[None,:,None,None]
        out=context.transpose(1,2).reshape(b,t,s.width)@self.out
        return out, ((q,k,logits,probs,mask,signed) if details else None)


class Block(nn.Module):
    def __init__(self,s,v,i,seed):
        super().__init__();self.attn=Attention(s,v,i,seed);self.residual=s.residual
        if self.residual:
            self.norm1=nn.LayerNorm(s.width);self.norm2=nn.LayerNorm(s.width)
            self.up=nn.Linear(s.width,s.width*4,bias=False);self.down=nn.Linear(s.width*4,s.width,bias=False)
            with torch.no_grad():
                gen=torch.Generator().manual_seed(seed_for(f"hist09/ff/{seed}/{i}"))
                for p in (self.up.weight,self.down.weight):
                    p.copy_(torch.randn(p.shape,generator=gen)/math.sqrt(p.shape[1]))

    def forward(self,x,valid,gate,details):
        a,record=self.attn(self.norm1(x) if self.residual else x,valid,gate,details)
        if not self.residual:return a,record
        x=x+a
        return x+self.down(F.gelu(self.up(self.norm2(x)))),record


class LM(nn.Module):
    def __init__(self,s,variant,seed):
        super().__init__();self.s=s;self.variant=ALIASES.get(variant,variant)
        params=initial(Spec("dot",s.width,s.heads,s.vocab,s.vocab if not s.residual else 1,True),seed)
        self.embed=nn.Parameter(torch.from_numpy(params["embed"])*(.2 if s.residual else 1))
        self.bias=nn.Parameter(torch.zeros(s.vocab))
        if s.residual:self.final_norm=nn.LayerNorm(s.width)
        else:self.readout=nn.Parameter(torch.from_numpy(params["readout"]))
        self.layers=nn.ModuleList(Block(s,self.variant,i,seed) for i in range(s.layers))
        self.register_buffer("pos",torch.tensor(positions(32,s.width),dtype=torch.float64),persistent=False)

    @property
    def physical(self):return self.s.heads//2 if self.variant=="DIFF-TRANSFORMER" else self.s.heads

    def forward(self,ids,valid=None,gates=None,details=False):
        if valid is None:valid=ids!=0
        x=F.embedding(ids,self.embed)+self.pos[:ids.shape[1]].to(self.embed)
        records=[]
        for i,layer in enumerate(self.layers):
            x,r=layer(x,valid,None if gates is None else gates[i],details)
            if details:records.append((r,x))
        x=x*valid[:,:,None]
        out=(self.final_norm(x)@self.embed.T if self.s.residual else x@self.readout)+self.bias
        return (out,records) if details else out


def counts(s,variant):
    """Exact trainable/total parameters, dense floating multiply/add training FLOP estimate separately."""
    d,h,w,l=s.depth,s.heads,s.width,s.layers
    total=(s.vocab*w+s.vocab+(2*w if s.residual else w*s.vocab)) + l*(4*w*w+(8*w*w+4*w if s.residual else 0))
    if variant=="LEARNED-PSD":total+=l*h*d*(d-1)
    if variant in ("HYBRID-LEARNED","ROUTED"):total+=l*h
    if variant=="DIFF-TRANSFORMER":total+=l*6*d
    return total,total-(2*l*w*w if variant.startswith("FROZEN-") else 0)


def flops_per_sequence(s,v,t=32):
    """Forward matmul FLOPs (dense padded kernels); training estimate 3x forward. Excludes nonlinear/optimizer ops."""
    w,d,h=s.width,s.depth,s.heads
    pairs=4*t*t*w
    if v in ("H2024","H2024-N","FROZEN-H","WD0-H"):pairs-=2*t*t*h
    if v=="DIFF-TRANSFORMER":pairs=4*t*t*w
    direct=("A0","TEMP-A0","FROZEN-A0","WD0-A0","REPARAM-A0","H2024","H2024-N","WD0-H","FROZEN-H","DIFF-TRANSFORMER")
    extra=0 if v in direct else 2*t*w*d
    return 2*t*w*s.vocab+s.layers*(8*t*w*w+pairs+extra+(16*t*w*w if s.residual else 0))
