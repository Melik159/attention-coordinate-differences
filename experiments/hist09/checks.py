"""Pre-fit graph interventions, mathematical falsification and measured attention diagnostics."""
import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path
import numpy as np
import torch
from .model import LM,Shape,CORE,CAUSES,SPECIAL,SCALE,metric_design,counts
from .data import ROOT


def engine_hash():
    h=hashlib.sha256()
    for name in ("model.py","checks.py","data.py","run.py"):
        p=Path(__file__).with_name(name)
        if p.exists():h.update(p.read_bytes())
    h.update((ROOT/"configs/hist09/design.json").read_bytes())
    import attention_score_change.historical.common as init
    h.update(Path(init.__file__).read_bytes())
    return h.hexdigest()


def algebra():
    report=[]
    for d in (2,4,8,16,32,64):
        rng=np.random.default_rng(1909+d)
        Ls,D=metric_design(d,1,0,"H2024-N");L=Ls[0];ev,U=np.linalg.eigh(L)
        prediction=2-2*np.cos(np.pi*np.arange(d)/d)
        test=lambda a,b:np.max(np.abs(a-b))
        q,k=rng.normal(size=(2,7,d))
        err=test((q@D.T)@(k@D.T).T,q@L@k.T)
        shift=test(q@L@k.T,(q+rng.normal(size=(7,1)))@L@(k+rng.normal(size=(7,1))).T)
        rev=np.eye(d)[::-1];assert test(rev@L@rev.T,L)<1e-11
        perm=rng.permutation(d);R,_=np.linalg.qr(rng.normal(size=(d,d)))
        pjump=test(q@L@k.T,q[:,perm]@L@k[:,perm].T)
        rjump=test(q@L@k.T,(q@R)@L@(k@R).T)
        spec=test(prediction,ev)
        assert max(err,shift,spec)<1e-9 and np.linalg.matrix_rank(L)==d-1 and np.linalg.matrix_rank(D)==d-1
        assert np.max(abs(L@np.ones(d)))==0 and math.isclose(np.trace(L@L),6*d-8)
        if d>4:assert min(pjump,rjump)>1e-5
        norms={}
        for alpha in (0,.1,.25,.5,1,2):
            M=np.eye(d)+alpha*L
            expected=math.sqrt(d+4*alpha*(d-1)+alpha**2*(6*d-8))
            assert abs(np.linalg.norm(M)-expected)<1e-9
            norms[str(alpha)]=expected
        a,b=rng.normal(size=(2,20000,d));raw=(a@L*b).sum(1)
        var=float((raw/np.linalg.norm(L)).var())
        assert abs(var-1)<.09
        root=(U*np.sqrt(ev.clip(0)))@U.T
        assert test((q@root)@(k@root).T,q@L@k.T)<1e-9
        tq=torch.tensor(q,requires_grad=True);tk=torch.tensor(k,requires_grad=True)
        g=torch.tensor(rng.normal(size=(7,7)));tl=torch.tensor(L)
        ((tq@tl@tk.T)*g).sum().backward()
        grad=test(tq.grad.numpy(),g.numpy()@k@L);assert grad<1e-9
        assert np.max(abs(tq.grad.numpy().sum(1)))<1e-9 and np.max(abs(tk.grad.numpy().sum(1)))<1e-9
        null=test((np.ones_like(q)@L)@k.T,np.zeros((7,7)))
        # Temperature monotonicity for a fixed row profile.
        logits=torch.tensor(q@L@k.T)
        ent=lambda t:-(t.softmax(-1)*t.log_softmax(-1)).sum(-1)
        assert torch.all(ent(2*logits)<=ent(logits)+1e-10)
        for variant in ("SPECTRAL-MATCH","H2024-P","H2024-R"):
            m=metric_design(d,2,0,variant)[0];assert test(np.linalg.eigvalsh(m),ev)<1e-10
        report.append(dict(depth=d,rank=d-1,spectrum=ev.tolist(),positive_condition=ev[-1]/ev[1],
            full_condition="singular",D_positive_condition=math.sqrt(ev[-1]/ev[1]),variance_iid=var,
            matrix_error=float(err),translation_error=float(shift),null_error=float(null),gradient_error=float(grad),
            permutation_effect=float(pjump),rotation_effect=float(rjump),normalizers=norms))
    return report


def functional(model,device,trace=False):
    """Intervene on this actual instance. Explicit padding includes a gap and an all-empty row."""
    s=model.s; ids=torch.tensor([[2,5,7,3,8,12,0,0],[2,7,0,8,9,6,4,5],[0]*8],device=device)
    valid=ids!=0; gate=torch.ones((s.layers,model.physical),device=device)
    class Serving(torch.nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,x,v,g):return self.m(x,v,g)
    serve=Serving(model)
    if trace:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",torch.jit.TracerWarning)
            serve=torch.jit.trace(serve,(ids,valid,gate),check_trace=False)
    with torch.no_grad():
        base=serve(ids,valid,gate);assert tuple(base.shape)==(3,8,s.vocab) and torch.isfinite(base).all()
        other=ids.clone();other[:,5:]=torch.where(valid[:,5:],(other[:,5:]+1)%s.vocab,0)
        future=float((serve(other,valid,gate)[:,:5]-base[:,:5]).abs().max())
        other=ids.clone();other[~valid]=13
        padding=float((serve(other,valid,gate)-base).abs().max())
        per_head=[];override=[]
        for i,layer in enumerate(model.layers):
            for j in range(model.physical):
                g=gate.clone();g[i,j]=0
                per_head.append(float((serve(ids,valid,g)-base).abs().max()))
            p=layer.attn.query;save=p.clone()
            gen=torch.Generator().manual_seed(2024+i)
            try:
                p.add_(torch.randn(p.shape,generator=gen).to(p)*.15)
                override.append(float((serve(ids,valid,gate)-base).abs().max()))
            finally:p.copy_(save)
        _,details=model(ids,valid,details=True)
        norm=0.
        for layer,((q,k,z,probs,m,signed),_) in zip(model.layers,details):
            assert torch.all(probs.masked_select(~m.expand_as(probs))==0)
            norm=max(norm,float((probs.sum(-1)-valid[:,None,:].to(probs)).abs().max()))
            if signed is not None:
                a=layer.attn
                lam=(a.lambda_q1@a.lambda_k1).exp()-(a.lambda_q2@a.lambda_k2).exp()+a.lambda_init
                norm=max(norm,float((signed.sum(-1)-valid[:,None,:]*(1-lam)).abs().max()))
        assert max(padding,future,norm)<5e-5 and min(override+per_head)>1e-9,(s.profile,model.variant,padding,future,norm,override,per_head)
    if trace:
        model.zero_grad(set_to_none=True);out=model(ids,valid)
        weight=torch.randn(out.shape,generator=torch.Generator().manual_seed(797)).to(out)
        (out*weight).sum().backward()
        for name,p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.norm())>0,(name,model.variant)
        model.zero_grad(set_to_none=True)
    return dict(perturb_by_layer=override,head_ablation=per_head,mask_error=padding,future_error=future,row_sum_error=norm,
                traced_ops=sorted({node.kind() for node in serve.inlined_graph.nodes()}) if trace else [])


def spectral(a):
    x=torch.linalg.svdvals(a.detach().double().cpu());p=x/x.sum().clamp_min(1e-30)
    return dict(singular=x.tolist(),effective_rank=float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum())))


@torch.no_grad()
def diagnostics(model,x):
    out,records=model(x,details=True);all_layers=[];valid=x!=0
    for layer,((q,k,z,probs,m,signed),hidden) in zip(model.layers,records):
        att=layer.attn;heads=[]
        for h in range(model.s.heads):
            allowed=m[:,0]
            logits=z[:,h][allowed];p=probs[:,h];ent=-(p*p.clamp_min(1e-30).log()).sum(-1)[valid]
            def weights(w):return w.reshape(model.s.width,model.s.heads,model.s.depth)[:,h]
            heads.append(dict(q=spectral(weights(att.query)),k=spectral(weights(att.key)),
                         q_activation=spectral(q[:,h][valid]),k_activation=spectral(k[:,h][valid]),
                         allowed_logit_variance=float(logits.var(unbiased=False)),entropy_nats=float(ent.mean()),
                         attention_map=p[0].detach().cpu().tolist(),
                         metric_eigenvalues=torch.linalg.eigvalsh(att.matrix(q)[h].detach().double().cpu()).tolist()))
        coeff=att.coefficient()
        all_layers.append(dict(heads=heads,coefficient=None if coeff is None else coeff.detach().cpu().tolist(),
               hidden_spectrum=spectral(hidden[valid]-hidden[valid].mean(0)), signed_map=None if signed is None else signed[0].cpu().tolist(),
               differential_mask=att.differential_heads.cpu().tolist() if hasattr(att,"differential_heads") else None))
    return all_layers


def make_gate(profile,modes,device):
    s=Shape.make(profile);rows={}
    for mode in modes:
        model=LM(s,mode,3107).to(device);actual=sum(p.numel() for p in model.parameters())
        assert counts(s,mode)==(actual,sum(p.numel() for p in model.parameters() if p.requires_grad))
        rows[mode]=functional(model,device,True)
    return dict(profile=profile,engine=engine_hash(),device=str(device),torch=str(torch.__version__),rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profiles",nargs="+",default=["diagnostic","heads","1m"])
    p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu")
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"math.json").write_text(json.dumps(algebra(),indent=2)+"\n")
    for name in a.profiles:
        modes=CORE+list(CAUSES) if name=="diagnostic" else list(SPECIAL if name=="heads" else SCALE)
        result=make_gate(name,modes,torch.device(a.device));(a.out/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
        print(name,len(result["rows"]),flush=True)
