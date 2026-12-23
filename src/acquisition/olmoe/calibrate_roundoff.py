"""Calibrate order sensitivity from independent native scatter evaluations."""
import json

import numpy as np
import torch
from torch.nn import functional as F

import engine as e
from deterministic_index import install
from runtime_config import O

U32 = 2.0**-24
U64 = 2.0**-53


def gamma(n, u):
    return n*u/(1-n*u)


install(e)
torch.set_num_threads(6)
torch.use_deterministic_algorithms(True)
contrast=e.C.detach().cpu().double().numpy()
absolute_contrast=np.abs(contrast)
boundary=[]


class MeteredSelect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, alpha, sel):
        ctx.save_for_backward(sel)
        ctx.width=alpha.numel()
        return alpha[sel]

    @staticmethod
    def backward(ctx, value):
        (sel,)=ctx.saved_tensors
        hot=F.one_hot(sel.reshape(-1),ctx.width).to(value.dtype)
        estimate = hot.T@value.reshape(-1)
        with torch.no_grad():
            index=sel.detach().cpu().numpy().ravel()
            operands=value.detach().cpu().double().numpy().ravel()
            assert np.isfinite(operands).all()
            counts=np.bincount(index,minlength=ctx.width)
            total=np.bincount(index,weights=operands,minlength=ctx.width)
            absolute=np.bincount(index,weights=np.abs(operands),minlength=ctx.width)
            n=np.maximum(counts-1,0)
            count_error=gamma(n,U64)*absolute
            upper_sum=absolute/(1-gamma(n,U64))
            sum_error=count_error+gamma(n,U32)*upper_sum
            scatter=estimate.detach().cpu().double().numpy()
            assert np.all(np.abs(scatter-total)<=sum_error)
            reference=contrast.T@total
            projection_error=(absolute_contrast.T@sum_error +
                (gamma(2*ctx.width,U32)+gamma(2*ctx.width,U64))*
                (absolute_contrast.T@(np.abs(total)+sum_error)))
            # These diagnostic reductions vary evaluation order only.
            flat=sel.flatten()
            operand=value.flatten()
            width=flat.numel()
            orders=(torch.arange(width,device=flat.device),
                    torch.arange(width-1,-1,-1,device=flat.device),
                    torch.arange(width,device=flat.device).roll(width//4),
                    torch.arange(width,device=flat.device).roll(width//2))
            deviations=[]
            deterministic=torch.are_deterministic_algorithms_enabled()
            torch.use_deterministic_algorithms(False)
            try:
                for order in orders:
                    native=torch.zeros(ctx.width,device=value.device,dtype=value.dtype)
                    native.index_add_(0,flat[order],operand[order])
                    actual=(e.C.T@native).cpu().double().numpy()
                    deviations.append(np.abs(actual-reference))
            finally:
                torch.use_deterministic_algorithms(deterministic)
            native_max=np.max(deviations,axis=0)
            assert np.all(native_max<=projection_error)
            boundary.append((reference,projection_error,int(counts.max()),native_max))
        return estimate, None


e.deterministic_expert_select=MeteredSelect.apply
head,norm=e.load_suffix()
max_terms=0
max_fraction=0.


def take(projected):
    global max_terms,max_fraction
    assert len(boundary)==1,len(boundary)
    ref,err,num,native_max=boundary.pop()
    max_terms=max(max_terms,num)
    difference=np.abs(projected[:6]-ref)
    assert np.all(difference<=err),(difference.tolist(),err.tolist())
    hit=np.divide(difference,err,out=np.zeros_like(err),where=err!=0)
    max_fraction=max(max_fraction,float(np.max(hit)))
    return np.r_[difference+native_max,np.zeros(6)]


def bank(chunks,state,hessian=False):
    gradients=[]
    hessians=[]
    gradient_bounds=[]
    hessian_bounds=[]
    for c in chunks:
        z=torch.tensor(state,device=e.DEVICE,dtype=e.DTYPE,requires_grad=True)
        loss=e.suffix(z,e.move(c),head,norm)[0]
        g=torch.autograd.grad(loss,z,create_graph=hessian)[0]
        g_np=g.detach().cpu().double().numpy()
        gradient_bounds.append(take(g_np))
        gradients.append(g_np)
        if hessian:
            rows=[]
            row_bounds=[]
            for j in range(12):
                row=torch.autograd.grad(g[j],z,retain_graph=True)[0].detach().cpu().double().numpy()
                row_bounds.append(take(row))
                rows.append(row)
            hessians.append(np.asarray(rows))
            hessian_bounds.append(np.asarray(row_bounds))
        del loss,g,z
    assert len(chunks)==56
    def finish(values,bounds):
        x=np.asarray(values)
        err=np.asarray(bounds)
        # Add separate deviations of the native and deterministic paths
        # from the independent float64 contraction.
        sumabs=(np.abs(x)+err).mean(axis=0)
        total=err.mean(axis=0) + 2*gamma(2*len(chunks)+2,U64)*sumabs
        total[...,6:]=0
        return total
    return (finish(gradients,gradient_bounds),
            finish(hessians,hessian_bounds) if hessian else None)


O.mkdir(parents=True,exist_ok=True)
zero=np.zeros(12)
states=np.array([s*.02*d for d in e.D for s in (-1,1)])
A=e.load_chunks('A')
A_gradient,A_Hraw=bank(A,zero,True)
print('Full Bank A local reduction bound derived',flush=True)
del A
B=e.load_chunks('B')
B_baseline,_=bank(B,zero)
B_gradient=[]
for i,z in enumerate(states,1):
    grad,_=bank(B,z)
    B_gradient.append(grad)
    if i%6==0:
        print('Full Bank B local reduction bounds',i,'/ 24',flush=True)
response=np.asarray(B_gradient)+B_baseline
# Subtraction is float64 and the deltas are assessed only in expert coordinates.
response[:,:6]+=gamma(1,U64)*(response[:,:6]+1.)
np.savez(O/'bounds.npz',Hraw=A_Hraw,gradient_A=A_gradient,z=states,baseline_B=B_baseline,
         gradients_B=B_gradient,responses=response)
(O/'bounds_method.json').write_text(json.dumps(dict(u_fp32=U32,u_fp64=U64,
    max_expert_scatter_terms=max_terms,max_tested_projection_error_fraction=max_fraction,
    projection_terms=64,chunks_per_bank=56,source_full_hessian=True,heldout_states=24,
    scope='empirical on the specified hardware; natural, reverse, quarter and half cyclic order with independent f64 summation'),
  indent=2)+'\n')
print('Reduction bounds recorded',flush=True)
