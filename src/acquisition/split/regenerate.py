"""Regenerate the frozen layer spectrum with its original matrix-free solver."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM


def norm(t):
    return float(torch.linalg.vector_norm(t.double()))


def log(s):
    print(s, flush=True)


class PrivateMoE(nn.Module):

    def __init__(self, dense):
        super().__init__()
        self.dense = dense
        self.dense.requires_grad_(False)
        self.M = nn.Parameter(torch.zeros_like(dense.down_proj.weight))
        self.U = nn.Parameter(torch.zeros(576))
        self.register_buffer('c', torch.tensor([0.5, 0.5, -0.5, -0.5]))

    def forward(self, h):
        phi = F.silu(self.dense.gate_proj(h)) * self.dense.up_proj(h)
        y = self.dense.down_proj(phi)
        p = torch.softmax((h @ self.U).unsqueeze(-1) * self.c, dim=-1)
        return y + (p * self.c).sum(-1, keepdim=True) * F.linear(phi, self.M)


def capture(model, dense, ids):
    hs = []
    ps = []
    gs = []
    for n, row in enumerate(ids):
        cache = {}

        def hook(mod, args, y):
            h = args[0].detach()
            cache['h'] = h
            cache['phi'] = (F.silu(mod.gate_proj(h)) * mod.up_proj(h)).detach()
            cache['y'] = y.detach().requires_grad_(True)
            return cache['y']
        handle = dense.register_forward_hook(hook)
        try:
            loss = model(input_ids=row[None], labels=row[None], use_cache=False).loss
            g = torch.autograd.grad(loss, cache['y'])[0] / len(ids)
        finally:
            handle.remove()
        hs.append(cache['h'].reshape(-1, 576))
        ps.append(cache['phi'].reshape(-1, 1536))
        gs.append(g.detach().reshape(-1, 576))
        if (n + 1) % 8 == 0:
            log(f'F0 adjoint capture {n + 1}/{len(ids)}')
    return (torch.cat(hs), torch.cat(ps), torch.cat(gs))


class CrossOperator:

    def __init__(self, h, p, g, coef=0.25):
        self.h = h
        self.p = p
        self.g = g
        self.coef = coef
        self.calls = 0

    def ct(self, u):
        self.calls += 1
        return -self.coef * (self.g.T @ ((self.h @ u).unsqueeze(-1) * self.p))

    def c(self, m):
        self.calls += 1
        return -self.coef * (self.h.T @ (self.g * F.linear(self.p, m)).sum(-1))

    def gram(self, u):
        return self.c(self.ct(u))


def spectrum(op):
    q = torch.randn(576, 4, generator=torch.Generator().manual_seed(2026100803))
    q = torch.linalg.qr(q).Q
    for it in range(1, 513):
        y = torch.stack([op.gram(q[:, k]) for k in range(4)], dim=1)
        q = torch.linalg.qr(y).Q
        if it < 24:
            continue
        if it % 8:
            continue
        vraw = torch.stack([op.ct(q[:, k]) for k in range(4)], dim=-1)
        small = vraw.flatten(0, 1).T.double() @ vraw.flatten(0, 1).double()
        vals, rot = torch.linalg.eigh(small)
        order = torch.arange(3, -1, -1)
        vals = vals[order]
        rot = rot[:, order].float()
        u = q @ rot
        s = vals.clamp_min(0).sqrt()
        v = torch.einsum('abk,kl->abl', vraw, rot) / s.float()
        residual = []
        for k in range(4):
            residual.append(max(norm(op.c(v[:, :, k]) - s[k].float() * u[:, k]), norm(op.ct(u[:, k]) - s[k].float() * v[:, :, k])) / float(s[k]))
        log(f'Cross-Hessian iteration {it}: s1={s[0]:.8g}; leading residual={residual[0]:.3g}')
        if residual[0] <= 0.0001:
            return (s, u, v, residual, it)
    raise RuntimeError('CROSS_HESSIAN_NUMERICS_FAIL')


def validate_hvp(model, moe, h, p, g, ids):
    original = moe.c.clone()
    gen = torch.Generator().manual_seed(2026100804)
    d = torch.randn(576, 1536, generator=gen)
    d = d / norm(d)
    contrasts = [torch.tensor([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2), torch.tensor([1.0, 1.0, -2.0, 0.0]) / math.sqrt(6), torch.tensor([1.0, 1.0, 1.0, -3.0]) / math.sqrt(12)]
    evidence = []
    for c in [original] + contrasts:
        moe.c.copy_(c)
        moe.M.data.zero_()
        moe.U.data.zero_()
        loss = model(input_ids=ids[:1], labels=ids[:1], use_cache=False).loss
        gm = torch.autograd.grad(loss, moe.M, create_graph=True)[0]
        actual = -torch.autograd.grad((gm * d).sum(), moe.U)[0].detach()
        coef = float((c.square().sum() / 4).item())
        sub = CrossOperator(h[:256], p[:256], g[:256] * 32, coef)
        expected = sub.c(d)
        error = norm(actual - expected) / max(norm(expected), 1e-30)
        evidence.append(dict(contrast=c.tolist(), coefficient=coef, hvp_relative_error=error))
        assert error <= 0.0001, 'CROSS_HESSIAN_NUMERICS_FAIL'
    moe.c.copy_(original)
    return evidence

def save_operator(path, h, phi, g, s, u, v):
    mu = .017010007119361258
    eta = 11.757784614467004
    amplitude = .017926377843768725 * math.sqrt(mu)
    seeds = np.arange(2026102701,2026102709,dtype=np.int64)
    shape_and_directions = (((576,1536),[]), ((576,),[]))
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        for shape, directions in shape_and_directions:
            z = rng.standard_normal(shape,dtype=np.float64)
            z /= np.linalg.norm(z.ravel())
            directions.append((z/math.sqrt(2*mu)).astype(np.float32))
    _, x_directions = shape_and_directions[0]
    _, u_directions = shape_and_directions[1]
    np.savez_compressed(path,h=h,phi=phi,g=g,s=s,u=u,v=v,direction_seeds=seeds,
                        X_directions=np.stack(x_directions),U_directions=np.stack(u_directions),
                        mu=np.asarray(mu),eta_X=np.asarray(eta),eta_U=np.asarray(eta),
                        A_large=np.asarray(amplitude),A_small=np.asarray(amplitude/2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import hashlib

    def digest(path):
        with path.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()

    bind=json.loads(Path(__file__).with_name('bindings.json').read_text())
    for row in bind['model_files']:
        assert digest(args.model/row['name']) == row['expected_sha256'],row['name']
    assert digest(args.source)==bind['F0']['expected_sha256']
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model=AutoModelForCausalLM.from_pretrained(str(args.model),dtype=torch.float32,
                                    local_files_only=True,attn_implementation='eager',
                                    trust_remote_code=False,use_safetensors=True).eval()
    model.requires_grad_(False)
    assert (model.config.hidden_size,model.config.intermediate_size,model.config.num_hidden_layers)==(576,1536,30)
    ids=torch.from_numpy(np.load(args.source,allow_pickle=False))
    assert ids.shape==(32,256)
    dense=model.model.layers[20].mlp
    h,p,g=capture(model,dense,ids)
    op=CrossOperator(h,p,g)
    s,u,v,residual,it=spectrum(op)
    moe=PrivateMoE(dense)
    model.model.layers[20].mlp=moe
    hvp=validate_hvp(model,moe,h,p,g,ids)
    symmetry=[]
    for rec in hvp[1:]:
        sop=CrossOperator(h,p,g,rec['coefficient'])
        uk=u[:,0].clone()
        for _ in range(24):
            uk=sop.gram(uk)
            uk=uk/norm(uk)
        symmetry.append(norm(sop.ct(uk)))
    spread=(max(symmetry)-min(symmetry))/np.mean(symmetry)
    assert spread<=1e-5
    np.savez(args.output/'leading_spectrum.npz',s=s.numpy(),u=u.numpy(),v=v.numpy(),
             relative_residuals=residual,iterations=it,helmert_s1=symmetry)
    save_operator(args.output/'operator.npz',h.numpy(),p.numpy(),g.numpy(),
                  s.numpy(),u.numpy(),v.numpy())
    (args.output/'receipt.json').write_text(json.dumps(dict(hvp=hvp,spread=float(spread),
        spectrum_sha256=digest(args.output/'leading_spectrum.npz'),
        operator_sha256=digest(args.output/'operator.npz'),
        frozen_spectrum_sha256=bind['spectrum']['expected_sha256']),indent=2)+'\n')


if __name__=='__main__':
    main()
