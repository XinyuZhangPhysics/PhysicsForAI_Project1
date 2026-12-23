from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, math, os, platform, socket, sys, time, traceback
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_TELEMETRY='1')

def _deny(*args, **kwargs):
    raise RuntimeError('NETWORK_PROHIBITED_DURING_E6B_SCIENCE')

socket.create_connection = _deny
try:
    socket.socket.connect = _deny
    socket.socket.connect_ex = _deny
except Exception:
    pass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / 'protocol.json').read_text())
MU = float(P['source_operator']['mu'])
ETA_X = float(P['dynamics']['eta_X'])
ETA_U = float(P['dynamics']['eta_U'])
A_RAW = float(P['dynamics']['raw_amplitude'])
A_CENTRAL = float(P['dynamics']['central_amplitude'])
DELTA = float(P['dynamics']['delta'])
LAYER = int(P['layer_zero_based'])

EVENTS = []
NONLINEAR_GRADIENT_EVALS = 0
TARGET_MODEL_EVALS = {str(j): 0 for j in range(8)}
TARGET_OPERATOR_CAPTURES = {str(j): 0 for j in range(8)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    return array_sha(t.detach().cpu().contiguous().numpy())


def jwrite(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def csvwrite(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f'cannot write empty CSV: {path}')
    keys, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); keys.append(k)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def event(out: Path, action: str, **kw) -> None:
    rec = dict(action=action, time_ns=time.time_ns(), utc=dt.datetime.now(dt.timezone.utc).isoformat(), **kw)
    EVENTS.append(rec); jwrite(out / 'run_event_ledger.json', EVENTS)
    print(action, kw, flush=True)


def gate(cond: bool, label: str, detail: str = '') -> None:
    if not cond:
        raise RuntimeError(f'{label}: {detail}')


def norm_t(x: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(x.double()))


def norm_raw(X: torch.Tensor, U: torch.Tensor) -> float:
    return math.hypot(norm_t(X), norm_t(U))


def dot_raw(X1, U1, X2, U2) -> float:
    return float((X1.double() * X2.double()).sum() + (U1.double() * U2.double()).sum())


def central_norm(X: torch.Tensor, U: torch.Tensor) -> float:
    return math.sqrt(MU) * norm_raw(X, U)


def discover_model() -> Path:
    rev = P['model_revision']
    candidates = []
    if os.environ.get('PFAI_SMOLLM2_DIR'):
        candidates.append(Path(os.environ['PFAI_SMOLLM2_DIR']).expanduser())
    candidates += [
        Path.home() / '.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots' / rev,
        Path.home() / '.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M' / rev,
    ]
    for p in candidates:
        if p.is_dir() and (p / 'config.json').is_file() and any((p / x).is_file() for x in ['model.safetensors','model.safetensors.index.json','pytorch_model.bin']):
            return p.resolve()
    raise FileNotFoundError('Exact pinned SmolLM2 revision not found. Set PFAI_SMOLLM2_DIR; no network fallback is allowed.')


def discover_dataset() -> Path:
    rev = P['dataset_revision']
    candidates = []
    if os.environ.get('PFAI_SLIMPAJAMA_DIR'):
        candidates.append(Path(os.environ['PFAI_SLIMPAJAMA_DIR']).expanduser())
    candidates += [
        Path.home() / '.cache/huggingface/hub/datasets--DKYoon--SlimPajama-6B/snapshots' / rev,
        Path.home() / '.cache/huggingface/hub/datasets--DKYoon--SlimPajama-6B' / rev,
    ]
    for p in candidates:
        if p.is_dir() and list(p.glob(P['dataset_shard_glob'])):
            return p.resolve()
    raise FileNotFoundError('Exact pinned SlimPajama revision/shard not found. Set PFAI_SLIMPAJAMA_DIR; no network fallback is allowed.')


def build_banks(model_dir: Path, dataset_dir: Path, work: Path):
    cfg = P['bank_construction']
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    shards = sorted(dataset_dir.glob(P['dataset_shard_glob']))
    gate(bool(shards), 'DATA_SHARD_NOT_FOUND', str(dataset_dir))
    shard = shards[0]
    selected, seen = [], set(); ordinal = 0
    target_total = int(cfg['total_selected'])
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, columns=['text']):
        texts = batch.column(0).to_pylist()
        ids = tok(texts, add_special_tokens=False, truncation=True, max_length=int(cfg['sequence_length']))['input_ids']
        for text, row in zip(texts, ids):
            if len(row) == int(cfg['sequence_length']):
                ar = np.asarray(row, dtype=np.int64); h = array_sha(ar)
                if h not in seen:
                    seen.add(h)
                    selected.append((ar, dict(shard=str(shard), row_ordinal=ordinal, text_sha256=hashlib.sha256(text.encode()).hexdigest(), token_array_sha256=h)))
            ordinal += 1
            if len(selected) == target_total: break
        if len(selected) == target_total: break
    gate(len(selected) == target_total, 'PINNED_CONTINUATION_REBUILD_FAIL', f'got {len(selected)}, expected {target_total}')
    hprefix = int(cfg['historical_prefix_size'])
    f0 = np.stack([x[0] for x in selected[:int(cfg['F0_size'])]])
    gate(array_sha(f0) == cfg['F0_array_sha256_expected'], 'F0_ARRAY_IDENTITY_FAIL', array_sha(f0))
    historical_hashes = {x[1]['token_array_sha256'] for x in selected[:hprefix]}
    continuation = selected[int(cfg['continuation_start']):int(cfg['continuation_stop'])]
    gate(len(continuation) == int(cfg['continuation_size']), 'CONTINUATION_SIZE_FAIL', str(len(continuation)))
    continuation_hashes = [x[1]['token_array_sha256'] for x in continuation]
    gate(not (set(continuation_hashes) & historical_hashes), 'CONTINUATION_HISTORICAL_OVERLAP')
    perm = np.random.default_rng(int(cfg['continuation_permutation_seed'])).permutation(len(continuation))
    continuation = [continuation[int(k)] for k in perm]
    targets, meta, seen_targets = {}, {}, set()
    bank_dir = work / 'banks'; bank_dir.mkdir(parents=True, exist_ok=True)
    for j in range(int(cfg['target_count'])):
        group = continuation[j*int(cfg['target_size']):(j+1)*int(cfg['target_size'])]
        ar = np.stack([x[0] for x in group]); rows = [x[1] for x in group]
        seqh = [r['token_array_sha256'] for r in rows]
        gate(ar.shape == (int(cfg['target_size']), int(cfg['sequence_length'])), 'TARGET_SHAPE_FAIL', f'T{j}: {ar.shape}')
        gate(not (set(seqh) & historical_hashes), 'TARGET_HISTORICAL_OVERLAP', f'T{j}')
        gate(not (set(seqh) & seen_targets), 'TARGET_TARGET_OVERLAP', f'T{j}')
        seen_targets.update(seqh)
        p = bank_dir / f'T{j}.npy'; np.save(p, ar)
        targets[j] = torch.from_numpy(ar)
        meta[str(j)] = dict(shape=list(ar.shape), file_sha256=sha256_file(p), array_sha256=array_sha(ar), permutation_positions=list(map(int, perm[j*int(cfg['target_size']):(j+1)*int(cfg['target_size'])])), per_sequence_token_sha256=seqh, per_sequence_provenance=rows)
    gate(len(seen_targets) == int(cfg['continuation_size']), 'TARGET_UNIQUENESS_FAIL', str(len(seen_targets)))
    return torch.from_numpy(f0), targets, dict(
        status='SEALED_BEFORE_ANY_TARGET_MODEL_EVALUATION',
        rows_scanned=ordinal, shard=str(shard), shard_sha256=sha256_file(shard),
        historical_prefix_size=hprefix, historical_prefix_unique_hashes=len(historical_hashes), historical_prefix_token_sha256=[x[1]['token_array_sha256'] for x in selected[:hprefix]],
        continuation_size=len(continuation), continuation_permutation_seed=int(cfg['continuation_permutation_seed']), continuation_token_sha256_unpermuted=continuation_hashes,
        continuation_disjoint_from_historical_prefix=True, targets=meta, F0_array_sha256=array_sha(f0), construction=cfg['selection'])


class PrivateMoE(nn.Module):
    def __init__(self, dense):
        super().__init__(); self.dense = dense; dense.requires_grad_(False)
        self.M = nn.Parameter(torch.zeros_like(dense.down_proj.weight)); self.U = nn.Parameter(torch.zeros(576))
        self.register_buffer('c', torch.tensor([0.5,0.5,-0.5,-0.5]))
    def forward(self, h):
        phi = F.silu(self.dense.gate_proj(h)) * self.dense.up_proj(h); y = self.dense.down_proj(phi)
        p = torch.softmax((h @ self.U).unsqueeze(-1) * self.c, dim=-1)
        return y + (p * self.c).sum(-1, keepdim=True) * F.linear(phi, self.M)


def context(model, h):
    pos = torch.arange(h.shape[1])
    if h.ndim == 3: pos = pos.unsqueeze(0).expand(h.shape[0], -1)
    mask = create_causal_mask(config=model.config, inputs_embeds=h, attention_mask=None, past_key_values=None, position_ids=pos)
    rot = model.model.rotary_emb(h, position_ids=pos)
    return dict(attention_mask=mask, position_embeddings=rot, position_ids=pos, use_cache=False)


def prefix_one(model, row):
    with torch.no_grad():
        h = model.model.embed_tokens(row[None]); kw = context(model, h)
        for layer in model.model.layers[:LAYER]: h = layer(h, **kw)
    return h.detach()


def suffix(model, h, ids):
    for layer in model.model.layers[LAYER:]: h = layer(h, **context(model, h))
    logits = model.lm_head(model.model.norm(h)).float()
    return F.cross_entropy(logits[:,:-1].reshape(-1, logits.shape[-1]), ids[:,1:].reshape(-1))


def capture_operator(model, dense, ids, progress='operator'):
    hs, ps, gs = [], [], []
    for n, row in enumerate(ids):
        cache = {}
        def hook(mod, args, y):
            h = args[0].detach(); cache['h'] = h
            cache['phi'] = (F.silu(mod.gate_proj(h)) * mod.up_proj(h)).detach()
            cache['y'] = y.detach().requires_grad_(True); return cache['y']
        handle = dense.register_forward_hook(hook)
        try:
            loss = model(input_ids=row[None], labels=row[None], use_cache=False).loss
            g = torch.autograd.grad(loss, cache['y'])[0] / len(ids)
        finally:
            handle.remove()
        hs.append(cache['h'].reshape(-1,576)); ps.append(cache['phi'].reshape(-1,1536)); gs.append(g.detach().reshape(-1,576))
        if (n+1) % 8 == 0: print(f'{progress} capture {n+1}/{len(ids)}', flush=True)
    return torch.cat(hs), torch.cat(ps), torch.cat(gs)


class FrozenCOperator:
    def __init__(self, h, p, g, coef=.25): self.h=h; self.p=p; self.g=g; self.coef=coef
    def ct(self, u): return -self.coef * (self.g.T @ ((self.h @ u).unsqueeze(-1) * self.p))
    def c(self, m): return -self.coef * (self.h.T @ (self.g * F.linear(self.p, m)).sum(-1))


def top1_singular_pair(op: FrozenCOperator):
    cfg = P['source_operator']; rng = np.random.default_rng(int(cfg['top1_power_seed']))
    u = torch.from_numpy(rng.standard_normal(576).astype(np.float32)); u = u / norm_t(u)
    prev = None; converged = False
    for it in range(1, int(cfg['top1_max_iterations']) + 1):
        m = op.ct(u); nm = norm_t(m); gate(nm > 0, 'SOURCE_TOP1_ZERO_CT')
        v = (m / nm).float(); cu = op.c(v); nc = norm_t(cu); gate(nc > 0, 'SOURCE_TOP1_ZERO_C')
        un = (cu / nc).float()
        if float((un.double()*u.double()).sum()) < 0: un = -un
        diff = norm_t(un-u)
        u = un
        if diff <= float(cfg['top1_vector_tolerance']): converged = True; break
        prev = diff
    m = op.ct(u); rho = norm_t(m); v = (m / rho).float(); cv = op.c(v)
    if float((cv.double()*u.double()).sum()) < 0:
        u = -u; v = -v; m = op.ct(u); rho = norm_t(m); v = (m/rho).float(); cv = op.c(v)
    r1 = norm_t(cv - rho*u) / max(rho,1e-30); r2 = norm_t(op.ct(u) - rho*v) / max(rho,1e-30)
    rel = abs(rho-float(cfg['rho1_expected'])) / float(cfg['rho1_expected'])
    gate(rel <= float(cfg['top1_relative_rho_tolerance_vs_expected']), 'SOURCE_RHO1_REPRODUCTION_FAIL', f'rho={rho} rel={rel}')
    gate(max(r1,r2) <= float(cfg['top1_singular_equation_residual_tolerance']), 'SOURCE_TOP1_RESIDUAL_FAIL', f'{r1},{r2}')
    return rho, u, v, dict(iterations=it, converged_by_vector_tolerance=converged, final_vector_difference=prev if not converged else diff, rho1=rho, rho1_relative_error_vs_expected=rel, C_v_residual=r1, CT_u_residual=r2, u_sha256=tensor_sha(u), v_sha256=tensor_sha(v))


def source_mode(side: str, rho: float):
    eps = float(P['dynamics']['epsilon'][side]); lam = MU*(1.0-eps)
    A = np.array([[-ETA_X*MU, ETA_X*rho],[ETA_U*rho, -ETA_U*lam]], dtype=np.float64)
    ew, ev = np.linalg.eigh(A); k = int(np.argmax(ew)); sigma = float(ew[k]); e = ev[:,k].astype(np.float64)
    if e[0] < 0: e = -e
    return dict(side=side, epsilon=eps, lambda_=lam, sigma_plus=sigma, e_M=float(e[0]), e_U=float(e[1]), increment_matrix=A.tolist())


def initial_state(mode: dict, sign: int, v1: torch.Tensor, u1: torch.Tensor):
    X = (float(sign)*A_RAW*mode['e_M']*v1).float(); U = (float(sign)*A_RAW*mode['e_U']*u1).float()
    return X,U


def make_generic_direction(seed: int):
    rng=np.random.default_rng(seed); gx=rng.standard_normal((576,1536)); gu=rng.standard_normal(576)
    gx/=np.linalg.norm(gx.ravel()); gu/=np.linalg.norm(gu.ravel())
    return torch.from_numpy((gx/math.sqrt(2*MU)).astype(np.float32)), torch.from_numpy((gu/math.sqrt(2*MU)).astype(np.float32))


def assign(moe, state):
    with torch.no_grad(): moe.M.copy_(state[0]); moe.U.copy_(state[1])


def bank_gradient(model, moe, ids, hidden, state, lam, bank):
    global NONLINEAR_GRADIENT_EVALS
    assign(moe,state); gm=torch.zeros_like(moe.M,dtype=torch.float64); gu=torch.zeros_like(moe.U,dtype=torch.float64); losses=[]
    for row,h in zip(ids,hidden):
        loss=suffix(model,h,row[None]); a,b=torch.autograd.grad(loss,(moe.M,moe.U)); gm+=a.detach().double(); gu+=b.detach().double(); losses.append(float(loss.detach()))
    gm/=len(ids); gu/=len(ids); gm+=MU*state[0].double(); gu+=lam*state[1].double()
    NONLINEAR_GRADIENT_EVALS+=1; TARGET_MODEL_EVALS[str(bank)]+=1
    return gm,gu,float(np.mean(losses))


def linear_step(state, op, lam, mixed_sign=1.0):
    X,U=state
    return ((1-ETA_X*MU)*X + mixed_sign*ETA_X*op.ct(U), (1-ETA_U*lam)*U + mixed_sign*ETA_U*op.c(X))


def diagonal_step(state, lam):
    X,U=state; return ((1-ETA_X*MU)*X,(1-ETA_U*lam)*U)


def displacement(z1,z0): return z1[0]-z0[0], z1[1]-z0[1]


def cosine_pair(a,b):
    na=norm_raw(*a); nb=norm_raw(*b)
    return None if min(na,nb) <= DELTA else dot_raw(*a,*b)/(na*nb)


def raw_metrics(obs, source, diag, signflip, z0, v1, u1, sigma):
    dO=displacement(obs,z0); dS=displacement(source,z0); dD=displacement(diag,z0); dF=displacement(signflip,z0)
    nO=central_norm(*dO)
    E=lambda d: central_norm(dO[0]-d[0],dO[1]-d[1])/(nO+DELTA)
    es,ed,ef=E(dS),E(dD),E(dF)
    c=cosine_pair(dO,dS); g=dot_raw(*z0,*dO)/(norm_raw(*z0)**2+DELTA**2)
    mx=float((dO[0].double()*v1.double()).sum()); uu=float((dO[1].double()*u1.double()).sum())
    frac=(mx*mx+uu*uu)/(norm_raw(*dO)**2+DELTA*DELTA)
    return dict(E_source=es,E_diag=ed,E_signflip=ef,R_mix=es/(ed+DELTA),C_source=c,g_obs=g,E_growth=abs(g-sigma)/(abs(sigma)+DELTA),source_pair_capture_fraction=frac,observed_displacement_central=nO,source_displacement_central=central_norm(*dS),source_magnitude_ratio=central_norm(*dS)/(nO+DELTA))


def evaluate_bank(model, moe, ids, bank, source_op, modes, v1, u1):
    hidden=[prefix_one(model,row) for row in ids]; rows=[]; states={}; side_summaries=[]
    for mode in modes:
        side=mode['side']; lam=mode['lambda_']; pair={}
        for sign in [-1,1]:
            z0=initial_state(mode,sign,v1,u1); source=linear_step(z0,source_op,lam); diag=diagonal_step(z0,lam); flip=linear_step(z0,source_op,lam,mixed_sign=-1.0)
            gm,gu,nll=bank_gradient(model,moe,ids,hidden,z0,lam,bank); obs=((z0[0].double()-ETA_X*gm).float(),(z0[1].double()-ETA_U*gu).float())
            met=raw_metrics(obs,source,diag,flip,z0,v1,u1,mode['sigma_plus'])
            rec=dict(bank=bank,side=side,epsilon=mode['epsilon'],lambda_=lam,sign=sign,A_raw=A_RAW,A_central=A_CENTRAL,e_M=mode['e_M'],e_U=mode['e_U'],sigma_source=mode['sigma_plus'],target_NLL_before_update=nll,observed_X_sha256=tensor_sha(obs[0]),observed_U_sha256=tensor_sha(obs[1]),**met)
            rows.append(rec); pair[sign]=dict(z0=z0,obs=obs,source=source,diag=diag,flip=flip,rec=rec)
        dp=displacement(pair[1]['obs'],pair[1]['z0']); dm=displacement(pair[-1]['obs'],pair[-1]['z0'])
        dO=((dp[0]-dm[0])/2,(dp[1]-dm[1])/2); z0=pair[1]['z0']; dS=displacement(pair[1]['source'],z0); dD=displacement(pair[1]['diag'],z0); dF=displacement(pair[1]['flip'],z0)
        nO=central_norm(*dO); es=central_norm(dO[0]-dS[0],dO[1]-dS[1])/(nO+DELTA); ed=central_norm(dO[0]-dD[0],dO[1]-dD[1])/(nO+DELTA); ef=central_norm(dO[0]-dF[0],dO[1]-dF[1])/(nO+DELTA)
        c=cosine_pair(dO,dS); g=dot_raw(*z0,*dO)/(norm_raw(*z0)**2+DELTA**2); mx=float((dO[0].double()*v1.double()).sum()); uu=float((dO[1].double()*u1.double()).sum()); frac=(mx*mx+uu*uu)/(norm_raw(*dO)**2+DELTA*DELTA)
        antisym=norm_raw(dp[0]+dm[0],dp[1]+dm[1])/(norm_raw(*dp)+norm_raw(*dm)+DELTA)
        ss=dict(bank=bank,side=side,epsilon=mode['epsilon'],sigma_source=mode['sigma_plus'],E_source=es,E_diag=ed,E_signflip=ef,R_mix=es/(ed+DELTA),C_source=c,g_obs=g,E_growth=abs(g-mode['sigma_plus'])/(abs(mode['sigma_plus'])+DELTA),growth_sign_match=(g*mode['sigma_plus']>0),source_pair_capture_fraction=frac,sign_pair_antisymmetry=antisym,observed_displacement_central=nO,source_displacement_central=central_norm(*dS),source_magnitude_ratio=central_norm(*dS)/(nO+DELTA))
        side_summaries.append(ss); states[side]=dict(z0=z0,obs_odd=(z0[0]+dO[0],z0[1]+dO[1]),source=pair[1]['source'],diag=pair[1]['diag'])
        print(f'T{bank} {side}: E={es:.6g} R={ss["R_mix"]:.6g} C={c} g={g:.6g} sign={ss["growth_sign_match"]}',flush=True)
    return rows,side_summaries,states


def bank_summaries(side_rows,banks):
    out=[]
    for b in banks:
        rr=[r for r in side_rows if int(r['bank'])==int(b)]; gate(len(rr)==2,'SIDE_COUNT_FAIL',f'T{b}:{len(rr)}')
        out.append(dict(bank=int(b),n_sides=2,E_source_median=float(np.median([r['E_source'] for r in rr])),E_diag_median=float(np.median([r['E_diag'] for r in rr])),E_signflip_median=float(np.median([r['E_signflip'] for r in rr])),R_mix_median=float(np.median([r['R_mix'] for r in rr])),C_source_median=float(np.median([r['C_source'] for r in rr])),E_growth_median=float(np.median([r['E_growth'] for r in rr])),source_pair_capture_fraction_median=float(np.median([r['source_pair_capture_fraction'] for r in rr])),max_sign_pair_antisymmetry=float(max(r['sign_pair_antisymmetry'] for r in rr)),growth_sign_match_both=bool(all(r['growth_sign_match'] for r in rr))))
    return out


def bootstrap_primary(bank_rows,out):
    keys=['E_source_median','C_source_median','R_mix_median','E_growth_median','source_pair_capture_fraction_median']; n=len(bank_rows); gate(n==6,'PRIMARY_BANK_COUNT_FAIL',str(n))
    rng=np.random.default_rng(int(P['primary_estimands']['bootstrap_seed'])); B=int(P['primary_estimands']['bootstrap_resamples']); draws=rng.integers(0,n,size=(B,n)); samples={}; summary={}
    for k in keys:
        x=np.asarray([r[k] for r in bank_rows],dtype=np.float64); s=np.median(x[draws],axis=1); samples[k]=s; summary[k]=dict(point=float(np.median(x)),lower95=float(np.percentile(s,2.5)),upper95=float(np.percentile(s,97.5)),bank_values=x.tolist())
    np.savez_compressed(out/'primary_bootstrap_resamples.npz',bank_draws=draws,**samples); jwrite(out/'primary_bootstrap_summary.json',dict(seed=P['primary_estimands']['bootstrap_seed'],resamples=B,unit='whole target bank',statistics=summary))
    return summary


def primary_decision(summary,bank_rows,side_rows):
    th=P['primary_decision']['criteria']; nbetter=sum(r['R_mix_median']<1 for r in bank_rows); allsign=all(r['growth_sign_match'] for r in side_rows)
    comp=dict(E_source_upper95_le_0p30=summary['E_source_median']['upper95']<=th['E_source_upper95_le_0p30'],C_source_lower95_ge_0p85=summary['C_source_median']['lower95']>=th['C_source_lower95_ge_0p85'],R_mix_upper95_le_0p75=summary['R_mix_median']['upper95']<=th['R_mix_upper95_le_0p75'],banks_with_R_mix_lt_1_at_least_5=nbetter>=th['banks_with_R_mix_lt_1_at_least'],growth_sign_match_all_primary_bank_sides=allsign)
    supported=all(comp.values())
    if supported: label=P['primary_decision']['supported_label']
    elif summary['R_mix_median']['point']<1 and nbetter>=4 and allsign: label=P['primary_decision']['partial_label']
    else: label=P['primary_decision']['not_supported_label']
    return dict(status='SEALED',label=label,supported=supported,components=comp,statistics=summary,banks_with_R_mix_lt_1=nbetter,growth_sign_matches=sum(r['growth_sign_match'] for r in side_rows),growth_sign_total=len(side_rows),target_operator_metrics_used=False,replication_metrics_used=False)


def write_primary_seal(out,decision):
    gate(TARGET_MODEL_EVALS['6']==0 and TARGET_MODEL_EVALS['7']==0,'REPLICATION_MODEL_BLINDNESS_FAIL',str(TARGET_MODEL_EVALS)); gate(sum(TARGET_OPERATOR_CAPTURES.values())==0,'TARGET_OPERATOR_PREPRIMARY_FAIL',str(TARGET_OPERATOR_CAPTURES))
    files=['primary_one_step_raw.csv','primary_side_summary.csv','primary_bank_summary.csv','primary_bootstrap_resamples.npz','primary_bootstrap_summary.json','primary_decision.json']
    seal=dict(status='PRIMARY_SEALED_BEFORE_BLIND_REPLICATION_AND_ANY_TARGET_OPERATOR',decision_label=decision['label'],files={n:sha256_file(out/n) for n in files},target_model_evals_at_seal=TARGET_MODEL_EVALS.copy(),target_operator_captures_at_seal=TARGET_OPERATOR_CAPTURES.copy(),nonlinear_gradient_evaluations_at_seal=NONLINEAR_GRADIENT_EVALS)
    jwrite(out/'PRIMARY_SEAL.json',seal); h=sha256_file(out/'PRIMARY_SEAL.json'); (out/'PRIMARY_SEAL.sha256').write_text(h+'  PRIMARY_SEAL.json\n'); return h


def write_replication_seal(out):
    gate(sum(TARGET_OPERATOR_CAPTURES.values())==0,'TARGET_OPERATOR_PREREPLICATION_FAIL',str(TARGET_OPERATOR_CAPTURES)); gate(NONLINEAR_GRADIENT_EVALS==int(P['phases']['total_nonlinear_bank_gradient_evaluations']),'GRADIENT_COUNT_BEFORE_REPLICATION_SEAL_FAIL',str(NONLINEAR_GRADIENT_EVALS))
    files=['replication_one_step_raw.csv','replication_side_summary.csv','replication_bank_summary.csv','replication_summary.json']
    seal=dict(status='REPLICATION_SEALED_BEFORE_ANY_TARGET_OPERATOR',files={n:sha256_file(out/n) for n in files},target_model_evals=TARGET_MODEL_EVALS.copy(),target_operator_captures=TARGET_OPERATOR_CAPTURES.copy(),nonlinear_gradient_evaluations=NONLINEAR_GRADIENT_EVALS)
    jwrite(out/'REPLICATION_SEAL.json',seal); h=sha256_file(out/'REPLICATION_SEAL.json'); (out/'REPLICATION_SEAL.sha256').write_text(h+'  REPLICATION_SEAL.json\n'); return h


def mixed_action(state,op): return ETA_X*op.ct(state[1]), ETA_U*op.c(state[0])


def action_metrics(source,target):
    ns=norm_raw(*source); nt=norm_raw(*target); return dict(source_norm=ns,target_norm=nt,norm_ratio_source_over_target=ns/(nt+DELTA),relative_error=norm_raw(source[0]-target[0],source[1]-target[1])/(nt+DELTA),cosine=cosine_pair(source,target))


def target_oracle_rows(bank,opT,states,source_op,modes,v1,u1):
    rows=[]
    for mode in modes:
        side=mode['side']; st=states[side]; z0=st['z0']; obs=st['obs_odd']; source=st['source']; diag=st['diag']; target=linear_step(z0,opT,mode['lambda_'])
        dO=displacement(obs,z0); dS=displacement(source,z0); dT=displacement(target,z0); dD=displacement(diag,z0); nO=central_norm(*dO)
        es=central_norm(dO[0]-dS[0],dO[1]-dS[1])/(nO+DELTA); et=central_norm(dO[0]-dT[0],dO[1]-dT[1])/(nO+DELTA)
        shift=(dT[0]-dS[0],dT[1]-dS[1]); rs=(dO[0]-dS[0],dO[1]-dS[1]); rt=(dO[0]-dT[0],dO[1]-dT[1])
        maS=mixed_action(z0,source_op); maT=mixed_action(z0,opT); am=action_metrics(maS,maT)
        rows.append(dict(bank=bank,side=side,E_source=es,E_target_oracle=et,E_diag=central_norm(dO[0]-dD[0],dO[1]-dD[1])/(nO+DELTA),squared_source_residual_removed=1-(central_norm(*rt)**2)/(central_norm(*rs)**2+DELTA**2),residual_shift_cosine=cosine_pair(rs,shift),aligned_mixed_action_relative_error=am['relative_error'],aligned_mixed_action_cosine=am['cosine'],aligned_mixed_action_norm_ratio_source_over_target=am['norm_ratio_source_over_target']))
    return rows


def operator_diagnostics(bank,opT,source_op,u1,v1,generic_dirs,rho):
    cv=opT.c(v1); ctu=opT.ct(u1); rho=float(rho)
    bil=float((u1.double()*cv.double()).sum())
    rec=dict(bank=bank,top1_bilinear_ratio=bil/rho,Cv1_norm_ratio=norm_t(cv)/rho,CTu1_norm_ratio=norm_t(ctu)/rho,Cv1_cosine_to_u1=float((cv.double()*u1.double()).sum())/(norm_t(cv)+DELTA),CTu1_cosine_to_v1=float((ctu.double()*v1.double()).sum())/(norm_t(ctu)+DELTA))
    grows=[]
    for mode in [source_mode('source_stable',rho),source_mode('source_unstable',rho)]:
        z=initial_state(mode,1,v1,u1); grows.append(action_metrics(mixed_action(z,source_op),mixed_action(z,opT)))
    rec.update(aligned_action_cosine_median=float(np.median([x['cosine'] for x in grows])),aligned_action_relative_error_median=float(np.median([x['relative_error'] for x in grows])),aligned_action_norm_ratio_median=float(np.median([x['norm_ratio_source_over_target'] for x in grows])))
    genrows=[]
    for i,z in enumerate(generic_dirs,1):
        a=action_metrics(mixed_action(z,source_op),mixed_action(z,opT)); genrows.append(dict(bank=bank,direction=i,seed=P['dynamics']['generic_diagnostic_seeds'][i-1],generic_mixed_action_cosine=a['cosine'],generic_mixed_action_relative_error=a['relative_error'],generic_mixed_action_norm_ratio_source_over_target=a['norm_ratio_source_over_target']))
    rec.update(generic_action_cosine_median=float(np.median([r['generic_mixed_action_cosine'] for r in genrows])),generic_action_relative_error_median=float(np.median([r['generic_mixed_action_relative_error'] for r in genrows])),generic_action_norm_ratio_median=float(np.median([r['generic_mixed_action_norm_ratio_source_over_target'] for r in genrows])))
    rec['aligned_minus_generic_cosine']=rec['aligned_action_cosine_median']-rec['generic_action_cosine_median']
    return rec,genrows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default=str(ROOT/'outputs/E6B_ALIGNED_SECTOR_TRANSFER')); args=ap.parse_args(); out=Path(args.output).resolve(); out.mkdir(parents=True,exist_ok=True); work=out/'work'; work.mkdir(exist_ok=True)
    logf=(out/'RUN_LOG.txt').open('a',buffering=1)
    class Tee:
        def __init__(self,*files): self.files=files
        def write(self,data):
            for f in self.files: f.write(data)
        def flush(self):
            for f in self.files: f.flush()
    sys.stdout=Tee(sys.__stdout__,logf); sys.stderr=Tee(sys.__stderr__,logf); t0=time.monotonic()
    try:
        torch.set_num_threads(int(P['runtime']['threads'])); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(0)
        versions=dict(python_major_minor='.'.join(platform.python_version().split('.')[:2]),python_version=sys.version,numpy=np.__version__,torch=torch.__version__,transformers=__import__('transformers').__version__,pyarrow=__import__('pyarrow').__version__,pandas=pd.__version__,platform=platform.platform(),backend='CPU',threads=torch.get_num_threads(),deterministic=True)
        problems=[f'{k}: got {versions[k]} expected {P["runtime"][k]}' for k in ['python_major_minor','numpy','torch','transformers','pyarrow','pandas'] if str(versions[k])!=str(P['runtime'][k])]
        jwrite(out/'environment_record.json',dict(status='PASS' if not problems else 'FAIL',versions=versions,problems=problems)); gate(not problems,'ENVIRONMENT_MISMATCH','; '.join(problems)); event(out,'ENVIRONMENT_VERIFIED')
        model_dir=discover_model(); dataset_dir=discover_dataset(); jwrite(out/'asset_audit.json',dict(status='FOUND_EXACT_PINNED_LOCAL_ASSETS',model_dir=str(model_dir),dataset_dir=str(dataset_dir),model_revision=P['model_revision'],dataset_revision=P['dataset_revision'],network_access_during_science=False)); event(out,'EXACT_ASSETS_DISCOVERED')
        F0,targets,bankseal=build_banks(model_dir,dataset_dir,work); jwrite(out/'target_bank_seal.json',bankseal); hb=sha256_file(out/'target_bank_seal.json'); (out/'target_bank_seal.sha256').write_text(hb+'  target_bank_seal.json\n'); event(out,'FRESH_CONTINUATION_TARGET_BANKS_SEALED',sha256=hb)
        model=AutoModelForCausalLM.from_pretrained(str(model_dir),dtype=torch.float32,local_files_only=True,attn_implementation='eager').eval(); model.requires_grad_(False)
        exp=P['expected_architecture']; arch=(model.config.hidden_size,model.config.intermediate_size,model.config.num_hidden_layers); gate(arch==(exp['hidden_size'],exp['intermediate_size'],exp['num_hidden_layers']),'MODEL_ARCHITECTURE_MISMATCH',str(arch)); dense=model.model.layers[LAYER].mlp
        h0,p0,g0=capture_operator(model,dense,F0,progress='F0 source'); source_op=FrozenCOperator(h0,p0,g0); rho,u1,v1,spec=top1_singular_pair(source_op); modes=[source_mode('source_stable',rho),source_mode('source_unstable',rho)]
        for m in modes:
            ex=P['dynamics']['source_mode_expected'][m['side']]
            gate(abs(m['lambda_']-float(ex['lambda_']))<=5e-6,'SOURCE_MODE_LAMBDA_FAIL',str(m))
            gate(abs(m['sigma_plus']-float(ex['sigma_plus']))<=5e-6,'SOURCE_MODE_SIGMA_FAIL',str(m))
            gate(abs(m['e_M']-float(ex['e_M']))<=5e-5 and abs(m['e_U']-float(ex['e_U']))<=5e-5,'SOURCE_MODE_VECTOR_FAIL',str(m))
        mode_seal=[]
        for m in modes:
            zp=initial_state(m,1,v1,u1); zm=initial_state(m,-1,v1,u1); gate(abs(norm_raw(*zp)-A_RAW)<=1e-7,'INITIAL_RAW_AMPLITUDE_FAIL'); gate(abs(central_norm(*zp)-A_CENTRAL)<=1e-8,'INITIAL_CENTRAL_AMPLITUDE_FAIL')
            mode_seal.append({**m,'plus_X_sha256':tensor_sha(zp[0]),'plus_U_sha256':tensor_sha(zp[1]),'minus_X_sha256':tensor_sha(zm[0]),'minus_U_sha256':tensor_sha(zm[1]),'raw_norm':norm_raw(*zp),'central_norm':central_norm(*zp)})
        source_seal=dict(status='SOURCE_TOP1_FROZEN_BEFORE_TARGET_OUTCOMES',F0_array_sha256=tensor_sha(F0),h_sha256=tensor_sha(h0),phi_sha256=tensor_sha(p0),g_sha256=tensor_sha(g0),spectrum=spec,modes=mode_seal,target_model_evals=TARGET_MODEL_EVALS.copy())
        jwrite(out/'source_operator_seal.json',source_seal); hs=sha256_file(out/'source_operator_seal.json'); (out/'source_operator_seal.sha256').write_text(hs+'  source_operator_seal.json\n'); event(out,'SOURCE_TOP1_AND_MODES_SEALED',rho1=rho,sha256=hs)
        moe=PrivateMoE(dense); model.model.layers[LAYER].mlp=moe; gate([n for n,p in model.named_parameters() if p.requires_grad]==[f'model.layers.{LAYER}.mlp.M',f'model.layers.{LAYER}.mlp.U'],'TRAINABLE_PARAMETER_MISMATCH')
        primary_raw=[]; primary_side=[]; states={}
        for b in P['phases']['primary_banks']:
            rr,ss,st=evaluate_bank(model,moe,targets[int(b)],int(b),source_op,modes,v1,u1); primary_raw+=rr; primary_side+=ss; states[int(b)]=st; event(out,'PRIMARY_BANK_COMPLETE',bank=int(b))
        gate(len(primary_raw)==24 and len(primary_side)==12,'PRIMARY_ROW_COUNT_FAIL',f'{len(primary_raw)},{len(primary_side)}'); csvwrite(out/'primary_one_step_raw.csv',primary_raw); csvwrite(out/'primary_side_summary.csv',primary_side); pb=bank_summaries(primary_side,P['phases']['primary_banks']); csvwrite(out/'primary_bank_summary.csv',pb); summ=bootstrap_primary(pb,out); dec=primary_decision(summ,pb,primary_side); jwrite(out/'primary_decision.json',dec); hp=write_primary_seal(out,dec); event(out,'PRIMARY_DECISION_SEALED',label=dec['label'],sha256=hp)
        expected=(out/'PRIMARY_SEAL.sha256').read_text().split()[0]; gate(sha256_file(out/'PRIMARY_SEAL.json')==expected,'PRIMARY_SEAL_HASH_FAIL')
        rep_raw=[]; rep_side=[]
        for b in P['phases']['replication_banks']:
            rr,ss,st=evaluate_bank(model,moe,targets[int(b)],int(b),source_op,modes,v1,u1); rep_raw+=rr; rep_side+=ss; states[int(b)]=st; event(out,'BLIND_REPLICATION_BANK_COMPLETE',bank=int(b))
        gate(len(rep_raw)==8 and len(rep_side)==4,'REPLICATION_ROW_COUNT_FAIL'); csvwrite(out/'replication_one_step_raw.csv',rep_raw); csvwrite(out/'replication_side_summary.csv',rep_side); rb=bank_summaries(rep_side,P['phases']['replication_banks']); csvwrite(out/'replication_bank_summary.csv',rb); rep_summary=dict(status='BLIND_REPLICATION_COMPLETE',primary_label_unchanged=dec['label'],bank_summaries=rb,growth_sign_match_all=all(r['growth_sign_match'] for r in rep_side),both_banks_R_mix_lt_1=all(r['R_mix_median']<1 for r in rb)); jwrite(out/'replication_summary.json',rep_summary); hr=write_replication_seal(out); event(out,'BLIND_REPLICATION_SEALED_BEFORE_TARGET_OPERATORS',sha256=hr)
        gate(NONLINEAR_GRADIENT_EVALS==int(P['phases']['total_nonlinear_bank_gradient_evaluations']),'FINAL_GRADIENT_COUNT_FAIL',str(NONLINEAR_GRADIENT_EVALS))
        model.model.layers[LAYER].mlp=dense; oracle=[]; opdiag=[]; generics=[]; captures=[]; generic_dirs=[make_generic_direction(int(s)) for s in P['dynamics']['generic_diagnostic_seeds']]
        for b in range(8):
            h,p,g=capture_operator(model,dense,targets[b],progress=f'T{b} target operator'); TARGET_OPERATOR_CAPTURES[str(b)]+=1; opT=FrozenCOperator(h,p,g); captures.append(dict(bank=b,h_sha256=tensor_sha(h),phi_sha256=tensor_sha(p),g_sha256=tensor_sha(g),h_shape=list(h.shape),phi_shape=list(p.shape),g_shape=list(g.shape)))
            oracle += target_oracle_rows(b,opT,states[b],source_op,modes,v1,u1); od,gr=operator_diagnostics(b,opT,source_op,u1,v1,generic_dirs,rho); opdiag.append(od); generics+=gr; event(out,'POST_REPLICATION_TARGET_OPERATOR_COMPLETE',bank=b)
        csvwrite(out/'target_oracle_one_step.csv',oracle); csvwrite(out/'operator_coherence_bank_summary.csv',opdiag); csvwrite(out/'same_bank_generic_operator_control.csv',generics); jwrite(out/'target_operator_capture_audit.json',dict(status='COMPLETE_AFTER_REPLICATION_SEAL',captures=captures,counters=TARGET_OPERATOR_CAPTURES))
        oracle_bank=[]
        for b in range(8):
            rr=[r for r in oracle if r['bank']==b]; oracle_bank.append(dict(bank=b,E_target_oracle_median=float(np.median([r['E_target_oracle'] for r in rr])),squared_source_residual_removed_median=float(np.median([r['squared_source_residual_removed'] for r in rr])),aligned_mixed_action_cosine_median=float(np.median([r['aligned_mixed_action_cosine'] for r in rr])),aligned_mixed_action_relative_error_median=float(np.median([r['aligned_mixed_action_relative_error'] for r in rr]))))
        csvwrite(out/'target_oracle_bank_summary.csv',oracle_bank)
        primary_op=[r for r in opdiag if r['bank'] in P['phases']['primary_banks']]
        final=dict(status='COMPLETE',primary_label=dec['label'],primary_statistics=summ,primary_bank_summaries=pb,blind_replication=rep_summary,post_replication_primary_bank_medians=dict(E_target_oracle=float(np.median([r['E_target_oracle_median'] for r in oracle_bank[:6]])),squared_source_residual_removed=float(np.median([r['squared_source_residual_removed_median'] for r in oracle_bank[:6]])),top1_bilinear_ratio=float(np.median([r['top1_bilinear_ratio'] for r in primary_op])),aligned_action_cosine=float(np.median([r['aligned_action_cosine_median'] for r in primary_op])),aligned_action_relative_error=float(np.median([r['aligned_action_relative_error_median'] for r in primary_op])),generic_action_cosine=float(np.median([r['generic_action_cosine_median'] for r in primary_op])),generic_action_relative_error=float(np.median([r['generic_action_relative_error_median'] for r in primary_op])),aligned_minus_generic_cosine=float(np.median([r['aligned_minus_generic_cosine'] for r in primary_op]))),nonlinear_gradient_evaluations=NONLINEAR_GRADIENT_EVALS,target_operator_captures=TARGET_OPERATOR_CAPTURES,scientific_elapsed_seconds=time.monotonic()-t0,primary_label_frozen_before_replication=True,target_operators_measured_only_after_replication_seal=True)
        jwrite(out/'final_summary.json',final)
        jwrite(out/'execution_manifest.json',dict(status='COMPLETE',protocol_id=P['protocol_id'],protocol_sha256=sha256_file(ROOT/'protocol.json'),model_dir=str(model_dir),dataset_dir=str(dataset_dir),nonlinear_gradient_evaluations=NONLINEAR_GRADIENT_EVALS,target_model_evals=TARGET_MODEL_EVALS,target_operator_captures=TARGET_OPERATOR_CAPTURES,elapsed_seconds=time.monotonic()-t0))
        event(out,'E6B_SCIENCE_COMPLETE',label=dec['label'],gradients=NONLINEAR_GRADIENT_EVALS)
        print(json.dumps(final,indent=2),flush=True)
    except Exception as e:
        traceback.print_exc(); jwrite(out/'E6B_TECHNICAL_STOP.json',dict(status='TECHNICAL_STOP_NO_SCIENTIFIC_RELABEL',error_type=type(e).__name__,error=str(e),nonlinear_gradient_evaluations=NONLINEAR_GRADIENT_EVALS,target_model_evals=TARGET_MODEL_EVALS,target_operator_captures=TARGET_OPERATOR_CAPTURES,events=EVENTS)); raise

if __name__=='__main__': main()
