"""E56 bounded full-chart float32 updates and float64 factored readout."""
import argparse
import csv
import importlib.util
import json
import math
import resource
import signal
import sys
import time
from pathlib import Path

import numpy as np
import os
import dynamics as legacy
from support import budget, csv_write, load_model, setup, F, load_verified, sha, torch, write
from paths import prepare, input_binding

HERE = Path(__file__).resolve().parent
BINDING = HERE/'bindings.json'
ROOT = Path(os.environ['PAPER1_DOUBLING_OUTPUT'])

MU = .017010007119361258
ETA = 11.757784614467004
A0 = .017926377843768725
CELLS = ((4,-.08,32,.9921599360511488),(10,.08,28,1.0081599360511488))
MAX_UPDATES = 240


def load_operator(binding,ids,s,u,v):
    path=Path(os.environ['PAPER1_DOUBLING_OPERATOR'])
    expected='8d22f60ce15ab1b75fb86ef5678700ac4bec1a99797ec07578214a986b709b6d'
    assert sha(path)==expected
    with np.load(path,allow_pickle=False) as f:
        h,p,g=(torch.from_numpy(f[k].copy()) for k in ('h','phi','g'))
        assert h.shape==g.shape==(ids.numel(),576) and p.shape==(ids.numel(),1536)
        assert h.dtype==p.dtype==g.dtype==torch.float32
        assert torch.equal(u,torch.from_numpy(f['u'][:,0]))
        assert torch.equal(v,torch.from_numpy(f['v'][:,:,0]))
        assert s.item()==f['s'][0].item()
    op=legacy.FrozenCOperator(h,p,g)
    rv=(op.c(v)-s*u).double().norm().item()/s.item()
    ru=(op.ct(u)-s*v).double().norm().item()/s.item()
    assert max(rv,ru)<=5e-5
    return h.double(),p.double(),dict(sha256=expected,Cv_residual=rv,Ct_residual=ru,
        archive_labeled_alignment='historical F0 row-major ordering and post-attention normalized MLP input')


def prediction(s,u,v):
    with (HERE.parent/'rates/frozen_cells.csv').open() as f:
        archived={int(r['cell']):r for r in csv.DictReader(f)}
    arms=[]
    inits={}
    for cell,eps,n,rho in CELLS:
        lam=MU*(1-eps)
        matrix=np.array([[-ETA*MU,ETA*s],[ETA*s,-ETA*lam]])
        eigen,orient=np.linalg.eigh(matrix)
        e=orient[:,1].copy()
        if e[0]<0:
            e*=-1.
        got=1.+float(eigen[1])
        row=archived[cell]
        assert float(row['epsilon'])==eps and int(row['N_cell'])==n and float(row['r_eta'])==1.
        assert abs(got-rho)<=4*math.ulp(rho) and abs(got-float(row['rho_plus']))<=4*math.ulp(rho)
        for scale in (1.,.5):
            for sign in (-1,1):
                key=f'c{cell:02}_a{"1" if scale==1. else "half"}_s{sign:+d}'
                x=(sign*scale*A0*float(e[0])*v).float()
                q=(sign*scale*A0*float(e[1])*u).float()
                initsha=[legacy_tensor_digest(x),legacy_tensor_digest(q)]
                inits[key]=(x,q)
                arms.append(dict(key=key,cell=cell,epsilon=eps,r_eta=1.,N=n,scale=scale,sign=sign,
                    lambda_=lam,A0_raw=scale*A0, increment_matrix=matrix.tolist(),upper_eigenvector=e.tolist(),
                    rho=got,archived_rho=rho,parameter_rate=math.log(abs(got)),
                    functional_rate=2*math.log(abs(got)),init_sha256=initsha))
    assert len(arms)==8 and sum(r['N'] for r in arms)==MAX_UPDATES
    return arms,inits


def legacy_tensor_digest(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def readout(state,h,phi):
    x,u=(z.double() for z in state)
    t=h@u
    p=F.linear(phi,x)
    d=(.5*torch.tanh(t/2)).unsqueeze(-1)*p
    return d,t,p


def initial_precision(state,h,phi,base):
    d,b,p=readout(state,h,phi)
    c=d.new_tensor([.5,.5,-.5,-.5])
    explicit=((b[:,None]*c).softmax(dim=-1)*c).sum(dim=-1,keepdim=True)*p
    sub=(base+explicit)-base
    rms=lambda z: float(z.square().mean().sqrt())
    signal=rms(d)
    return dict(signal_RMS=signal,explicit_error_RMS=rms(d-explicit),
                explicit_error_max=(d-explicit).abs().max().item(),
                explicit_relative_RMS=rms(d-explicit)/signal,
                dense_subtraction_error_RMS=rms(d-sub),
                dense_subtraction_error_max=(d-sub).abs().max().item(),
                dense_subtraction_relative_RMS=rms(d-sub)/signal,
                baseline_RMS=rms(base),max_abs_b=b.abs().max().item())


def observe(arm,state,step,h,phi,v,u,initial):
    current_x,current_u=(x.double() for x in state)
    d,b,_=readout(state,h,phi)
    plane_x=float((current_x*v).sum())
    plane_u=float((current_u*u).sum())
    full=math.hypot(current_x.norm().item(),current_u.norm().item())
    a1=math.hypot(plane_x,plane_u)
    e=arm['upper_eigenvector']
    c=(e[0]*plane_x+e[1]*plane_u)**2/a1**2 if a1>0 else None
    af=d.square().mean().sqrt().item()
    if not all(math.isfinite(x) for x in (full,a1,af)):
        raise FloatingPointError('Nonfinite full state or readout')
    return dict(arm=arm['key'],cell=arm['cell'],epsilon=arm['epsilon'],r_eta=arm['r_eta'],
        sign=arm['sign'],scale=arm['scale'],N=arm['N'],n=step,A_f=af,A1=a1,A_full=full,
        F1=(a1/full)**2 if full>0 else None,C_plus=c,m1=plane_x,u1=plane_u,full_retention=full/initial,
        max_abs_router_field=b.abs().max().item(),status='OBSERVED',
        F0_loss_before_update=None,state_archive_sha256=None)


def ols(values):
    x=np.arange(len(values),dtype=np.float64)
    y=np.log(np.asarray(values,dtype=np.float64))
    design=np.stack([x,np.ones_like(x)],axis=1)
    slope,offset=np.linalg.lstsq(design,y,rcond=None)[0]
    resid=y-design@np.array([slope,offset])
    total=np.square(y-y.mean()).sum()
    return dict(slope=float(slope),intercept=float(offset),
        R2=float(1.-np.square(resid).sum()/total) if total>0. else None,
        log_RMSE=float(np.square(resid).mean()**.5))


def fits(rows,arms):
    records=[]
    for arm in arms:
        subset=[r for r in rows if r['arm']==arm['key']]
        if len(subset)!=arm['N']+1 or [r['n'] for r in subset]!=list(range(arm['N']+1)):
            records.append(dict(arm=arm['key'],status='INCOMPLETE',observed_rows=len(subset)))
            continue
        p=ols([r['A1'] for r in subset]) if all(r['A1']>0 for r in subset) else None
        f=ols([r['A_f'] for r in subset]) if all(r['A_f']>0 for r in subset) else None
        param=p['slope'] if p else None
        func=f['slope'] if f else None
        extrema=lambda key: min((r[key] for r in subset if r[key] is not None),default=None)
        records.append(dict(arm=arm['key'],cell=arm['cell'],epsilon=arm['epsilon'],
            sign=arm['sign'],scale=arm['scale'],status='COMPLETE',observed_rows=len(subset),
            fit_param=p,fit_func=f,expected_param=arm['parameter_rate'],expected_func=arm['functional_rate'],
            parameter_fit_status='MEASURED' if p else 'UNRESOLVED_NONPOSITIVE_NORM',
            function_fit_status='MEASURED' if f else 'UNRESOLVED_NONPOSITIVE_NORM',
            gamma_param_minus_expected=param-arm['parameter_rate'] if p else None,
            gamma_func_minus_expected=func-arm['functional_rate'] if f else None,
            gamma_func_minus_2gamma_param=func-2*param if p and f else None,
            gate_param_R2_pass=bool(p and p['R2'] is not None and p['R2']>=.995),
            all_state_gates_pass=all(not r['failed_state_gates'] for r in subset),
            min_F1=extrema('F1'), min_C_plus=extrema('C_plus'),
            min_retention=extrema('full_retention'),max_retention=max(r['full_retention'] for r in subset),
            max_E_pm=max((r['E_pm'] for r in subset if r['E_pm'] is not None),default=None),
            min_A_f=extrema('A_f'),max_A_f=max(r['A_f'] for r in subset),
            min_A_f_signal_to_empirical_floor=extrema('A_f_signal_to_empirical_floor')))
    paired=[]
    for a,b in zip(records[::2],records[1::2]):
        if not (a['status']==b['status']=='COMPLETE'):
            continue
        assert a['sign']==-1 and b['sign']==1 and a['scale']==b['scale']
        means={}
        for tag in ('param','func'):
            if not (a['fit_'+tag] and b['fit_'+tag]):
                means[tag+'_mean']=means[tag+'_sign_rate_asymmetry']=None
                continue
            n,p=(r['fit_'+tag]['slope'] for r in (a,b))
            avg=(n+p)/2
            means[tag+'_mean']=avg
            means[tag+'_sign_rate_asymmetry']=abs(n-p)/max(abs(avg),1e-8)
        delta=means['param_sign_rate_asymmetry']
        pair_pass=delta is not None and delta<=.10
        paired.append(dict(cell=a['cell'],epsilon=a['epsilon'],scale=a['scale'],**means,
             sign_rate_asymmetry_gate_pass=pair_pass,
             original_gates_pass=pair_pass and all(r['all_state_gates_pass'] and r['gate_param_R2_pass'] for r in (a,b))))
    return records,paired


def run(args):
    binding=input_binding()
    prepare(binding)
    scan=json.loads(Path(os.environ['PAPER1_DOUBLING_QA']).read_text())
    if scan['status']!='COMPLETE' or not scan['implementation_gate_pass']:
        write(ROOT/'RATE_QA.json',dict(status='RATE_NOT_RUN_STATIC_QA',updates=0))
        return
    setup()
    started=time.monotonic()
    data=dict(status='RATE_STOP',updates=0,gradient_attempts=0,arms=[],paired=[])
    rows=[]
    plans=[]
    gradient_times=[]
    private=args.private/'rate_states'
    mean_reference=2641.398308667005/912
    try:
        budget(args.deadline)
        data['historical_gradient_seconds_per_F0']=mean_reference
        if time.time()+2*MAX_UPDATES*mean_reference>=args.deadline:
            data['status']='RATE_NOT_RUN_RESOURCE_CAP'
            return
        ids,s,raw_u,raw_v=load_verified(binding)
        h,phi,op=load_operator(binding,ids,s,raw_u,raw_v)
        v=raw_v.double()/raw_v.double().norm()
        u=raw_u.double()/raw_u.double().norm()
        plans,states=prediction(s.item(),u,v)
        model=load_model(binding,torch.float32)
        dense=model.model.layers[20].mlp
        base=F.linear(phi,dense.down_proj.weight.double(),
                      None if dense.down_proj.bias is None else dense.down_proj.bias.double())
        before=time.monotonic()
        checks={p['key']:initial_precision(states[p['key']],h,phi,base) for p in plans}
        per_initial=(time.monotonic()-before)/len(plans)
        physical_floor=max(max(r['explicit_error_RMS'],r['dense_subtraction_error_RMS']) for r in checks.values())
        forecast=2*MAX_UPDATES*mean_reference+2*(MAX_UPDATES+8)*per_initial
        data.update(initial_cross_checks=checks,readout_RMS_empirical_floor=physical_floor,
            capacity_forecast_seconds=forecast,remaining_seconds_at_seal=args.deadline-time.time(),
            source_runner_sha256=sha(HERE/'dynamics.py'),operator=op)
        if time.time()+forecast>=args.deadline:
            data['status']='RATE_NOT_RUN_RESOURCE_CAP'
            return
        seal=dict(status='SEALED_BEFORE_FIRST_UPDATE',rate_script_sha256=sha(Path(__file__)),
            exact_runner_sha256=sha(HERE/'dynamics.py'), source_bindings_sha256=sha(BINDING),
            operator=op,arms=plans,maximum_gradient_updates=MAX_UPDATES,
            static_execution_seal_sha256=sha(Path(os.environ['PAPER1_DOUBLING_SEAL'])),
            initial_cross_checks=checks,initial_check_is_readout_only=True,
            gate_definitions=dict(F1_min=.95,C_plus_min=.95,E_pm_max=.05,
                retention_min=.7,retention_max=1.4,param_R2_min=.995,param_sign_asymmetry_max=.10),
            measured_before_first_update=True, sealed_unix_time=time.time())
        write(ROOT/'RATE_SEAL.json',seal)
        data['seal_sha256']=sha(ROOT/'RATE_SEAL.json')
        print('Rate seal frozen; forecast seconds',forecast,flush=True)
        moe=legacy.PrivateMoE(dense)
        model.model.layers[20].mlp=moe
        hidden=[legacy.prefix_one(model,row) for row in ids]
        del base
        private.mkdir(exist_ok=True,mode=0o700)
        for a,b in zip(plans[::2],plans[1::2]):
            pair=(a,b)
            current=[states[p['key']] for p in pair]
            initial=[math.hypot(*(z.double().norm().item() for z in st)) for st in current]
            assert a['N']==b['N'] and a['scale']==b['scale'] and a['cell']==b['cell']
            for n in range(a['N']+1):
                budget(args.deadline)
                if data['updates'] and time.time()+1.5*(MAX_UPDATES-data['updates'])*max(
                        sum(gradient_times)/len(gradient_times),mean_reference)>=args.deadline:
                    raise RuntimeError('RESOURCE_CAP_FORECAST')
                obs=[observe(p,st,n,h,phi,v,u,initial_i) for p,st,initial_i in zip(pair,current,initial)]
                plane_pair_norm=obs[0]['A1']+obs[1]['A1']
                full_pair_norm=obs[0]['A_full']+obs[1]['A_full']
                em=math.hypot(obs[0]['m1']+obs[1]['m1'],obs[0]['u1']+obs[1]['u1'])/plane_pair_norm if plane_pair_norm>0 else None
                full_em=math.hypot(*((l.double()+r.double()).norm().item() for l,r in zip(*current)))/full_pair_norm if full_pair_norm>0 else None
                for idx,(p,rec,state) in enumerate(zip(pair,obs,current)):
                    rec['E_pm']=em
                    rec['A_f_signal_to_empirical_floor']=rec['A_f']/physical_floor if physical_floor>0 else None
                    rec['full_state_antisymmetry']=full_em
                    f_signal=max(obs[0]['A_f'],obs[1]['A_f'])
                    rec['paired_A_f_relative_difference']=abs(obs[0]['A_f']-obs[1]['A_f'])/f_signal if f_signal>0 else None
                    rec['failed_state_gates']=';'.join(name for name,pas in (
                        ('F1',rec['F1'] is not None and rec['F1']>=.95),('C_plus',rec['C_plus'] is not None and rec['C_plus']>=.95),('E_pm',em is not None and em<=.05),
                        ('retention',.7<=rec['full_retention']<=1.4)) if not pas)
                    st=private/f"{p['key']}_{n:03}.npz"
                    np.savez(st,X=state[0].numpy(),U=state[1].numpy())
                    rec['state_archive_sha256']=sha(st)
                    rows.append(rec)
                    csv_write(ROOT/'RATE_TRAJECTORIES.csv',rows)
                    if n<a['N']:
                        elapsed=time.monotonic()
                        data['gradient_attempts']+=1
                        gm,gu,nll=legacy.bank_gradient(model,moe,ids,hidden,state,p['lambda_'])
                        assert torch.isfinite(gm).all() and torch.isfinite(gu).all() and math.isfinite(nll)
                        current[idx]=((state[0].double()-ETA*gm).float(),(state[1].double()-ETA*gu).float())
                        data['updates']+=1
                        gradient_times.append(time.monotonic()-elapsed)
                        rec.update(F0_loss_before_update=nll,gradient_seconds=gradient_times[-1],status='UPDATED')
                    if n==a['N']:
                        rec['status']='FINAL'
                    csv_write(ROOT/'RATE_TRAJECTORIES.csv',rows)
                if n%4==0 or n==a['N']:
                    print('RATE',a['cell'],a['scale'],f'{n}/{a["N"]}',
                          data['updates'],'/',MAX_UPDATES,flush=True)
        assert data['updates']==data['gradient_attempts']==MAX_UPDATES and len(rows)==248
        data['status']='COMPLETE'
    except BaseException as e:
        data['error']=f'{type(e).__name__}: {e}'
        if 'RESOURCE_CAP' in str(e):
            data['status']='RATE_PARTIAL_RESOURCE_CAP' if data['updates'] else 'RATE_NOT_RUN_RESOURCE_CAP'
        raise
    finally:
        records,paired=fits(rows,plans)
        data.update(arms=records,paired=paired,trajectory_rows=len(rows),elapsed_seconds=time.monotonic()-started,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mean_observed_F0_gradient_seconds=sum(gradient_times)/len(gradient_times) if gradient_times else None,
            state_locator='rate_states', adjudication='UNADJUDICATED')
        write(ROOT/'RATE_QA.json',data)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('private',type=Path)
    ap.add_argument('deadline',type=float)
    args=ap.parse_args()
    def alarm(*_):
        raise RuntimeError('RESOURCE_CAP_WALL_CLOCK')
    signal.signal(signal.SIGALRM,alarm)
    signal.alarm(max(1,int(args.deadline-time.time())))
    run(args)
    assert json.loads((ROOT/'RATE_QA.json').read_text())['status']=='COMPLETE'
