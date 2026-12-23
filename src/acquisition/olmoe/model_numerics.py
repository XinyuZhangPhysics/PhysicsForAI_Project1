"""Validate independently calibrated model arithmetic for the frozen OLMoE backend."""
import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np


def norm(a, order=None):
    return float(np.linalg.norm(a,ord=order))


def modes(h):
    a,d=h[:6,:6],h[6:,6:]
    roots=[]
    eigenvalues=[]
    for m in (a,d):
        w,q=np.linalg.eigh(m)
        assert w.min()>0
        roots.append(((q*np.sqrt(w))@q.T,(q/np.sqrt(w))@q.T))
        eigenvalues.append(w)
    (x,xi),(u,ui)=roots
    c=h[6:,:6]
    k=ui@c@xi
    kappa=norm(k,2)
    alpha=float(np.trace(k)/6)
    b=alpha*u@x
    reduced=np.block([[a,b.T],[b,d]])
    return (a,d,c,x,xi,u,ui,eigenvalues,kappa,alpha,reduced)


def intervals(h,z,y,hraw_budget,response_budget):
    a,d,c,x,xi,u,ui,spectra,kappa,alpha,reduced=modes(h)
    eps=(hraw_budget+hraw_budget.T)/2
    ea=norm(eps[:6,:6],2)
    ed=norm(eps[6:,6:],2)
    ec=norm(eps[6:,:6],2)
    ax=float(spectra[0].min())-ea
    du=float(spectra[1].min())-ed
    assert ax>0 and du>0
    # Resolvent bound for the inverse square root and the Sylvester bound
    # for the square root, using a common lower spectral endpoint.
    exi, eui = ea/(2*ax**1.5), ed/(2*du**1.5)
    ex, eu = ea/(2*ax**.5), ed/(2*du**.5)
    # Three-term telescoping to bound U^-1/2 C X^-1/2.
    nx, nu, nc=norm(xi,2),norm(ui,2),norm(c,2)
    ek=(eui*nc*nx + (nu+eui)*ec*nx +
        (nu+eui)*(nc+ec)*exi)
    assert 0<kappa-ek<=kappa+ek<1

    def excess(k,a):
        return 100*(k-a)/(1-k)

    excess_bounds=[excess(kappa-ek,alpha+ek),excess(kappa+ek,alpha-ek)]
    # Both |trace(Delta K)|/6 and the spectral norm are bounded by ek.
    nx, nu=norm(x,2),norm(u,2)
    eb=(ek*nu*nx + (abs(alpha)+ek)*eu*nx +
        (abs(alpha)+ek)*(nu+eu)*ex)
    # Off-diagonal root factor has at most six singular values.
    reduced_h_eps=(norm(eps[:6,:6])**2+norm(eps[6:,6:])**2+12*eb*eb)**.5
    result=dict(coupling=dict(center=excess(kappa,alpha),interval=excess_bounds,
                               kappa=kappa,alpha=alpha,kappa_alpha_budget=ek),
                block_input_spectral_budgets=dict(expert=ea,router=ed,mixed=ec),
                hessian_norm_budget=norm(eps))
    if y is None:
        return result
    response_eps=norm(response_budget)
    denominator=norm(y)
    assert denominator>response_eps
    ratios={}
    for label,m,em in [('full',h,norm(eps)),('scalar',reduced,reduced_h_eps)]:
        numerator=norm(y-z@m.T)
        en=response_eps+norm(z,2)*em
        ratios[label]=dict(center=numerator/denominator,numerator=numerator,denominator=denominator,
             numerator_budget=en,denominator_budget=response_eps,
             interval=[max(0.,numerator-en)/(denominator+response_eps),
                       (numerator+en)/(denominator-response_eps)])
    return dict(result,prediction=ratios,response_norm_budget=response_eps)


def main(family, output):
    home=Path(__file__).resolve().parent
    budget_path=home/'common/model_roundoff_budget.npz'
    reference_h=home/'common/reference_hessian.tsv'
    data=home.parents[2]/'experiments/olmoe/prediction/data/states_responses.tsv'
    gate=json.loads((home/'common/model_gate.json').read_text())
    assert family in ('coupling','prediction')
    runtime=dict(macos=platform.mac_ver()[0],machine=platform.machine(),
                 **{k:version(k) for k in ('torch','transformers','numpy','safetensors')})
    assert runtime==gate['matched_runtime'],'This backend needs an independent roundoff calibration'
    for p,key in ((budget_path,'budget_sha256'),(reference_h,'archive_h_sha256'),(data,'archive_prediction_sha256')):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==gate[key],p.name
    h=np.loadtxt(output/'hessian.tsv')
    old=np.loadtxt(reference_h)
    assert h.shape==old.shape==(12,12)
    with np.load(budget_path,allow_pickle=False) as f:
        budget={k:f[k] for k in f.files}
    delta=(budget['Hraw']+budget['Hraw'].T)/2
    assert np.all(np.abs(h-old)<=delta)
    assert np.linalg.eigvalsh(h).min()>0
    passed={}
    if family=='coupling':
        measured=intervals(h,None,None,budget['Hraw'],None)['coupling']
        reference=intervals(old,None,None,np.zeros((12,12)),None)['coupling']['center']
        values={family:(measured,reference,gate['coupling_display'],1,'.1f')}
    else:
        archive,observations=[],[]
        with data.open(newline='') as file:
            for row in csv.DictReader(file,delimiter='\t'):
                archive.append([float(row[f'state_{i}']) for i in range(12)])
                observations.append([float(row[f'response_{i}']) for i in range(12)])
        zz,yy=np.asarray(archive),np.asarray(observations)
        mask=np.abs(np.linalg.norm(zz,axis=1)-.02)<1e-12
        zz,yy=zz[mask],yy[mask]
        with np.load(output/'responses.npz',allow_pickle=False) as f:
            z,y=f['states'],f['responses']
        assert np.array_equal(z,budget['z'])
        pairs=np.argmin(np.linalg.norm(z[:,None]-zz[None,:],axis=-1),axis=1)
        assert len(set(pairs))==len(z)==24
        assert np.array_equal(z,zz[pairs])
        yold=yy[pairs]
        assert np.all(np.abs(y-yold)<=budget['responses'])
        measured=intervals(h,z,y,budget['Hraw'],budget['responses'])['prediction']
        original=intervals(old,z,yold,np.zeros((12,12)),np.zeros((24,12)))['prediction']
        assert measured['full']['center']>measured['scalar']['center']
        assert measured['full']['interval'][0]>measured['scalar']['interval'][1]
        values={k:(m,original[k]['center'],gate[f'prediction_{k}_display'],100,'.2f')
                for k,m in measured.items()}
    for name,(item,reference,printed,scale,fmt) in values.items():
        lo,hi=item['interval']
        radius=max(item['center']-lo,hi-item['center'])
        passed[name]=dict(**item,reference=reference,validated_radius=radius,
                          precision_half_unit=gate['precision_half_units'][name],
                          pass_=bool(lo<=reference<=hi and radius<=gate['precision_half_units'][name]
                                     and format(item['center']*scale,fmt)==printed))
    result=dict(model_only_results=passed,budget=gate['budget_sha256'],runtime=runtime)
    (output/'model_arithmetic_gate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,allow_nan=False))
    assert all(x['pass_'] for x in passed.values())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('family',choices=('coupling','prediction'))
    p.add_argument('output',type=Path)
    a=p.parse_args()
    main(a.family,a.output)
