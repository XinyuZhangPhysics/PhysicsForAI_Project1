import json,sys,hashlib
from pathlib import Path
import numpy as np
from numpy.linalg import norm
assert __debug__
base=Path(__file__).resolve().parent
out=Path(sys.argv[1])
def load(path):
    return json.loads(path.read_text())
orig=load(out/'origin.json')
pf=load(base/'reference.json')
H=np.loadtxt(base.parent/'common/reference_hessian.tsv')
w=np.array(pf['w'])
close=lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-11)
close(w,orig['w'])
R=np.array(orig['raw'])
assert norm((R+R.T)/2-H)<1e-5*norm(H)
rows=load(out/'comparison.json')
assert len(rows)==2
result=[]
for r,row in zip((2.,2.1),rows):
    assert r==row['eta_U']
    p=load(out/f'point_{r:.2f}.json')
    A=np.array(p['raw'])
    assert A.shape==(12,12) and np.isfinite(A).all()
    T=(A+A.T)/2
    D=np.diag([2.5]*6+[r]*6)
    W=np.linalg.inv(D)
    def proj(x):return float(w@W@x/(w@W@w))
    def step(B,x):return x-D@B@x
    v=step(H,w)
    close(v,p['v'])
    f=step(H,v)
    y=step(T,v)
    rev=step(H,step(T,w))
    close(y,row['predicted_vector'])
    hv=np.array(p['hvp'])
    close(hv,np.add(p['ce_hvp'],p['aux_hvp']))
    for key,x in [('moving',y),('reverse',rev),('one',v),('frozen',f),('delta',y-f)]:close(proj(x),row[key])
    close(proj(y),proj(rev))
    dirs=[]
    states=[{float(k):np.array(x) for k,x in load(out/f'state_{r:.2f}_{n}.json').items()} for n in range(3)]
    close(states[1][0],p['z'])
    close(states[1][0],-D@orig['g'])
    tab=load(out/f'rate_{r:.2f}.json')
    archival=load(base/f'rate_{r:.2f}.json')
    signed_delta=[x['signed']-y['signed'] for x,y in zip(tab,archival,strict=True)]
    assert [(x['step'],x['amplitude']) for x in tab]==[(x['step'],x['amplitude']) for x in archival]
    for a in (1e-4,5e-4,1e-3):
        for n,s in enumerate(states):
            d=(s[a]-s[-a])/(2*a)
            if n==0:close(w,d)
            old=next(t for t in tab if t['amplitude']==a and t['step']==n)
            close(proj(d),old['signed'])
            close(norm(d),old['norm'])
            if n:
                item=next(t for t in row['observations'] if t['step']==n and t['amplitude']==a)
                close(item['vector'],d)
                close(item['measured'],proj(d))
        dirs.append(dict(amplitude=a,measured=proj(d),residual=proj(d-y),vector_rel={k:float(norm(d-x)/norm(d)) for k,x in [('moving',y),('reverse',rev),('frozen',f)]}))
    m=np.array([x['measured'] for x in dirs])
    close(np.median(m)-proj(y),row['residual'])
    close(np.ptp(m),row['span'])
    qa=dict(relative_skew=float(norm(A-A.T)/norm(A)),relative_hvp_error=float(norm(hv-A.T@v)/max(norm(hv),1e-15)),origin_replay=float(norm(states[1][0]+D@orig['g'])),step2_replay=float(norm(states[1][0]-D@p['gradient']-states[2][0])))
    assert all(np.isfinite(x) for x in qa.values())
    result.append(dict(eta_U=r,qa=qa,max_frozen_signed_delta=max(map(abs,signed_delta)),flag_for_review=any(x>1e-5 for x in qa.values()),frozen=proj(f),moving=proj(y),direct=proj(v-D@hv),observed=float(np.median(m)),residual=float(np.median(m)-proj(y)),span=float(np.ptp(m)),shift=proj(y-f),order_vector_gap=float(norm(y-rev)),details=dirs))
(out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(result,indent=2))
