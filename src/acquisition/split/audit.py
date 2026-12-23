import numpy as np,json,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(f):return json.loads(f.read_text())
a=read(root/'origin.json')
h=a['h']
report=[]
for e in [2,4,8]:
 f=root/f'e{e:02d}'
 z=read(f/'result.json')
 with np.load(f/'balanced.npz') as w:
    x=np.r_[w['X'].ravel(),w['u']]
    assert len(x)==885312
    residual=float(np.linalg.norm(w['gradient_scaled'])/np.linalg.norm(x))
    assert residual<2e-9
 row=dict(epsilon=e/100,stationarity=residual,groups=[])
 for group in z['groups']:
    with np.load(f/('group'+str(group['group'])+'.npz')) as d:
        C,D,L=d['C'],d['D'],d['spectrum']
        E=D-C/h
        S=np.linalg.eigvalsh(E)
        n=int((S<0).sum())
        assert n==group['negative']==int((L<0).sum())
        T=D-10*h*np.eye(576)+C/(9*h)
        nflip=int((np.linalg.eigvalsh(T)>0).sum())
        assert nflip==group['above_two']
        check=np.linalg.eigvalsh(D-L[0]*np.eye(576)-C/(h-L[0]))[0]
        assert abs(check)/h<1e-7
        np.testing.assert_allclose(L.sum(),576*h+np.trace(D),rtol=1e-10)
        np.testing.assert_allclose(L@L,576*h*h+2*np.trace(C)+np.sum(D*D),rtol=1e-10)
        row['groups'].append(dict(sign=group['group'],negative=n,flip=nflip,nearest_zero=float(abs(L).min()/h),nearest_flip=float(abs(L/h-10).min()),rate=float(np.log(1-.2*L[0]/h))))
 row['count']=sum(k['negative']+k['flip'] for k in row['groups'])
 row['borderline']=any(min(k['nearest_zero'],k['nearest_flip'])<1e-6 for k in row['groups'])
 q=f/'longitudinal.json'
 if q.exists():
    b=read(q)[-1]
    row['ritz']=b
    if b['residual']<2e-7 and 0<b['ritz']<10:
        rate=float(np.log(abs(1-.2*b['ritz'])))
        row['longitudinal_rate_estimate']=rate
        row['ratio_estimate']=max(k['rate'] for k in row['groups'])/abs(rate)
 report.append(row)
text=json.dumps(report,indent=2,allow_nan=False)
(root/'audit.json').write_text(text)
print(text)
