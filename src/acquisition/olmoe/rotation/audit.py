from pathlib import Path
import json,sys
import numpy as np
from numpy.linalg import norm,solve
out=Path(sys.argv[1]) if len(sys.argv)>1 else None
def read(k):return json.loads((out/(k+'.json')).read_text())
def sv(X,M,U):
    for T in [X,U]:
        lam=np.linalg.eigvalsh(T)
        if lam.min()<=1e-10*max(abs(lam)):return None
    L,R=map(np.linalg.cholesky,[U,X])
    return np.linalg.svd(solve(R,solve(L,M).T),compute_uv=False).tolist()
def geo(G):return sv(G[:6,:6],G[6:,:6],G[6:,6:])
def check(a,b):
    if a is None or b is None:assert a is b
    else:np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def main():
    H=np.loadtxt(Path(__file__).resolve().parents[1]/'common/reference_hessian.tsv')
    I=read('ideal')
    g=np.array(I['gram'])
    n,k=I['counts']
    assert n>0 and 0<=k<=8*n
    res=dict(tokens=n,positive_selected_fraction=k/(8*n),orthonormal_output_surrogate=geo(g),charts=[])
    rotations=read('rotations')
    origin=read('origin')
    for seed in [0]+list(range(2026122001,2026122006)):
        rot=rotations[str(seed)]
        ix,s=map(np.array,[rot['ix'],rot['sign']])
        assert np.array_equal(ix[ix],np.arange(2048)) and np.all(abs(s)==1)
        if seed:assert np.all(s[ix]*s==-1)
        else:assert np.all(s==1) and np.array_equal(ix,np.arange(2048))
        d=read('chart_'+str(seed))
        G,T,B,N=map(lambda a:np.array(d[a]),['gram','full','rows','network'])
        assert all(np.isfinite(x).all() for x in (G,T,B,N))
        X,M,U=T[:6,:6],T[6:,:6],T[6:,6:]
        check(U,H[6:,6:]);check(X,(B[:,:6]+B[:,:6].T)/2);check(M,N+B[:,6:].T)
        check(T,T.T);check(G,G.T)
        if not seed:
            G0=G
            ce=d['loss_ce']
            grad=d['gradient_ce'][6:]
            res['radial_relative_error']=float(norm(H-T)/norm(H))
            assert res['radial_relative_error']<1e-4
            assert norm(np.array(d['gradient_ce'][:6])-origin['g'][:6])<1e-5
        check(d['loss_ce'],ce);check(grad,d['gradient_ce'][6:])
        check(G0[:6,:6],G[:6,:6]);check(G0[6:,6:],G[6:,6:])
        row=dict(seed=seed,output_cosines=geo(G),full=sv(X,M,U),pullback=sv(X,B[:,6:].T,U),network=sv(X,N,U),joint_min=float(np.linalg.eigvalsh(T)[0]),expert_min=float(np.linalg.eigvalsh(X)[0]),mixed_norm=float(norm(M)),pb_norm=float(norm(M-N)),net_norm=float(norm(N)),skew=float(norm(B[:,:6]-B[:,:6].T)/norm(X)))
        for key in ('output_cosines','full','pullback','network','joint_min'):check(row[key],d['summary'][key])
        if seed==0:
            res['radial_spectrum_review']=any(abs(row[q][0]-v)>0.001 for q,v in [('full',.759),('pullback',.808),('network',.0687)])
        res['charts'].append(row)
    text=json.dumps(res,indent=2,allow_nan=False)
    (out/'audit.json').write_text(text)
    print(text)
if __name__=='__main__':main()
