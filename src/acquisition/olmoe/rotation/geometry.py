import numpy as np
seeds=[2026122001+i for i in range(5)]
def rotations(d):
    assert d%2==0
    for seed in [0]+seeds:
        ix=np.arange(d)
        sign=np.ones(d)
        if seed:
            gen=np.random.Generator(np.random.PCG64(seed))
            a,b=gen.permutation(d).reshape(2,-1)
            ix[a]=b
            ix[b]=a
            sign[a]=gen.choice([-1.,1.],len(a))
            sign[b]=-sign[a]
            assert (ix[ix]==np.arange(d)).all() and (sign*sign[ix]==-1).all()
        yield seed,ix,sign

def terms(g,p,i,C):
    rows=np.arange(len(p))[:,None]
    cx=C[i]
    b=g[rows,i,None]*cx-((p*g)@C)[:,None,:]
    return cx,p[rows,i,None]*cx,p[rows,i,None]*b

def gram(x,u):
    t=np.concatenate([x,u],axis=-1).reshape(-1,12)
    return t.T@t

def inv(A):
    l,V=np.linalg.eigh(A)
    if l[0]<=1e-10*max(abs(l)):return None
    return (V/np.sqrt(l))@V.T

def vals(A,B,U):
    a,b=inv(A),inv(U)
    if a is None or b is None:return None
    return np.linalg.svd(b@B@a,compute_uv=False).tolist()

def evaluate(G,H,N):
    X,U=H[:6,:6],H[6:,6:]
    M=H[6:,:6]
    return dict(output_cosines=vals(G[:6,:6],G[6:,:6],G[6:,6:]),expert_eigs=np.linalg.eigvalsh(X).tolist(),router_eigs=np.linalg.eigvalsh(U).tolist(),joint_min=float(np.linalg.eigvalsh(H)[0]),full=vals(X,M,U),pullback=vals(X,M-N,U),network=vals(X,N,U))

def selftest():
    rng=np.random.default_rng(7)
    g=rng.normal(size=(41,16))
    p=np.exp(g);p/=p.sum(1,keepdims=True)
    i=g.argsort(1)[:,-8:]
    C=rng.normal(size=(16,6))
    C-=C.mean(0)
    f=rng.normal(size=(41,8,32))
    c,x,u=terms(g,p,i,C)
    X=f.transpose(0,2,1)@x
    U=f.transpose(0,2,1)@u
    a,b=rng.normal(size=(2,6))
    h=1e-4
    for seed,ix,s in rotations(32):
        q=f[:,:,ix]*s
        if seed:np.testing.assert_allclose((f*q).sum(2),0,atol=1e-12)
        Y=X[:,ix]*s[None,:,None]
        np.testing.assert_allclose(gram(X,U)[:6,:6],gram(Y,U)[:6,:6],atol=1e-11)
        def F(t,r):
            z=np.exp(g*(1+r*(C@b)))
            w=np.take_along_axis(z/z.sum(1,keepdims=True),i,axis=1)
            return (w[:,:,None]*(f+t*(c@a)[:,:,None]*q)).sum(1)
        dx=Y@a
        du=U@b
        xy=(q*((c@a)*(u@b))[:,:,None]).sum(1)
        np.testing.assert_allclose((F(h,0)-F(-h,0))/(2*h),dx,atol=1e-9)
        np.testing.assert_allclose((F(0,h)-F(0,-h))/(2*h),du,atol=2e-6,rtol=2e-6)
        L=lambda t,r:0.5*np.sum(F(t,r)**2)
        cross=(L(h,h)-L(-h,h)-L(h,-h)+L(-h,-h))/(4*h*h)
        np.testing.assert_allclose(cross,(dx*du+F(0,0)*xy).sum(),rtol=2e-5,atol=1e-5)
        gy=F(0,0)
        qdot=np.einsum('ti,tji->tj',(gy*s)[:,np.argsort(ix)],f)
        N=np.einsum('tju,tj,tjx->ux',u,qdot,c,optimize=True)
        np.testing.assert_allclose(b@N@a,(gy*xy).sum(),atol=1e-10)
    print('PASS synthetic fixed-support tangents, Gram invariance and mixed second derivatives')
