import numpy as np
from numpy.linalg import norm
def unit(x):
    return x/norm(x)
def solve(f,x,v,eps,trace,limit=60):
    hist=[]
    L,g=f(x)
    for n in range(limit+1):
        t=float(x@v)
        err=float(norm(g)/norm(x))
        trace(n,L,err,t,x)
        if err<2e-9:return x
        if n==limit:break
        q=g.copy()
        coeff=[]
        for s,y,r in reversed(hist):
            alpha=r*(s@q)
            q-=alpha*y
            coeff.append(alpha)
        z=q+(1/eps-1)*(v@q)*v
        for (s,y,r),alpha in zip(hist,reversed(coeff)):
            z+=s*(alpha-r*(y@z))
        slope=g@z
        assert slope>0
        for j in range(16):
            u=x-z*(.5**j)
            if u@v<.15*t:continue
            l,b=f(u)
            if l<=L-1e-4*(.5**j)*slope or (err<1e-5 and norm(b)<.95*norm(g)):break
        else:raise RuntimeError('line search')
        s,y=u-x,b-g
        if s@y>1e-12*norm(s)*norm(y):hist=(hist+[(s,y,1/(s@y))])[-12:]
        L,g,x=l,b,u
    raise RuntimeError('stationarity')
def blocks(F,H,G,X,u,mu,lam):
    t=H@u
    mix=.5*np.tanh(t/2)
    d=((F@X.T)*G).sum(1)
    Z=(G@G.T)*(F@F.T)
    for sign in (1,-1):
        p=.25+sign*.5*mix
        A=H*p[:,None]
        C=A.T@(Z@A)
        D=lam*np.eye(len(u))+H.T@((p*(sign*.5-mix)*d)[:,None]*H)
        yield sign,(C+C.T)/2,(D+D.T)/2,A
def reduce_block(C,D,mu):
    l,V=np.linalg.eigh(C)
    assert l.min()>-1e-10*max(mu**2,l.max())
    R=(V*np.sqrt(np.maximum(l,0)))@V.T
    return np.block([[mu*np.eye(len(D)),R],[R,D]])
def lanczos(op,v,tol=2e-7,limit=32):
    Q=[];Y=[];q=unit(v)
    for i in range(limit):
        y=op(q)
        Q.append(q);Y.append(y)
        B=np.array([[a@b for b in Y] for a in Q])
        assert np.max(abs(B-B.T))<1e-8
        l,V=np.linalg.eigh((B+B.T)*.5)
        w=sum(a*b for a,b in zip(Q,V[:,0]))
        r=sum(a*b for a,b in zip(Y,V[:,0]))-l[0]*w
        err=norm(r)
        yield dict(n=i+1,ritz=float(l[0]),residual=float(err),upper_ritz=float(l[-1]),overlap=float(abs(v@w)))
        if err<tol:return
        q=y.copy()
        for _ in range(2):
            for a in Q:q-=(a@q)*a
        if norm(q)<1e-12:return
        q=unit(q)
def selftest():
    g=np.random.default_rng(20261220)
    n,m,d,k=19,3,4,2
    F,H,G,X,u=[g.normal(size=s) for s in [(n,d),(n,k),(n,m),(m,d),k]]
    mu,lam=.4,.3
    c=np.array([.5,.5,-.5,-.5])
    for sign,C,D,A in blocks(F,H,G,X,u,mu,lam):
        b=np.einsum('ni,nj,nk->ijk',G,F,A).reshape(m*d,k)
        M=np.block([[mu*np.eye(m*d),b],[b.T,D]])
        ev=np.r_[np.linalg.eigvalsh(reduce_block(C,D,mu)),np.full(m*d-k,mu)]
        np.testing.assert_allclose(np.sort(ev),np.linalg.eigvalsh(M),atol=1e-11)
        v=unit(g.normal(size=m*d+k))
        a=np.array([1,-1,0,0])/np.sqrt(2)
        if sign<0:a=a[::-1]
        def value(s):
            p=np.exp(np.outer(H@u,c)+s*np.outer(H@v[-k:],a))
            p/=p.sum(1,keepdims=True)
            Y=(p@c)[:,None]*(F@X.T)+s*(p@a)[:,None]*(F@v[:-k].reshape(m,d).T)
            return (Y*G).sum()+.5*s*s*(mu*(v[:-k]@v[:-k])+lam*(v[-k:]@v[-k:]))
        h=3e-4
        np.testing.assert_allclose((value(h)+value(-h)-2*value(0))/h**2,v@M@v,rtol=1e-5,atol=1e-6)
    v=unit(g.normal(size=20))
    for e in (.02,.04,.08):
        def fun(x):
            y=x@v
            return .5*(x@x-(1+e)*y*y)+.25*y**4,x+v*(y**3-(1+e)*y)
        x=solve(fun,v*np.sqrt(e)*1.04+.001*g.normal(size=20),v,e,lambda *args:None)
        np.testing.assert_allclose(x,v*np.sqrt(e),atol=2e-8)
    print('PASS synthetic branch, independent four-copy curvatures and reduced spectra')
if __name__=='__main__':selftest()
