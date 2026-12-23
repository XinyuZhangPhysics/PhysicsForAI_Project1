from pathlib import Path
import os,sys,hashlib,json,subprocess,time
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def power(A,t):
    w,V=np.linalg.eigh(A)
    assert w.min()>0
    return (V*w**t)@V.T
H=np.loadtxt(root.parent/'common/reference_hessian.tsv')
X,U=H[:6,:6],H[6:,6:]
K=power(U,-.5)@H[6:,:6]@power(X,-.5)
B=np.trace(K)/6*power(U,.5)@power(X,.5)
S=np.block([[X,B.T],[B,U]])
def trial(rate,A):
    r=np.sqrt([2.5]*6+[rate]*6)
    return r[:,None]*A*r
q=np.linalg.eigh(trial(2.10,S))[1][:,-1]
q*=np.sign(q[np.argmax(abs(q))])
w=np.sqrt([2.5]*6+[2.10]*6)*q
w/=np.linalg.norm(w)
rates=[2.,2.10]
amps=[1e-4,5e-4,1e-3]
def controls(rate):
    D=np.array([2.5]*6+[rate]*6)
    L=np.linalg.eigvalsh(trial(rate,H))
    M=np.linalg.eigvalsh(trial(rate,S))
    J=np.eye(12)-D[:,None]*H
    proj=(w/D)/((w/D)@w)
    return dict(full=1-L[-1],scalar=1-M[-1],trial_quotient=float(proj@(D*(H@w))),min_stiffness=L[0],frozen=[float(proj@np.linalg.matrix_power(J,n)@w) for n in range(7)])
def acquire_trajectories(g,path):
    for rate in rates:
        D=np.array([2.5]*6+[rate]*6)
        proj=(w/D)/((w/D)@w)
        state={j:j*w for j in [0.]+[s*a for a in amps for s in [-1,1]]}
        results=[]
        for n in range(7):
            ref=state[0.]
            dump(path/f'state_{rate:.2f}_{n}.json',{str(a):z.tolist() for a,z in state.items()})
            for a in amps:
                v=(state[a]-state[-a])/(2*a)
                results.append(dict(step=n,amplitude=a,baseline_norm=float(np.linalg.norm(ref)),outside_old_reference_guard=bool(np.linalg.norm(ref)>.04),outside_old_separation_guard=bool(max(np.linalg.norm(state[a]-ref),np.linalg.norm(state[-a]-ref))>.02),signed=float(proj@v),norm=float(np.linalg.norm(v)),even=float(np.linalg.norm((state[a]+state[-a])/2-ref)/a),frozen=controls(rate)['frozen'][n]))
            assert all(np.isfinite(v).all() for v in state.values())
            dump(path/f'rate_{rate:.2f}.json',results)
            if n<6:state={k:v-D*g(v) for k,v in state.items()}
            print(rate,n,flush=True)
def execute(out):
    pf=json.loads((root/'reference.json').read_text())
    model=Path(os.environ['PROJECT1_OLMOE_MODEL'])
    bank=Path(os.environ['PROJECT1_NMIX_BANK_JSONL'])
    cache=Path(os.environ['PROJECT1_NMIX_CACHE_ROOT'])
    pin=json.loads((root/'input_checks.json').read_text())
    import torch,engine as e
    from deterministic_index import install
    import fixed_membership
    assert torch.backends.mps.is_available()
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    install(e)
    fixed_membership.install(e)
    e.CACHE_ROOT=cache
    e.M=model
    e.suffix=e.suffix_fixed_membership
    e.aux=e.aux_fixed_membership
    head,norm=e.load_suffix()
    chunks=e.load_chunks('A')
    assert sum(len(c['indices']) for c in chunks)==224
    def measure(z,h=False):return e.measure(chunks,z,head,norm,hessian=h)
    loss,g,H0,_=measure(np.zeros(12),True)
    raw=H0.copy()
    H0=(H0+H0.T)/2
    assert np.linalg.norm(H0-H)/np.linalg.norm(H)<1e-5
    np.testing.assert_allclose(np.linalg.norm(g),pin['g0_norm'],rtol=1e-4)
    from importlib.metadata import version
    assert Path(e.__file__).resolve()==root.parent/'engine.py'
    np.testing.assert_allclose(g,pf['gradient'],atol=1e-7,rtol=1e-5)
    dump(out/'origin.json',dict(manifest=sha(root.parent/'common/feature_cache.json'),bank=sha(bank),python=sys.version,versions={k:version(k) for k in ('torch','numpy','transformers','safetensors')},loss=float(loss),g=g.tolist(),raw=raw.tolist(),w=w.tolist(),documents=224))
    def product(z,v):
        total=np.zeros(12)
        d=torch.tensor(v,device=e.DEVICE,dtype=e.DTYPE)
        for c in chunks:
            ch=e.move(c)
            x=torch.tensor(z,device=e.DEVICE,dtype=e.DTYPE,requires_grad=True)
            l=e.suffix(x,ch,head,norm)[0]
            grad=torch.autograd.grad(l,x,create_graph=True)[0]
            hv=torch.autograd.grad(grad,x,grad_outputs=d)[0]
            total+=hv.detach().cpu().double().numpy()*(len(c['indices'])/224)
            del ch,x,l,grad,hv
        return total,e.aux(z,chunks,True)[2].T@v
    acquire_trajectories(lambda z:measure(z)[1],out)
    for r in rates:
        z=state(r,1,out)[0.]
        D=np.array([2.5]*6+[r]*6)
        v=w-D*(H@w)
        L,G,A,_=measure(z,True)
        ce,aux=product(z,v)
        dump(out/f'point_{r:.2f}.json',dict(z=z.tolist(),gradient=G.tolist(),loss=float(L),raw=A.tolist(),v=v.tolist(),ce_hvp=ce.tolist(),aux_hvp=aux.tolist(),hvp=(ce+aux).tolist()))
        print('measured',r,flush=True)

def state(r,n,path=root):
    return {float(k):np.array(v) for k,v in json.loads((path/f'state_{r:.2f}_{n}.json').read_text()).items()}

def compare(r,A,path=root):
    D=np.array([2.5]*6+[r]*6)
    m=w/D/(w@(w/D))
    J=np.eye(12)-D[:,None]*H
    v=J@w
    F=J@v
    P=v-D*(A@v)
    rev=J@(w-D*(A@w))
    shift=-w@((A-H)@v)/(w@(w/D))
    assert abs(m@(P-F)-shift)<1e-12
    detail=[]
    for n in (1,2):
        s=state(r,n,path)
        for a in amps:
            y=(s[a]-s[-a])/(2*a)
            t=v if n==1 else P
            f=v if n==1 else F
            detail.append(dict(step=n,amplitude=a,measured=float(m@y),vector=y.tolist(),signed_residual=float(m@(y-t)),relative_vector_error=float(np.linalg.norm(y-t)/np.linalg.norm(y)),frozen_relative_vector_error=float(np.linalg.norm(y-f)/np.linalg.norm(y))))
    q=np.array([x['measured'] for x in detail[3:]])
    return dict(eta_U=r,one=float(m@v),frozen=float(m@F),moving=float(m@P),reverse=float(m@rev),delta=float(shift),median=float(np.median(q)),span=float(np.ptp(q)),residual=float(np.median(q)-m@P),predicted_vector=P.tolist(),observations=detail)

if __name__=='__main__':
    assert __debug__
    start=time.monotonic()
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    if sys.argv[1]=='test':
        for r in rates:
            D=np.diag([2.5]*6+[r]*6)
            np.testing.assert_allclose(w,json.loads((root/'reference.json').read_text())['w'],atol=1e-11,rtol=0)
            c=compare(r,H)
            assert abs(c['delta'])<1e-13
            assert abs(c['frozen']-controls(r)['frozen'][2])<1e-12
            A=H+np.diag(np.linspace(-.04,.05,12))
            t=compare(r,A)
            f=lambda x:x-D@(H@x+np.arange(12)*.001)
            g=lambda x:x-D@(A@x+np.arange(12)*.002)
            np.testing.assert_allclose((g(f(w))-g(f(-w)))/2,t['predicted_vector'],atol=1e-13,rtol=0)
            assert np.linalg.norm(g(f(w))-g(f(-w))-f(g(w))+f(g(-w)))>1e-6
            assert abs(t['moving']-t['reverse'])<1e-12
            print('archive and synthetic tests',r,c['one'],c['frozen'],c['median'],c['span'])
        sys.exit()
    assert sys.argv[1]=='measure'
    execute(out)
    report=[]
    for r in rates:
        data=json.loads((out/f'point_{r:.2f}.json').read_text())
        A=np.array(data['raw'])
        report.append(compare(r,(A+A.T)/2,out))
    dump(out/'comparison.json',report)
    print('seconds',time.monotonic()-start)
