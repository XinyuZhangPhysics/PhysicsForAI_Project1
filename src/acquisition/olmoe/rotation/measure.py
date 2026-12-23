from pathlib import Path
import os,sys,hashlib,json,subprocess,time
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
H=np.loadtxt(root.parent/'common/reference_hessian.tsv')
from geometry import rotations,terms,evaluate,selftest
import shutil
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
    dump(out/'origin.json',dict(manifest=sha(root.parent/'common/feature_cache.json'),bank=sha(bank),python=sys.version,versions={k:version(k) for k in ('torch','numpy','transformers','safetensors')},loss=float(loss),g=g.tolist(),raw=raw.tolist(),documents=224))
    from geometry import gram
    C=e.C_np.astype(float)
    coords=list(rotations(2048))
    dump(out/'rotations.json',{str(k):dict(ix=ix.tolist(),sign=s.tolist()) for k,ix,s in coords})
    results={k:[np.zeros((12,12)),np.zeros((6,12)),np.zeros((6,6)),np.zeros(12),0.] for k,_,_ in coords}
    ideal=np.zeros((12,12))
    counts=[0,0]
    def calc(c):
        ch=e.move(c)
        with torch.no_grad():
            p=ch['base_logits'].softmax(-1)
            wt,ii=p.topk(8,dim=-1)
            captured=[]
            handle=norm.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
            try:
                e.suffix(torch.zeros(12,dtype=e.DTYPE,device=e.DEVICE),ch,head,norm)
            finally:
                handle.remove()
            idx=ii.cpu().long()
            slot=torch.searchsorted(c['union'].contiguous(),idx.contiguous())
            assert torch.equal(c['union'].gather(1,slot),idx)
            f=c['v'].gather(1,slot[:,:,None].expand(-1,-1,2048))
            y=(f.to(e.DEVICE)*wt[:,:,None]).sum(1).reshape(ch['residual'].shape)+ch['residual']
            assert len(captured)==1
            torch.testing.assert_close(y,captured[0].reshape_as(y),rtol=1e-5,atol=1e-6)
        g=c['base_logits'].double().numpy()
        prob=p.cpu().double().numpy()
        i=idx.numpy()
        cx,x,u=terms(g,prob,i,C)
        F=f.double().numpy()
        X=F.transpose(0,2,1)@x
        U=F.transpose(0,2,1)@u
        mask=np.ones(y.shape[:-1],bool)
        mask[:,-1]=False
        mask=mask.ravel()
        counts[0]+=int(mask.sum())
        counts[1]+=int((np.take_along_axis(g,i,1)[mask]>0).sum())
        weight=len(c['indices'])/224
        ideal[:]+=gram(x[mask],u[mask])
        for k,ix,s in coords:
            Y=X[:,ix,:]*s[None,:,None]
            acc=results[k]
            acc[0]+=gram(Y[mask],U[mask])
            D=np.concatenate((Y,U),axis=2)
            basis=torch.tensor(np.ascontiguousarray(D.reshape(-1,12)),dtype=e.DTYPE,device=e.DEVICE)
            z=torch.zeros(12,dtype=e.DTYPE,device=e.DEVICE,requires_grad=True)
            a=y+(basis@z).reshape(y.shape)
            scores=head(norm(a))
            loss=torch.nn.functional.cross_entropy(scores[:,:-1,:].reshape(-1,scores.shape[-1]),ch['ids'][:,1:].reshape(-1))
            gy=torch.autograd.grad(loss,a,retain_graph=True)[0].detach().cpu().double().numpy().reshape(-1,2048)
            qdot=np.einsum('ti,tji->tj',(gy*s)[:,np.argsort(ix)],F)
            acc[2]+=weight*np.einsum('tju,tj,tjx->ux',u,qdot,cx,optimize=True)
            grad=torch.autograd.grad(loss,z,create_graph=True)[0]
            pb=torch.stack([torch.autograd.grad(grad[j],z,retain_graph=j<5)[0] for j in range(6)])
            acc[1]+=weight*pb.detach().cpu().double().numpy()
            acc[3]+=weight*grad.detach().cpu().double().numpy()
            acc[4]+=weight*float(loss.detach())
            del grad,loss,scores,z,a,pb,basis
    for n,c in enumerate(chunks):
        calc(c)
        print('chunk',n+1,'/',len(chunks),flush=True)
    dump(out/'ideal.json',dict(gram=ideal.tolist(),counts=counts))
    for k,(G,L,N,gr,ce) in results.items():
        M=L[:,6:].T+N
        T=np.block([[(L[:,:6]+L[:,:6].T)/2,M.T],[M,H[6:,6:]]])
        dump(out/f'chart_{k}.json',dict(seed=k,gram=G.tolist(),rows=L.tolist(),network=N.tolist(),full=T.tolist(),gradient_ce=gr.tolist(),loss_ce=ce,summary=evaluate(G,T,N)))
if __name__=='__main__':
    assert __debug__
    start=time.monotonic()
    out=Path(sys.argv[2]);out.mkdir()
    if sys.argv[1]=='test':selftest()
    else:
        assert sys.argv[1]=='measure'
        execute(out)
    print('seconds',time.monotonic()-start)
