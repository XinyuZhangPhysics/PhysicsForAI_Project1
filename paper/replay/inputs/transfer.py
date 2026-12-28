from pathlib import Path
from itertools import combinations
import json
import numpy as np

root=Path(__file__).resolve().parent
def save(name,header,rows):
    np.savetxt(root/(name+'.csv'),rows,delimiter=',',fmt='%.16g',header=header,comments='')

with np.load(root/'transfer_grams.npz',allow_pickle=False) as z:
    G=np.zeros((9,576,576))
    i,j=np.tril_indices(576)
    G[:,i,j]=G[:,j,i]=z['lower']
    u,x,d=z['u'],z['x'],z['d']
    Y,U,V,r=z['Ygram'],z['U'],z['Vgram'],z['Vdot']
    dx=int(z['dx'])
    assert dx==576*1536 and max(z['err'])<1e-10 and np.max(z['checks'])<1e-10
    metadata=json.loads((root/'source_axis.json').read_text())
    assert float(z['rho'])==metadata['rho1']
assert abs(u@u-1)<1e-12
np.testing.assert_allclose(x@u,d,atol=1e-12,rtol=0)
np.testing.assert_allclose(np.diag(Y),np.einsum('i,nij,j->n',u,G,u),atol=1e-12,rtol=0)
assert min(np.linalg.eigvalsh(V-np.outer(r,r)))>-1e-10
assert min(np.linalg.eigvalsh(Y-np.outer(d,d)))>-1e-10
lam,W=np.linalg.eigh(G)
lam,W=lam[:,::-1],W[:,:,::-1]
assert np.min(lam)>-1e-10
for a in range(9):
    block=slice(4*a,4*a+4)
    np.testing.assert_allclose(G[a]@U[:,block],U[:,block]*lam[a,:4],atol=1e-11,rtol=0)
    np.testing.assert_allclose(V[block,block],np.eye(4),atol=1e-11,rtol=0)
    assert abs(W[a,:,0]@U[:,4*a])>1-1e-11
axis_gap=min(np.linalg.norm(W[0,:,0]-sign*u) for sign in (-1,1))
assert axis_gap<1e-6 and abs(r[0])>1-2e-12
print('F0 router distance, expert distance, relative spectral change',
      axis_gap,np.sqrt(1+V[0,0]-2*abs(r[0])),np.sqrt(lam[0,0])-1)

archive=json.loads((root/'transfer_inputs.json').read_text())
obs={(int(v['bank']),float(v['epsilon'])):v for v in archive['sides']}
def separation(bank,mode):
    row=obs[bank,mode['epsilon']]
    g=float(row['g_obs'])
    length=float(row['observed_displacement_central'])/mode['central_norm']
    return 100*np.sqrt(1+2*g+length**2)

modes=sorted(archive['modes'],key=lambda m:m['epsilon'])
assert [m['epsilon'] for m in modes]==[-.08,.08]
rows=[]
for k,ref in enumerate(archive['targets'],1):
    assert int(ref['bank'])==k-1
    a,b,c=d[k],np.sqrt(Y[k,k]),np.linalg.norm(x[k])
    np.testing.assert_allclose([a,b,c],[float(ref[key]) for key in
        ['top1_bilinear_ratio','CTu1_norm_ratio','Cv1_norm_ratio']],atol=1e-7,rtol=0)
    perpendicular=np.sqrt(b*b-a*a)
    trace=np.trace(G[k])
    assert abs(lam[k].sum()-trace)<1e-10
    rms_u,rms_x=np.sqrt(trace/576),np.sqrt(trace/dx)
    s,t=np.sqrt(lam[k,:2]/.92)
    assert s>1>t
    rows.append([k,*(separation(k-1,m) for m in modes),perpendicular/np.sqrt(1.08),perpendicular/np.sqrt(.92),
        b/rms_u,c/rms_x,rms_u,rms_x,perpendicular/np.sqrt((trace-c*c)/576),a,b,c,
        abs(W[k,:,0]@u),abs(r[4*k]),t/s,s,np.sqrt(lam[k,0]/1.08),(1-t*t)/(s*s-t*t)])
header='batch,separation_minus_pct,separation_plus_pct,restricted_minus,restricted_plus,gain_U,gain_X,rms_U,rms_X,gain_perp,d,router_kept,expert_kept,source_U_cos,source_X_cos,s2_s1,unrestricted_plus,unrestricted_minus,min_squared_overlap'
rows=np.array(rows)
save('transfer',header,rows)
for lab,v in zip(header.split(','),rows.T):
    print(lab,min(v),max(v))

tests=[]
for orth,gram in enumerate([Y,Y-np.outer(d,d)]):
    a,w=np.linalg.eigh(gram[1:,1:])
    assert min(a)>0
    points=w*np.sqrt(a)
    mean=points[:6].mean(axis=0)
    for j in [6,7]:
        score=points[j]@mean/np.linalg.norm(mean)
        optimum=np.linalg.norm(points[j])
        tests.append([j+1,orth,score,optimum,score/optimum,score/np.sqrt(.92)])
tests.sort()
save('fixed_pair','batch,orthogonal,score,optimum,fraction,normalized_plus',tests)
print('Fixed directions',tests)

pairs=[]
for i,j in combinations(range(1,9),2):
    dot=abs(V[4*i,4*j])/np.sqrt(V[4*i,4*i]*V[4*j,4*j])
    overlap_cap=np.linalg.eigvalsh([[1,dot],[dot,1]])[-1]
    required=rows[i-1,-1]+rows[j-1,-1]
    assert overlap_cap<required
    pairs.append([i,j,dot,overlap_cap,required,required-overlap_cap])
save('pair_exclusion','batch_1,batch_2,abs_cosine,sum_cap,sum_required,margin',pairs)
print('Maximum pairwise expert overlap, minimum margin',max(p[2] for p in pairs),min(p[-1] for p in pairs))

leading=V[4::4,4::4]
leading=leading/np.sqrt(np.outer(leading.diagonal(),leading.diagonal()))
hi,lo=lam[1:,:2].T/.92
assert max(hi)<1.18 and max(lo)<.33 and np.max(abs(leading-np.eye(8)))<.047
weights=np.sqrt(hi-lo)
weighted=leading*np.outer(weights,weights)
pools=[]
summary=[]
for m in range(1,9):
    bounds=[]
    for subset in combinations(range(8),m):
        ix=list(subset)
        cap=np.linalg.eigvalsh(weighted[np.ix_(ix,ix)])[-1]
        bound=np.sqrt((sum(lo[ix])+cap)/m)
        uniform=np.sqrt(.33+.85*(1+.047*(m-1))/m)
        fixed=np.sqrt(np.mean(Y[np.ix_(np.array(ix)+1,np.array(ix)+1)])/.92)
        assert fixed<=bound+1e-12 and bound<=uniform
        if m==1:
            assert abs(bound-rows[ix[0],16])<1e-12 and bound>1
        else:
            assert bound<1
        bounds.append(bound)
        pools.append([m,*[int(k in subset) for k in range(8)],fixed,bound,uniform])
    summary.append([m,len(bounds),min(bounds),max(bounds)])
assert len(pools)==255 and max(a[-2] for a in pools if a[0]>1)<.865 and pools[-1][-2]<.641
save('pool_subsets','m,'+','.join('batch_'+str(j) for j in range(1,9))+',fixed_router,upper_bound,uniform_bound',pools)
save('pool_summary','m,count,min_bound,max_bound',summary)
print('Single spectra and pooled bounds',summary)
