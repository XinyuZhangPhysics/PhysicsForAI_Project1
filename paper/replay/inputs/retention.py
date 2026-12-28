from pathlib import Path
import csv
import json
import hashlib
import numpy as np

root=Path(__file__).resolve().parent
for name,digest in [('path_lengths.csv','fe51bacf0b9465d0cb49ec53dc86df4ce9c73e47ee6bf8339305575a1cde3110'),
                    ('recomputed_states.json','165c2aaa0ea16d8dbb34ecf564fc3966b70706c64adc73aa83cfb2e74ea67404')]:
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
data=json.loads((root/'recomputed_states.json').read_text())
with (root/'path_lengths.csv').open() as f:
    archived=list(csv.DictReader(f))
H,g,z=map(lambda k:np.array(data[k]),('curvature','gradient','baseline'))
assert H.shape==(6,12,12) and g.shape==(6,12) and z.shape==(7,12) and len(data['arms'])==8
assert np.max(abs(H-H.transpose(0,2,1)))<1e-13 and not z[0].any()
edges=np.linalg.eigvalsh(H[0])
assert edges.min()>0
eta=min(.10/np.max(np.abs(edges)),.005/np.linalg.norm(g[0]))
np.testing.assert_allclose(z[1:],z[:-1]-eta*g,rtol=0,atol=2e-12)

def root_pair(A):
    e,V=np.linalg.eigh(A)
    assert min(e)>0
    return (V*e**.5)@V.T,(V*e**(-.5))@V.T

X,xi=root_pair(H[0,:6,:6])
U,ui=root_pair(H[0,6:,6:])
K=ui@H[0,6:,:6]@xi
left,s,right=np.linalg.svd(K,full_matrices=False)
alpha=np.trace(K)/6
pair=np.stack([np.r_[xi@right[0],j*ui@left[:,0]] for j in (-1,1)],axis=1)
pair/=np.linalg.norm(pair,axis=0)
scalar=H[0].copy()
scalar[6:,:6]=alpha*U@X
scalar[:6,6:]=scalar[6:,:6].T
diagonal=H[0].copy()
diagonal[:6,6:]=0
diagonal[6:,:6]=0
I=np.eye(12)
models={name:np.linalg.matrix_power(I-eta*matrix,6) for name,matrix in
        [('uncoupled',diagonal),('scalar',scalar),('full',H[0])]}
moving=I
for h in H:
    moving=(I-eta*h)@moving
models['along_path']=moving
print('eta, eta times gradient norm, kappa, alpha',eta,eta*np.linalg.norm(g[0]),s[0],alpha)
rows=[]
arms=[]
signs=set()
for a in (.0025,.005):
    observed=np.empty((2,2))
    for j,name in enumerate(('soft','hard')):
        paths=[]
        for k,sign in enumerate((-1,1)):
            arm,=[t for t in data['arms'] if (t['amplitude'],t['direction'],t['sign'])==(a,name,sign)]
            delta=(np.array(arm['states'])-z)/a
            orient=np.sign(sign*delta[0]@pair[:,j])
            signs.add(orient)
            np.testing.assert_allclose(delta[0],orient*sign*pair[:,j],atol=2e-12,rtol=0)
            distance=np.linalg.norm(delta,axis=1)
            paths.append(distance)
            observed[j,k]=distance[6]
            arms.append([a,name,sign,*distance])
        for n in range(1,7):
            old=sorted(float(t['delta_norm_to'])/a for t in archived if
                       (float(t['amplitude']),t['direction'],int(t['step_to']))==(a,'canonical_'+name,n))
            np.testing.assert_allclose(old,sorted(np.array(paths)[:,n]),rtol=0,atol=2e-6)
    soft,hard=np.sqrt(np.mean(observed**2,axis=1))
    bound=abs(soft-hard)/(soft+hard)
    rows.append([a,'observed',soft,hard,bound,''])
    for key,M in models.items():
        pred=np.linalg.norm(M@pair,axis=0)
        error=np.max(abs(pred[:,None]/observed-1))
        contrast=abs(pred[0]-pred[1])/sum(pred)
        rows.append([a,key,*pred,contrast,error])
        if key=='uncoupled':
            assert contrast<1e-12 and error>=bound
assert len(signs)==1
for name,head,values in [
    ('retention_arms','amplitude,direction,sign,step0,step1,step2,step3,step4,step5,step6',arms),
    ('retention_summary','amplitude,model,rms_soft,rms_hard,pair_contrast,max_relative_error',rows)]:
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(head.split(','))
        w.writerows(values)

with (root/'table_II.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['source','soft_percent','hard_percent','max_error_0.0025_percent','max_error_0.005_percent'])
    for key,label,refs in [
        ('observed','Measured',['94.59','67.11','','']),
        ('scalar','Scalar',['93.13','68.41','2.02','2.12']),
        ('full','Full',['94.57','67.44','0.58','0.67']),
        ('along_path','Along path',['94.59','67.11','0.094','0.19'])]:
        pair=sorted(row for row in rows if row[1]==key)
        assert [row[0] for row in pair]==[.0025,.005]
        for row in pair:
            assert [f'{100*x:.2f}' for x in row[2:4]]==refs[:2]
        values=[*pair[0][2:4],pair[0][-1],pair[1][-1]]
        cells=['' if x=='' else f'{100*x:.{len(t.partition(".")[2])}f}' for x,t in zip(values,refs)]
        assert cells==refs
        w.writerow([label,*cells])
