from pathlib import Path
import hashlib
import json
import csv
import numpy as np
from numpy.linalg import norm, eigvalsh

root = Path(__file__).resolve().parent
base = root
def read(name):
    return json.loads((base/name).read_text())
def matrix(name):
    return np.loadtxt(base/name, delimiter=',', skiprows=1)
def check(item, x, ref):
    actual = f"{float(x):.{len(ref.partition('.')[2])}f}"
    assert actual == ref, (item, x, ref)
    print(item, actual)
def gamma(e, r):
    J = np.array([[.8, .2], [.2*r, 1-.2*r*(1-e)]])
    return np.log(max(np.linalg.eigvals(J)))
def fit(t, y):
    assert np.array_equal(t,np.arange(len(t)))
    return np.linalg.lstsq(np.column_stack((np.ones(len(t)), t)), np.log(y), rcond=None)[0][1]

hs = np.array(read('recomputed_states.json')['curvature'])
assert hs.shape == (6,12,12)
check('VII.B maximum relative Hessian change (%)',100*max(norm(h-hs[0],2) for h in hs)/norm(hs[0],2),'3.34')
runs = matrix('projected.csv')
windows = []
for e in [-.24,-.08,.08,.24]:
    for r in [.25,1.,4.]:
        selected = runs[(runs[:,0]==e)&(runs[:,1]==r)]
        outside = selected[selected[:,5]>1.4,3]
        if len(outside):
            selected = selected[selected[:,3]<min(outside)]
        obs = np.mean([fit(*selected[selected[:,2]==k,3:5].T) for k in [-1,1]])
        g = gamma(e,r)
        windows.append((obs,g,e/(1-e)/(5+5/r),selected[:,3].max(),selected[:,5].max()))
fitted, exact, leading, n, peak = np.array(windows).T
assert (fitted<exact).all() and (fitted*exact>0).all()
assert (min(n),max(n)) == (7,72) and max(peak)<=1.4
check('G.1 minimum scaled time',min(n*abs(exact)),'0.23')
check('G.1 maximum scaled time',max(n*abs(exact)),'0.31')
check('V.C leading (%)',100*norm(fitted-leading)/norm(fitted),'15.6')
check('V.C discrete (%)',100*norm(fitted-exact)/norm(fitted),'0.205')
offsets=np.array([.08,.24])[:,None]
def secant(rates):
    m=rates.reshape(4,3)
    return (m[[2,3]]-m[[1,0]])*(1-offsets**2)/(2*offsets)
slope=secant(fitted)
loss=100*(1-slope*np.array([25,10,6.25]))
assert np.max(abs(slope-secant(exact))*[25,10,6.25])<.0014
check('V.C inner maximum deficit (%)',loss[0].max(),'0.75')
check('V.C outer minimum deficit (%)',loss[1].min(),'4.70')
check('V.C outer maximum deficit (%)',loss[1].max(),'5.92')
np.savetxt(base/'rates.csv',np.column_stack([np.repeat([-.24,-.08,.08,.24],3),np.tile([.25,1,4],4),n,peak,fitted,exact,leading]),delimiter=',',header='epsilon,r_eta,updates,peak,fit,discrete,leading',comments='')
with (base/'RATE_TRAJECTORIES.csv').open() as f:
    output = list(csv.DictReader(f))
for e, horizon, refs in [(-.08,32,['0.287','0.0717']),(.08,28,['0.490','0.123'])]:
    for scale,ref in zip([1,.5],refs):
        slopes = []
        for sign in [-1,1]:
            a = sorted((int(t['n']),float(t['A_f'])) for t in output if (float(t['epsilon']),float(t['scale']),int(t['sign']))==(e,scale,sign))
            assert len(a)==horizon+1
            slopes.append(fit(*np.array(a).T))
        check(f'VI.A eps={e} scale={scale} output rate error (%)',100*abs(np.mean(slopes)/(2*gamma(e,1))-1),ref)

h,c,q = matrix('contractions.csv').mean(0)[:3]
r3, br, beta = q/(8*h**1.5), -4*c/(3*h**2), matrix('frozen.csv')[0]
e, length, cos, ritz, residual = matrix('stationary.csv').T
A = np.sqrt(h/2)*length*cos
s = e/(1-e)
spec = matrix('spectra.csv')
np.testing.assert_allclose(spec[:,2], A)
xp,xm = spec[:,5:7].T
assert (xp>0).all() and (xm<0).all() and max(residual)<2e-7
perp = np.log1p(-xm)/(3*abs(r3)*np.sqrt(s/beta)/10)
longitudinal = -np.log1p(-.2*ritz)/(.2*s)
check('VI.E transverse excess (%)',100*(perp[-1]-1),'3.9')
check('VI.E longitudinal shortfall (%)',100*(1-longitudinal[-1]),'10.9')
check('VI.E ratio excess (%)',100*(perp[-1]/longitudinal[-1]-1),'16.6')
raw = matrix('angular_inputs.csv').reshape(3,32,2,5,9)
K = raw[...,4:6].sum(-1).mean(1)/raw[:,0,:,:,3]**2
plus,minus = ((4*K[:,:,2]-K[:,:,1])/3).T
assert (plus>0).all() and (minus<0).all()
cubic = 3*r3*A**3
check('G.4 positive pair shortfall (%)',100*(1-plus[-1]/cubic[-1]),'13.7')
check('G.4 negative pair excess (%)',100*(-minus[-1]/cubic[-1]-1),'8.0')
for obs,pred in [(plus,cubic-br*A**4),(minus,-cubic-br*A**4)]:
    assert abs(obs[-1]/pred[-1]-1)<.029
    print('G.4 quartic residual (%)',round(100*abs(obs[-1]/pred[-1]-1),3))
for estimate in [10*(xp-xm)/(6*A),(plus-minus)/(6*A**3)]:
    assert max(abs(estimate/r3-1))<.03
    print('VI.E maximum deviation (%)',round(100*max(abs(estimate/r3-1)),3))

H = np.loadtxt(base/'H.tsv')
N = np.array(read('point_2.00.json')['raw'])
D = np.diag(np.sqrt([2.5]*6+[2.]*6))
for i,(T,ref) in enumerate([(H,'1.966'),((N+N.T)/2,'2.224')]):
    check(f'VII.B largest kinetic stiffness at step {i}',eigvalsh(D@T@D)[-1],ref)
np.testing.assert_allclose(raw[...,3],np.broadcast_to([.04,.02,.01,.005,.001],raw[...,3].shape))
np.testing.assert_array_equal(raw[...,2],np.broadcast_to(np.array([1,-1])[None,None,:,None],raw[...,2].shape))
np.testing.assert_allclose(raw[...,0],np.broadcast_to(e[:,None,None,None],raw[...,0].shape))
check('VI.E spectral shortfall at 0.02 (%)',100*(1-10*(xp[0]-xm[0])/(6*A[0]*r3)),'0.668521')
check('VI.E ratio excess at 0.08 (%)',100*(perp[-1]/longitudinal[-1]-1),'16.594967')
check('G.4 beta_r at duplication',br,'108.44')
quartic = -(plus+minus)/(2*A**4)
for i,label in enumerate(['02','04','08']):
    check('G.4 beta_r from rotations at 0.'+label,quartic[i],['107.71','106.98','105.51'][i])
    L = read('ritz'+label+'.json')[-1]
    assert L['ritz']==ritz[i] and L['residual']==residual[i] and L['residual']<min(2e-7,L['ritz'])
    assert L['overlap']>.999
    print('G.4 Ritz overlap at 0.'+label,round(L['overlap'],7))
check('G.4 quartic shortfall at 0.02 (%)',100*(1-quartic[0]/br),'0.68')
for j in [0,2]:
    alternate=-(4*K[:,:,j+1]-K[:,:,j]).mean(axis=1)/(3*A**4)
    assert max(abs(alternate/quartic-1))<4e-6
    print('G.4 maximum relative change for angle pair',j,'%.3g'%max(abs(alternate/quartic-1)))
for j in [6,8]:
    direct=-raw[:,:,:,0,j].mean(axis=(1,2))/A**4
    assert max(abs(direct/quartic-1))<1.2e-6
    print('G.4 maximum relative discrepancy from derivative column',j,'%.3g'%max(abs(direct/quartic-1)))
axis = read('axis.json')
assert axis['iterations']==256 and not axis['converged_by_vector_tolerance']
assert axis['final_vector_difference']>1e-8
assert max(axis['C_v_residual'],axis['CT_u_residual'])<1e-6
print('G.1 final vector difference','%.3g'%axis['final_vector_difference'])
with (base/'subspaces.csv').open() as source:
    pairs=[u for u in csv.DictReader(source) if u['left']!='F0' and u['right']!='F0']
assert len(pairs)==28
check('G.3 largest absolute leading expert overlap',max(abs(float(u['X_top1'])) for u in pairs),'0.0463')

from itertools import combinations
with (base/'summary.csv').open() as f:
    data267 = list(csv.DictReader(f))
assert [int(v['bank']) for v in data267]==list(range(8))
def sector(key):
    return np.array([float(v[key]) for v in data267])
with np.load(base/'leading.npz') as source:
    V,Y = source['V'],source['Y']
V = V/np.sqrt(np.outer(V.diagonal(),V.diagonal()))
np.testing.assert_allclose(np.sqrt(Y.diagonal()),sector('router_kept'),rtol=1e-12)
hi=sector('top')**2/.92
lo=hi*sector('s2_s1')**2
np.testing.assert_allclose(np.sqrt(hi),sector('unrestricted_plus'))
assert min(hi)>1 and max(hi)<1.18 and max(lo)<.33
threshold=(1-lo)/(hi-lo)
check('V.D smallest required squared overlap',min(threshold),'0.79853')
gaps=[threshold[i]+threshold[j]-1-abs(V[i,j]) for i,j in combinations(range(8),2)]
assert len(gaps)==28 and min(gaps)>0
check('V.D smallest pair exclusion margin',min(gaps),'0.59617')
check('V.D fixed router, least restricted coupling',min(sector('perp'))/np.sqrt(.92),'1.02300')
check('V.D fixed expert, largest coupling',max(sector('expert_kept'))/np.sqrt(.92),'0.03405')
check('V.D negative offset, largest coupling',max(sector('top'))/np.sqrt(1.08),'0.99899')
check('G.3 individual RMS response',np.sqrt(np.trace(Y)/8/.92),'1.046')
check('G.3 mean response',np.sqrt(Y.mean()/.92),'0.404')
p,q=np.abs(np.linalg.eigh([[1.,1.],[1.,.92]])[1][:,0])
check('G.2 fixed amplitude ratio',(p*p+.92*q*q)/(2*p*q),'0.95916769')
check('V.D optimized amplitude ratio',np.sqrt(.92),'0.95916630')
Z=V*np.sqrt(np.outer(hi-lo,hi-lo))
bounds={}
for m in range(2,9):
    for subset in combinations(range(8),m):
        ids=list(subset)
        bounds[subset]=np.sqrt((np.sum(lo[ids])+eigvalsh(Z[np.ix_(ids,ids)])[-1])/m)
assert len(bounds)==247
for row in matrix('pool_subsets.csv'):
    if row[0]==1:
        continue
    assert abs(bounds[tuple(np.flatnonzero(row[1:9]))]-row[-2])<1e-12
check('V.D maximum bound for 247 pooled subsets',max(bounds.values()),'0.864209')
check('V.D bound for all eight',bounds[tuple(range(8))],'0.640408')
transfer=matrix('transfer.csv')
np.testing.assert_allclose(transfer[:,4],sector('perp')/np.sqrt(.92))
check('Fig. 7 minimum one-step separation (%)',min(transfer[:,2]),'82.3')
check('Fig. 7 maximum one-step separation (%)',max(transfer[:,2]),'82.6')
a=.05
t=np.tanh(a)
d=1/(1+t*t)
crossings=np.roots([-t*t,d*t*(3-t*t),d*d*(t*(1-t*t)/a-1)])
check('Fig. 3 first positive crossing',min(crossings[crossings>0])/a,'0.443')
def sqrtm(B):
    val,U=np.linalg.eigh(B)
    assert min(val)>0
    return (U*np.sqrt(val))@U.T
def scalar(B):
    X,R=sqrtm(B[:6,:6]),sqrtm(B[6:,6:])
    mixed=np.linalg.solve(R,B[6:,:6])@np.linalg.inv(X)
    alpha=np.trace(mixed)/6
    result=B.copy()
    result[6:,:6]=alpha*R@X
    result[:6,6:]=result[6:,:6].T
    return result,mixed,alpha
def upper(B):
    C=B[6:,:6]
    return 2/eigvalsh(B[6:,6:]+C@np.linalg.solve(.8*np.eye(6)-B[:6,:6],C.T))[-1]
I=np.eye(12)
Hs,M,alpha=scalar(H)
check('VII.B retained squared Frobenius norm (%)',600*alpha**2/norm(M)**2,'99.4')
check('VII.B margin excess (%)',100*(norm(M,2)-alpha)/(1-norm(M,2)),'27.5')
check('VII.B full upper limit',upper(H),'2.061')
check('VII.B scalar upper limit',upper(Hs),'2.128')
Dtrial=np.diag(np.sqrt([2.5]*6+[2.1]*6))
w=np.array(read('trial.json'))
u=np.linalg.solve(Dtrial,w)
assert abs(np.linalg.eigh(Dtrial@Hs@Dtrial)[1][:,-1]@u/norm(u))>1-1e-10
check('VII.B trial stiffness',w@H@w/(u@u),'2.021')
check('VII.B full stiffness',eigvalsh(Dtrial@H@Dtrial)[-1],'2.022')
check('VII.B scalar stiffness',eigvalsh(Dtrial@Hs@Dtrial)[-1],'1.984')
valid=[]
for name in ['primary']+[f'{g}_{j}' for g in ('basis','split') for j in range(1,5)]:
    B=H if name=='primary' else np.array(read(name+'.json')['H'])
    B=(B+B.T)/2
    assert eigvalsh(B)[0]>0
    if 2.5*eigvalsh(B[:6,:6])[-1]>=2:
        continue
    full,model=upper(B),upper(scalar(B)[0])
    assert model>full>0
    valid.append([name,full,model,100*(model/full-1)])
assert len(valid)==8 and sum(x<2.1<y for _,x,y,_ in valid)==2
check('F.4 minimum excess (%)',min(x[3] for x in valid),'0.88')
check('F.4 maximum excess (%)',max(x[3] for x in valid),'16.8')
with (base/'step_limits.csv').open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['sample','full','scalar','excess_percent'])
    writer.writerows(valid)
P=I-D@D@H
T=I-D@D@((N+N.T)/2)
def projection(v):
    return (w@np.linalg.solve(D@D,v))/(w@np.linalg.solve(D@D,w))
check('VII.B frozen two-step projection',projection(P@P@w),'0.930')
check('VII.B ordered two-step projection',projection(T@P@w),'1.15')
for i in [1,2]:
    states={float(k):np.array(v) for k,v in read('state_2.00_'+str(i)+'.json').items()}
    check('VII.B median projection step '+str(i),np.median([projection((states[a]-states[-a])/(2*a)) for a in [.0001,.0005,.001]]),['-0.962','1.15'][i-1])
arms=read('recomputed_states.json')
eta=.1/norm(hs[0],2)
Sc=np.linalg.matrix_power(I-eta*scalar(hs[0])[0],6)
for a in [.0025,.005]:
    vals={'soft':[],'hard':[]}
    errors=[]
    for arm in arms['arms']:
        if arm['amplitude']!=a:
            continue
        traj=(np.array(arm['states'])-arms['baseline'])/a
        vals[arm['direction']].append(norm(traj[-1]))
        errors.append(abs(norm(Sc@traj[0])/norm(traj[-1])-1))
    x,y=[np.sqrt(np.mean(np.square(vals[k]))) for k in ('soft','hard')]
    check('VII.B best separate error (%) '+str(a),100*abs(x-y)/(x+y),'17.0')
    check('VII.B largest scalar error (%) '+str(a),100*max(errors),'2.02' if a==.0025 else '2.12')
controls=matrix('controls.csv')
assert controls[0,2]>controls[0,3] and (controls[1:,2]<controls[1:,3]).all()
print('Fig. 5 controls with larger network-curvature norm',len(controls)-1)

drops=[]
for r in [.25,1.,4.]:
    for sg in [-1,1]:
        trial=runs[(runs[:,0]==0)&(runs[:,1]==r)&(runs[:,2]==sg)]
        assert np.array_equal(trial[:,3],np.arange(len(trial)))
        drops.append(100*(1-trial[-1,4]/trial[0,4]))
assert 0<min(drops) and max(drops)<.11
check('G.1 maximum drop at threshold (%)',max(drops),'0.1011')
np.testing.assert_allclose(projection(P@(I-D@D@((N+N.T)/2))@w),projection((I-D@D@((N+N.T)/2))@P@w),atol=1e-12,rtol=0)
check('F reversed order, same projection',projection(P@(I-D@D@((N+N.T)/2))@w),'1.15')
check('F median tangent cosine after rotation',np.median(controls[1:,0]),'0.0026')
res=[]
for i,label in enumerate(['02','04','08']):
    x=read('point'+label+'.json')
    res.append(x['relative_gradient'])
    assert abs(A[i]-x['axis_coordinate'])<1e-14
    assert [g['negative'] for g in x['groups']]==[0,1]
    assert all(g['residual']<1e-10 and .2*g['max_scaled']<.42 for g in x['groups'])
    np.testing.assert_allclose([.2*g['min_scaled'] for g in x['groups']],[xp[i],xm[i]],rtol=1e-12)
assert max(res)<1e-9
print('G.4 largest relative stationarity residual',format(max(res),'.3g'))
