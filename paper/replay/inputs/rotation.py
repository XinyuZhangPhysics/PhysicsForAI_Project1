from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parent
def sv(A,B,C):
 return np.linalg.svd(np.linalg.solve(np.linalg.cholesky(A),np.linalg.solve(np.linalg.cholesky(C),B.T).T),compute_uv=False)[0]
def peak(T):
 return sv(T[6:,6:],T[6:,:6],T[:6,:6])
stats=[]
for i in range(6):
 d=json.loads((DATA/f'chart_{i}.json').read_text())
 G,H,N,R=map(lambda n:np.array(d[n]),('gram','full','network','rows'))
 if not i: base=G
 assert np.allclose(G[:6,:6],base[:6,:6]) and np.allclose(G[6:,6:],base[6:,6:])
 assert np.allclose(H[6:,:6],R[:,6:].T+N,atol=1e-7)
 assert np.linalg.eigvalsh(H)[0]>0
 stats.append([peak(G),peak(H),sv(H[6:,6:],R[:,6:].T,H[:6,:6]),sv(H[6:,6:],N,H[:6,:6])])
s=np.array(stats)
print('Principal cosine, kappa, pullback, network',s,sep='\n')
assert np.all(s[1:,3]>s[1:,2])
med=np.median(s[1:],axis=0)
print('medians',med)
assert np.allclose(s[0],[.839,.759,.808,.0687],rtol=.001)
assert np.allclose(med,[.00262,.0865,.0354,.105],rtol=.002)

np.savetxt(DATA/'controls.csv',s,delimiter=',',header='cosine,kappa,pullback,network')
