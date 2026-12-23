from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
H = np.loadtxt(DATA.parents[1] / 'coupling/data/hessian.tsv')
assert H.shape == (12, 12)
def sqrt(A):
    vals, vectors = np.linalg.eigh(A)
    assert min(vals) > 0
    return (vectors * np.sqrt(vals)) @ vectors.T
X, U = sqrt(H[:6, :6]), sqrt(H[6:, 6:])
K = np.linalg.solve(U, H[6:, :6]) @ np.linalg.inv(X)
alpha = np.trace(K)/6
norm = np.linalg.norm
def read(name):
    return json.loads((DATA/(name+'.json')).read_text())
w=np.array(read('preflight')['w'])
A=H.copy()
A[6:,:6]=alpha*U@X
A[:6,6:]=A[6:,:6].T
D=np.diag(np.sqrt([2.5]*6+[2.1]*6))
v=D@np.linalg.eigh(D@A@D)[1][:,-1]
assert abs(abs(w@v/norm(v))-1)<1e-10 and abs(norm(w)-1)<1e-12
G=np.diag([2.5]*6+[2.]*6)
M=np.linalg.inv(G)
P=lambda x: w@M@x/(w@M@w)
S=[{float(k):np.array(x) for k,x in read(f'state_2.00_{n}').items()} for n in range(3)]
a=read('point_2.00')
assert norm(S[1][0]-a['z'])<1e-12 and norm(S[2][0]-S[1][0]+G@a['gradient'])<1e-12
H1=np.array(a['raw'])
J0,J1=[np.eye(12)-G@T for T in (H,(H1+H1.T)/2)]
proj=[np.median([P((state[x]-state[-x])/(2*x)) for x in (1e-4,5e-4,1e-3)]) for state in S]
r=[proj[0],proj[1],P(J0@J0@w),P(J1@J0@w),proj[2]]
assert [round(x,3) for x in r]==[1.,-.962,.930,1.154,1.154]
print('start one_step frozen_two moving_two measured_two')
print(' '.join(f'{v:.8f}' for v in r))
