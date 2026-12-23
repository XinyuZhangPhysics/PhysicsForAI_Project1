from pathlib import Path
import os
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
H = np.loadtxt(os.environ.get('PAPER1_MEASURED_HESSIAN', DATA.parents[1] / 'coupling/data/hessian.tsv'))
assert H.shape == (12, 12)
def sqrt(A):
    vals, vectors = np.linalg.eigh(A)
    assert min(vals) > 0
    return (vectors * np.sqrt(vals)) @ vectors.T
X, U = sqrt(H[:6, :6]), sqrt(H[6:, 6:])
K = np.linalg.solve(U, H[6:, :6]) @ np.linalg.inv(X)
alpha = np.trace(K)/6
Hsc=H.copy()
Hsc[6:,:6]=alpha*U@X
Hsc[:6,6:]=Hsc[6:,:6].T
def measure(A):
 C=A[:6,6:]
 cap=2/max(np.linalg.eigvalsh(A[6:,6:]+C.T@np.linalg.solve(.8*np.eye(6)-A[:6,:6],C)))
 D=np.diag(np.sqrt([2.5]*6+[2.10]*6))
 a,Q=np.linalg.eigh(D@A@D)
 assert min(a)>0
 return cap,1-max(a),Q[:,-1]@D@H@D@Q[:,-1]
for j,A in enumerate([H,Hsc]):
 z=measure(A)
 print('step cap, multiplier, full quotient', z)
 assert np.allclose(z,[(2.061,-1.022,2.022),(2.128,-.984,2.021)][j],atol=.0005,rtol=0)
