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

def scalar(A):
    x, u = sqrt(A[:6, :6]), sqrt(A[6:, 6:])
    b = np.trace(np.linalg.solve(u, A[6:, :6]) @ np.linalg.inv(x))/6
    result = A.copy()
    result[6:, :6] = b*u@x
    result[:6, 6:] = result[6:, :6].T
    return result

def sufficient_error(A, ztz, ytz, yty):
    residual_sq = yty - 2*np.sum(ytz*A) + np.trace(A@ztz@A.T)
    assert residual_sq >= 0 and yty > 0
    return np.sqrt(residual_sq/yty)

with (DATA/'states_responses.tsv').open() as file:
    rows = list(csv.DictReader(file, delimiter='\t'))
states, measured = (np.array([[float(r[f'{k}_{i}']) for i in range(12)]
                              for r in rows]) for k in ('state','response'))
amplitudes = np.linalg.norm(states, axis=1)
native = np.isclose(amplitudes, .02, atol=1e-12, rtol=0)
z, y = states[native], measured[native]
assert len(z) == 24 and np.linalg.matrix_rank(z) == 12
assert np.max(np.min(np.linalg.norm(z[:, None] + z[None, :],axis=-1),axis=1)) < 1e-12
primary = [np.linalg.norm(y-z@a.T)/np.linalg.norm(y) for a in (H, scalar(H))]
np.testing.assert_allclose(primary,[.10345120236,.10316930143],atol=2e-10,rtol=0)
print('signed native probes',len(z),*primary)
differences = []
for kind in ('basis','split'):
    for i in range(1,5):
        stats = json.loads((DATA/f'{kind}_{i}.json').read_text())
        a = np.array(stats['H'])
        args = np.asarray(stats.get('ZTZ',z.T@z)), np.array(stats['YTZ']), stats['YTY']
        full, reduced = (sufficient_error(b,*args) for b in (a,scalar(a)))
        differences.append(100*(reduced-full))
        print(kind,i,full,reduced,differences[-1])
assert -.85 <= min(differences) <= -.75
assert 1.45 <= max(differences) <= 1.55
fixed = json.loads((DATA/'fixed.json').read_text())
assert np.linalg.norm(np.array(fixed['H_fixed'])-H)/np.linalg.norm(H) < 2e-8
for amp, stats in fixed['amplitudes'].items():
    z = states[np.isclose(amplitudes,float(amp),atol=1e-12,rtol=0)]
    err = sufficient_error(H,z.T@z,np.array(stats['YTZ']),stats['YTY'])
    print('fixed membership',amp,err,np.sqrt(stats['switch_sq']/stats['native_YTY']))
