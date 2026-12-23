from pathlib import Path
import os
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
H = np.loadtxt(os.environ.get('PAPER1_MEASURED_HESSIAN', DATA / 'hessian.tsv'))
assert H.shape == (12, 12)
def sqrt(A):
    vals, vectors = np.linalg.eigh(A)
    assert min(vals) > 0
    return (vectors * np.sqrt(vals)) @ vectors.T
X, U = sqrt(H[:6, :6]), sqrt(H[6:, 6:])
K = np.linalg.solve(U, H[6:, :6]) @ np.linalg.inv(X)
alpha = np.trace(K)/6

kappa = np.linalg.svd(K, compute_uv=False)[0]
fraction = 100 * 6 * alpha**2 / np.linalg.norm(K)**2
excess = 100 * (kappa-alpha)/(1-kappa)
result = [kappa, alpha, fraction, 1-kappa, 1-alpha, excess]
np.testing.assert_allclose(result, [.7592025,.6929070,99.3818945,.2407975,.3070930,27.5316155],
                           atol=5e-7, rtol=0)
print(*result)
