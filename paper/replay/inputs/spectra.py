from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
h, c, q, _, _ = np.loadtxt(root / "contractions.csv", delimiter=",", skiprows=1).mean(0)
r = q / (8 * h**1.5)
br = -4 * c / (3 * h**2)
beta = np.loadtxt(root / "frozen.csv", delimiter=",", skiprows=1)[0]
n = 576
triangle = np.tril_indices(n)
offsets = np.loadtxt(root / "stationary.csv", delimiter=",", skiprows=1)
assert np.array_equal(offsets[:, 0], [.02, .04, .08])

def symmetric(v):
    m = np.empty((n, n))
    m[triangle] = v
    m[triangle[::-1]] = v
    return m

def lowest(blocks, key):
    C = symmetric(blocks[key + "_C"]) / h**2
    D = symmetric(blocks[key + "_D"]) / h
    d, V = np.linalg.eigh(C)
    assert d.min() > -1e-11
    B = np.sqrt(np.maximum(d, 0))[:, None] * V.T
    z = np.linalg.eigvalsh(np.block([[np.eye(n), B], [B.T, D]]))
    assert np.count_nonzero(z < 0) == np.count_nonzero(np.linalg.eigvalsh(D - C) < 0)
    assert z[1] > 0 and .2 * z[-1] < .42
    return z[0]

def calculate():
    results = []
    with np.load(root / "blocks.npz", allow_pickle=False) as blocks:
        for e, length, cosine, ritz, residual in offsets:
            assert 0 < cosine <= 1 and residual < 2e-7 < ritz
            A = np.sqrt(h / 2) * length * cosine
            s = e / (1 - e)
            lp, lm = [lowest(blocks, f"group_{round(e*100):02d}_{g}") for g in [1, -1]]
            xp, xm = .2 * lp, .2 * lm
            assert xp > 0 > xm
            estimate = 2 * 10 * (xp - xm) / (12 * A)
            ratio = -np.log1p(-xm) / np.log1p(-.2 * ritz)
            leading = 3 * abs(r) / np.sqrt(4 * beta * s)
            results.append([e, s, A, lp, lm, xp, xm, estimate, r, 100*(estimate/r-1), ratio, leading])
    return np.array(results)

if __name__ == "__main__":
    data = calculate()
    np.testing.assert_allclose(data[:, 7], [8.85062137, 8.79024881, 8.66689281], atol=1e-7, rtol=0)
    np.testing.assert_allclose(data[:, 10], [9.489711, 6.871024, 5.033699], atol=1e-6, rtol=0)
    np.testing.assert_allclose([h, r, br], [.017010030317354513, 8.9101878784931, 108.44434875035], rtol=1e-10)
    header = "epsilon,epsilon_s,A,lambda_plus_over_h1,lambda_minus_over_h1,xi_plus,xi_minus,R3_spectrum,R3_token,percent_difference,rate_ratio,leading_ratio"
    np.savetxt(root / "spectra.csv", data, delimiter=",", header=header, comments="", fmt="%.16g")
    print(header)
    print(data)
