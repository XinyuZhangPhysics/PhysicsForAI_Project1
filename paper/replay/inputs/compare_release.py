import argparse
import json
from pathlib import Path
import numpy as np
from spectra import root, offsets, symmetric, beta

parser = argparse.ArgumentParser()
parser.add_argument("repository", type=Path)
args = parser.parse_args()
data = args.repository / "experiments/smollm2/split/data"
with np.load(root / "blocks.npz", allow_pickle=False) as blocks:
    assert len(blocks.files) == 12
    for stem in blocks.files:
        np.testing.assert_array_equal(symmetric(blocks[stem]), np.loadtxt(data / (stem + ".csv"), delimiter=","))
assert (root / "contractions.csv").read_text().strip() == (data / "contractions.csv").read_text().strip()
assert beta == json.loads((data / "origin.json").read_text())["beta"]
for e, length, cosine, ritz, residual in offsets:
    m = json.loads((data / f"metrics_{round(100*e):02d}.json").read_text())
    np.testing.assert_allclose([length, ritz, residual], [m["displacement_norm"], m["ritz"], m["residual"]], rtol=1e-12, atol=0)
print("Release matrices, contractions, lengths, Ritz values, residuals and quartic coefficient match.")
