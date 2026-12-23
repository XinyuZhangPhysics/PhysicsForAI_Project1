"""Evaluate rescans against the same sufficient-statistic representation as the archive."""
import argparse
import json
from pathlib import Path

import numpy as np


def statistics(h, z, y):
    assert h.shape == (12,12) and y.shape == z.shape == (24,12)
    assert np.all(np.isfinite(h)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z))
    assert np.array_equal(h,h.T)
    return {'H': h, 'ZTZ': z.T@z, 'YTZ': y.T@z, 'YTY': np.sum(y*y)}


def scalar(h):
    roots=[]
    for block in (h[:6,:6],h[6:,6:]):
        eigen, vector=np.linalg.eigh(block)
        assert min(eigen)>0
        roots.append((vector*np.sqrt(eigen))@vector.T)
    x,u=roots
    k=np.linalg.solve(u,h[6:,:6])@np.linalg.inv(x)
    b=np.trace(k)/6*u@x
    return np.block([[h[:6,:6],b.T],[b,h[6:,6:]]])


def run(output, references):
    results=[]
    directions=np.loadtxt(Path(__file__).with_name('common')/'T0_DIRECTIONS.tsv',delimiter='\t')
    expected_states=np.array([sign*.02*d for d in directions for sign in (-1,1)])
    for kind,folder,h_file,y_file in (
            ('basis',output/'bases','H_A_sym.npy','B_raw_gradients_responses.npz'),
            ('split',output/'partitions','H_A_SYM.npy','B_RESPONSES.npz')):
        for i in range(1,5):
            data=folder/f'{kind}_{i:02}'
            h=np.load(data/h_file,allow_pickle=False)
            with np.load(data/y_file,allow_pickle=False) as bank:
                z,y=bank['states'],bank['responses']
            assert np.array_equal(z,expected_states)
            norms=[float(np.linalg.norm(y-z@m.T)/np.linalg.norm(y)) for m in (h,scalar(h))]
            measurements=statistics(h,z,y)
            prior=json.loads((references/f'{kind}_{i}.json').read_text())
            results.append(dict(experiment=kind,index=i,full=norms[0],scalar=norms[1],
                                scalar_minus_full_pct_points=100*(norms[1]-norms[0]),
                                archive_maximum_absolute_delta={
                                    name:float(np.max(np.abs(measurements[name]-prior[name])))
                                    for name in prior},
                                sufficient_statistics={k:np.asarray(v).tolist() for k,v in measurements.items()}))
    (output/'resampling_audit.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    delta=[r['scalar_minus_full_pct_points'] for r in results]
    # Same frozen extrema check as the archive verifier.
    assert -.85 <= min(delta) <= -.75
    assert 1.45 <= max(delta) <= 1.55


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    run(args.output,root/'experiments/olmoe/prediction/data')
