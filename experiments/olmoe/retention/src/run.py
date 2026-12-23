from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'

with (DATA / 'path_lengths.csv').open() as file:
    paths = list(csv.DictReader(file))
for amplitude in (.0025, .005):
    soft, hard = [
        np.array([float(row['delta_norm_to']) / amplitude for row in paths
                  if int(row['step_to']) == 6 and float(row['amplitude']) == amplitude
                  and row['direction'] == 'canonical_' + direction])
        for direction in ('soft', 'hard')
    ]
    assert len(soft) == len(hard) == 2
    s, h = np.linalg.norm(soft), np.linalg.norm(hard)
    bound = (s-h) / (s+h)
    assert .945 < min(soft) <= max(soft) < .946
    assert .669 < min(hard) <= max(hard) < .673
    assert abs(bound - .169905) < 2e-6
    print(amplitude, soft, hard, bound)

fresh = json.loads((DATA/'recomputed_states.json').read_text())
base = np.asarray(fresh['baseline'])
H0 = np.asarray(fresh['curvature'][0])
g = np.asarray(fresh['gradient'])
eta = min(.10/np.max(np.abs(np.linalg.eigvalsh(H0))), .005/np.linalg.norm(g[0]))
assert base.shape==(7,12) and g.shape==(6,12) and len(fresh['arms'])==8
np.testing.assert_allclose(base[1:],base[:-1]-eta*g,rtol=0,atol=2e-12)
for amplitude in (.0025,.005):
    values={}
    for direction in ('soft','hard'):
        pair = sorted((arm for arm in fresh['arms'] if arm['amplitude']==amplitude
                       and arm['direction']==direction),key=lambda arm:arm['sign'])
        assert [arm['sign'] for arm in pair]==[-1,1]
        deltas=np.array([np.asarray(arm['states'])-base for arm in pair])
        np.testing.assert_allclose(deltas[0,0],-deltas[1,0],rtol=0,atol=2e-12)
        np.testing.assert_allclose(np.linalg.norm(deltas[:,0],axis=1),amplitude,rtol=0,atol=2e-12)
        values[direction]=np.linalg.norm(deltas[:,-1],axis=1)/amplitude
        if direction=='soft':
            assert .945 < min(values[direction]) <= max(values[direction]) < .946
        else:
            assert .669 < min(values[direction]) <= max(values[direction]) < .673
    s,h=(np.linalg.norm(values[k]) for k in ('soft','hard'))
    bound=(s-h)/(s+h)
    expected=.1699052875943501 if amplitude==.0025 else .1699042169563934
    assert abs(bound-expected)<2e-6
    print('independent acquisition',amplitude,values['soft'],values['hard'],bound)
