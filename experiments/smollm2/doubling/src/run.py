from pathlib import Path
import csv
import json
import os
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'

with Path(os.environ.get('PAPER1_DOUBLING_TRAJECTORY',DATA / 'trajectories.csv')).open() as file:
    rows = list(csv.DictReader(file))
arms = json.loads((DATA / 'arms.json').read_text())
assert len(rows) == 248 and len(arms) == 8
residuals = {}
for arm in arms:
    e = arm['epsilon']
    gamma = np.log(max(np.linalg.eigvals([[.8,.2],[.2,.8+.2*e]])))
    trajectory = [row for row in rows if row['arm'] == arm['arm']]
    n = np.array([int(row['n']) for row in trajectory])
    assert np.array_equal(n, np.arange(33 if e < 0 else 29))
    p, f = [np.polyfit(n, np.log([float(row[k]) for row in trajectory]), 1)[0]
            for k in ('A1', 'A_f')]
    error_pct = 100*abs(f/(2*gamma)-1)
    assert error_pct < .5 and abs(f/(2*p)-1) < .00013
    residuals.setdefault((e,arm['scale']),[]).append(f-2*p)
    print(arm['arm'],p,f,error_pct)
for e in (-.08,.08):
    ratio = abs(np.mean(residuals[e,1])/np.mean(residuals[e,.5]))
    assert 3.98 < ratio < 4.02
    print(e,ratio)
