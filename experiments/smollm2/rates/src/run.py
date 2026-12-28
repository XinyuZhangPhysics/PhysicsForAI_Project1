from pathlib import Path
import csv
import json
import os
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'

from collections import defaultdict
horizons = {-.24: (24,12,8), -.08: (72,32,20), .08: (72,28,20), .24: (24,12,8)}
ratios = (.25,1,4)
arms = defaultdict(list)
if model_input := os.environ.get('PAPER1_RATE_TRAJECTORY'):
    from pyarrow.parquet import read_table
    rows_in = read_table(model_input, columns=['epsilon','r_eta','sign','update','A1','full_amplitude_ratio']).to_pylist()
else:
    with (DATA/'projected.csv').open() as file:
        rows_in = list(csv.DictReader(file))
for row in rows_in:
    e = float(row['epsilon'])
    if e in horizons:
        arms[e,float(row['r_eta']),int(row['sign'])].append(row)
critical, discrete, measured = [], [], []
for e, windows in horizons.items():
    for r, horizon in zip(ratios,windows):
        stop=min([horizon+1]+[int(row['update']) for sign in (-1,1)
            for row in arms[e,r,sign] if float(row['full_amplitude_ratio'])>1.4])
        assert stop>=2
        slopes, maximum = [], []
        for sign in (-1,1):
            rows=sorted(arms[e,r,sign],key=lambda row:int(row['update']))
            n=np.array([int(row['update']) for row in rows])
            np.testing.assert_array_equal(n,np.arange(horizon+1))
            n,rows=n[:stop],rows[:stop]
            slopes.append(np.polyfit(n,np.log([float(row['A1']) for row in rows]),1)[0])
            maximum.append(max(float(row['full_amplitude_ratio']) for row in rows))
        approx=e/(1-e)/(5+5/r)
        exact=np.log(max(np.linalg.eigvals([[.8,.2],[.2*r,1-.2*r*(1-e)]])))
        empirical=np.mean(slopes)
        ok=max(maximum)<=1.4
        assert np.sign(empirical)==np.sign(exact)
        assert ok
        print(e,r,stop-1,exact,empirical,maximum,ok)
        critical.append(approx)
        discrete.append(exact)
        measured.append(empirical)
o=np.array(measured)
def error(p):
    return 100*np.linalg.norm(np.array(p)-o)/np.linalg.norm(o)
print('Relative L2 percentage errors:',error(critical),error(discrete))
