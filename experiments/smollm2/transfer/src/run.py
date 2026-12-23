from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'

from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
measurements = json.loads((DATA / 'measurements.json').read_text())
sides = {(int(row['bank']),float(row['epsilon'])): row for row in measurements['sides']}
assert len(sides)==16 and len(measurements['targets'])==8
rows = []
for mode in measurements['modes']:
    e = mode['epsilon']
    M = np.asarray(mode['increment_matrix'])
    vals, vectors = np.linalg.eigh(M)
    u, v = vectors[:,-1]
    t = M[0,1]
    ax, au = 1 + np.diag(M)
    threshold = np.sqrt((1-ax)*(1-au))/t
    for target in measurements['targets']:
        i = int(target['bank'])
        d,r,y = [float(target[k]) for k in ('top1_bilinear_ratio','Cv1_norm_ratio','CTu1_norm_ratio')]
        perpendicular = np.sqrt(y*y-d*d)
        g = (ax-1)*u*u+(au-1)*v*v+2*t*u*v*d
        s = sides[i,e]
        observed = float(s['g_obs'])
        distance = float(s['observed_displacement_central'])/mode['central_norm']
        separation = np.sqrt(1+2*observed*(1+(2.3380015445305057e-15/mode['raw_norm'])**2)+distance**2)
        router, expert = perpendicular/threshold, r/threshold
        assert observed < 0 and abs(g-observed) < 7.62e-7 and (router-1)*e > 0
        if e > 0:
            assert .823 < separation < .827 and .022 < expert < .035
        rows.append(dict(sample=i+1,cohort='primary' if i<6 else 'replication',epsilon=e,
                         source_linear=vals[-1],target_odd_g=observed,target_linear_g=g,
                         d=d,norm=y,cosine=d/y,orthogonal=perpendicular,distance=distance,
                         router_fixed=router,expert_fixed=expert,odd_retention_reconstructed=separation))
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
for e in (-.08,.08):
    selected=[r for r in rows if r['epsilon']==e]
    print(e, {k:[min(x[k] for x in selected),max(x[k] for x in selected)]
              for k in ('source_linear','target_odd_g','router_fixed','expert_fixed',
                        'odd_retention_reconstructed','d','norm','cosine','orthogonal','distance')})
