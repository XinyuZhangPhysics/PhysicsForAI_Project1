from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
a=.05
t=np.tanh(a)
d=1/(1+t*t)
roots=np.roots([-t*t,d*t*(3-t*t),d*d*(t*(1-t*t)/a-1)])
print('Crossover roots delta/a', roots/a)
assert round(min(roots)/a,3)==.443
