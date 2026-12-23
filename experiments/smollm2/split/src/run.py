from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'

origin=json.loads((DATA/'origin.json').read_text())
h,c,q,_,_=np.loadtxt(DATA/'contractions.csv',skiprows=1,delimiter=',').mean(0)
h2=h*(1-origin['second_scaled'])
cubic=abs(q)/(8*h**1.5)
br=-4*c/(3*h*h)
assert round(h2,5)==.00831 and round(cubic,2)==8.91 and round(br)==108
print('origin contractions:',h,h2,cubic,br,origin['beta'])
for offset,expected in zip(('02','04','08'),(9.49,6.87,5.03)):
    d=json.loads((DATA/f'metrics_{offset}.json').read_text())
    rel=d['grad_norm_scaled']/d['displacement_norm']
    assert rel<8e-10 and d['residual']<2e-7 and d['overlap']>.99
    spectra=[]
    for sign in (-1,1):
        stem = f'group_{offset}_{sign}'
        C = np.loadtxt(DATA/f'{stem}_C.csv', delimiter=',') / h**2
        D = np.loadtxt(DATA/f'{stem}_D.csv', delimiter=',') / h
        vals,vectors=np.linalg.eigh(C)
        assert min(vals)>-1e-11
        B=np.sqrt(vals.clip(0))[:,None]*vectors.T
        spectrum=np.linalg.eigvalsh(np.block([[np.eye(len(vals)),B],[B.T,D]]))
        assert np.count_nonzero(spectrum<0)==np.count_nonzero(np.linalg.eigvalsh(D-C)<0)
        spectra.extend(spectrum)
    index=np.count_nonzero(np.array(spectra)<0)
    stiffness=.2*max(spectra)
    growth,ritz=np.log1p(-.2*np.array([min(spectra),d['ritz']]))
    ratio=-growth/ritz
    assert index==1 and stiffness<.42 and round(ratio,2)==expected
    print(offset,rel,index,stiffness,growth,ritz,ratio)
