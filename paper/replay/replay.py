from pathlib import Path
import hashlib
import sys
import subprocess
import shutil
import os
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--plots',action='store_true')
args=parser.parse_args()
base=Path(__file__).resolve().parent
out=args.output.resolve()
if out==base or base/'inputs' in out.parents or out.exists():
    raise SystemExit('Specify a new output directory outside inputs.')
paths=[]
for line in (base/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1)
    f=base/name
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        raise SystemExit('Input digest mismatch for '+name)
    paths.append(f)
out.mkdir(parents=True)
for f in paths:
    shutil.copyfile(f,out/f.name)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
jobs=['transfer','spectra','angular','rotation','retention','check']
if args.plots:
    jobs+=['prototype','rates','analytic','render']
for name in jobs:
    with (out/(name+'.log')).open('wb') as stream:
        r=subprocess.run([sys.executable,'-B',name+'.py'],env=env,cwd=out,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit('Review '+str(out/(name+'.log')))
    print(name,'OK')
observed=(out/'check.log').read_text().splitlines()
expected=(base/'expected.txt').read_text().splitlines()
if observed!=expected:
    raise SystemExit('Review the differences between check.log and expected.txt.')
print(len(paths),'input files verified and',len(observed),'diagnostics matched.')
