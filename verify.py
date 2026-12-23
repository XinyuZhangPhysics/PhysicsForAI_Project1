"""Recompute available outputs from included independent numerical inputs."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
output = args.output.resolve()
if output == root:
    parser.error('choose a results directory other than the repository root')
output = output / 'verification'
output.mkdir(parents=True, exist_ok=False)
environment = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(output/'matplotlib'),
                   OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
for setting in ('PAPER1_MEASURED_HESSIAN','PAPER1_DOUBLING_TRAJECTORY','PAPER1_RATE_TRAJECTORY'):
    environment.pop(setting,None)
for program in sorted((root/'experiments').glob('*/*/src/run.py')):
    family = program.parents[1].name
    arguments = ['--output', str(output/'transfer.csv')] if family=='transfer' else []
    with (output/(family+'.txt')).open('w') as log:
        subprocess.run([sys.executable, '-I', '-B', str(program), *arguments],
                       cwd=output, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(family, 'PASS')
subprocess.run([sys.executable, '-I', '-B', str(root/'src/render.py'),
                '--output', str(output/'figures'), '--transfer', str(output/'transfer.csv')],
               cwd=output, env=environment, check=True)
assert len(list((output/'figures').glob('*.pdf')))==4
