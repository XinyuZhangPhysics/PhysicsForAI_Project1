"""Plot the four paper figures that need only the repository inputs."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
records=(root/'experiments/smollm2/rates/data/projected.csv').read_bytes()
(out/'projected.csv').write_bytes(records+b'\n')
for job in ['prototype','rates','analytic']:
    script=job+'.py'
    shutil.copyfile(root/'paper/replay/inputs'/script,out/script)
    subprocess.run([sys.executable,'-I','-B',script],cwd=out,check=True)
