"""Build the Paper I numerical supplement from the release measurements."""
import argparse
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

root = Path(__file__).resolve().parent
url = 'https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/releases/download/v1.1.0/PaperI_Reproducibility.zip'
expected = 'd7a9ee7a77ad38818e0d303ac4641432ef8a214a8c943aa04ed145e3c91b4653'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive', type=Path, help='Local copy of the release ZIP for offline use')
parser.add_argument('--output', type=Path, default=Path('supplement'))
parser.add_argument('--zip', type=Path, help='Also create a distributable ZIP')
args = parser.parse_args()

def release():
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()

manifest = (root/'SHA256SUMS').read_bytes()
files = {'SHA256SUMS': manifest}
source = args.archive.read_bytes() if args.archive else release()
if hashlib.sha256(source).hexdigest()!=expected:
    raise SystemExit('Verify the SHA-256 digest of PaperI_Reproducibility.zip')
with zipfile.ZipFile(io.BytesIO(source)) as z:
    for line in manifest.decode().splitlines():
        digest, name = line.split('  ',1)
        if Path(name).is_absolute() or '..' in Path(name).parts or name in files:
            raise SystemExit('Invalid manifest path')
        local = root/name
        data = local.read_bytes() if local.is_file() else z.read('supplement/'+name)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise SystemExit('SHA-256 mismatch for '+name)
        files[name]=data
args.output.mkdir(parents=True,exist_ok=False)
for name,data in files.items():
    target=args.output/name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(data)
print(len(files),'files assembled in',args.output)
if args.zip:
    with zipfile.ZipFile(args.zip,mode='x') as out:
        for name in sorted(files):
            item=zipfile.ZipInfo('supplement/'+name,(2026,12,28,0,0,0))
            item.create_system=3
            item.external_attr=0o100644 << 16
            out.writestr(item,files[name])
    print(hashlib.sha256(args.zip.read_bytes()).hexdigest(),args.zip)
