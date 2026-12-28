"""Build the Paper I numerical supplement from the release measurements."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

root = Path(__file__).resolve().parent
url = 'https://api.github.com/repos/XinyuZhangPhysics/PhysicsForAI_Project1/releases/tags/v1.1.0'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive', type=Path, help='Local copy of the release ZIP for offline use')
parser.add_argument('--output', type=Path, default=Path('supplement'))
parser.add_argument('--zip', type=Path, help='Also create a distributable ZIP')
args = parser.parse_args()

def download(link):
    with urllib.request.urlopen(link, timeout=120) as response:
        return response.read()

def release():
    assets = json.loads(download(url))['assets']
    options = [x for x in assets if x['name'].endswith('.zip')]
    if len(options) > 1:
        options = [x for x in options if x['name']=='PaperI_Reproducibility.zip']
    if len(options)!=1:
        raise SystemExit('Specify a release ZIP with --archive')
    return download(options[0]['browser_download_url'])

manifest = (root/'SHA256SUMS').read_bytes()
files = {'SHA256SUMS': manifest}
source = args.archive if args.archive else io.BytesIO(release())
with zipfile.ZipFile(source) as z:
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
