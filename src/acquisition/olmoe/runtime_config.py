from pathlib import Path
import hashlib
import json
import os

P = Path(__file__).resolve().parent
R = P / 'common'
O = Path(os.environ['PROJECT1_NMIX_OUTPUT'])
M = Path(os.environ['PROJECT1_OLMOE_MODEL'])
BANK = Path(os.environ['PROJECT1_NMIX_BANK_JSONL'])
CACHE_ROOT = Path(os.environ['PROJECT1_NMIX_CACHE_ROOT'])
CONFIG = json.loads((R / 'config.json').read_text())

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def put(name, value):
    path = O / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
