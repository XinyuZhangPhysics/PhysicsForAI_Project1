"""Immutable P2J.1 paths and deterministic I/O; no model calls."""
from pathlib import Path
import os
import hashlib,json,csv,datetime
OUT=Path(os.environ['PAPER1_RATES_OUTPUT'])
SOURCE=Path(__file__).parent
COUNTERS=dict(NEW_MODEL_DOWNLOAD_BYTES=0,NEW_DATA_DOWNLOAD_BYTES=0,NEW_BANK_COUNT=0,PRIMARY_MULTISTEP_UPDATES_BEFORE_AMENDED_SEAL=0,AMENDMENT_COUNT=1,OUTCOME_DEPENDENT_SCIENCE_CHANGE_COUNT=0)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def csvread(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def write(n,d):
 p=OUT/n;assert not p.exists(),p;p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');p.chmod(0o444)
def textout(n,s):
 p=OUT/n;assert not p.exists(),p;p.write_text(s);p.chmod(0o444)
def csvout(n,rows):
 p=OUT/n;assert not p.exists(),p
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 p.chmod(0o444)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
