"""Run disjoint frozen rate cells and combine their verified trajectory rows."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bindings import verify_inputs

HERE=Path(__file__).resolve().parent


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checkpoint_group(group,root,identity):
    label='cells-'+'-'.join(map(str,group))
    parent=root/label
    parent.mkdir(parents=True,exist_ok=True)
    for receipt in sorted(parent.glob('attempt-*/receipt.json')):
        record=json.loads(receipt.read_text())
        path=receipt.parent
        if record['identity']==identity and all((path/f).is_file() and digest(path/f)==h for f,h in record['files'].items()):
            return path,record
    n=1
    while (parent/f'attempt-{n:03}').exists():
        n+=1
    path=parent/f'attempt-{n:03}'
    path.mkdir()
    env=dict(os.environ,PAPER1_RATES_OUTPUT=str(path),PAPER1_RATES_CELLS=','.join(map(str,group)))
    with (path/'run.log').open('w') as log:
        subprocess.run([sys.executable,'-E','-s','-B',str(HERE/'measure.py')],env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    names=['P2J_TRAJECTORIES.parquet','P2J_TRAINING_COMPLETION.json','P2J_CHECKPOINT_INDEX.json']
    files={name:digest(path/name) for name in names}
    record=dict(identity=identity,cells=group,files=files)
    tmp=path/'receipt.tmp'
    tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(path/'receipt.json')
    return path,record


def run(output,cache,workers):
    source,spectrum,_=verify_inputs()
    with (HERE/'frozen_cells.csv').open() as f:
        rows=list(csv.DictReader(f))
    identity=dict(source=digest(source),spectrum=digest(spectrum),measure=digest(HERE/'measure.py'),
                  bindings=digest(HERE/'bindings.json'),grid=digest(HERE/'frozen_cells.csv'),
                  runtime=sys.version,packages=runtime_versions())
    # Interleaving by cell ID spreads comparable frozen horizons across workers.
    groups=[[int(row['cell']) for row in rows[i::workers]] for i in range(workers)]
    root=cache / hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures=[pool.submit(checkpoint_group, group,root,identity) for group in groups]
        receipts=[f.result() for f in futures]
    parts=[]
    complete=[]
    for folder,record in receipts:
        table=pq.read_table(folder/'P2J_TRAJECTORIES.parquet')
        assert set(table['cell'].to_pylist())==set(record['cells'])
        parts.append(table)
        q=json.loads((folder/'P2J_TRAINING_COMPLETION.json').read_text())
        assert q['status']=='COMPLETE' and q['scientific_cells']==len(record['cells'])
        complete.append(q)
    table=pa.concat_tables(parts).sort_by([('cell','ascending'),('update','ascending'),('sign','ascending')])
    locator=[tuple(r[k] for k in ('cell','update','sign')) for r in table.to_pylist()]
    assert len(locator)==len(set(locator))
    assert set(table['cell'].to_pylist())=={int(r['cell']) for r in rows}
    out=output/'P2J_TRAJECTORIES.parquet'
    pq.write_table(table,out.with_suffix('.tmp'))
    out.with_suffix('.tmp').replace(out)
    summary=dict(status='COMPLETE',primary_updates=sum(r['primary_updates'] for r in complete),
                 frozen_budget=sum(r['frozen_budget'] for r in complete), logged_rows=len(locator),
                 cells=sorted([c for r in complete for c in r['cell_status']],key=lambda c:c['cell']),
                 workers=workers,trajectory_sha256=digest(out),
                 group_receipts=[dict(path=str(folder),**record) for folder,record in receipts])
    assert summary['frozen_budget']==912
    (output/'P2J_TRAINING_COMPLETION.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Frozen primary updates:',summary['primary_updates'],'/',summary['frozen_budget'],flush=True)


def runtime_versions():
    import importlib.metadata as metadata
    return {key:metadata.version(key) for key in ('numpy','torch','transformers','pyarrow','safetensors')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('workers',type=int,choices=range(1,16))
    args=p.parse_args()
    run(args.output,args.cache,args.workers)
