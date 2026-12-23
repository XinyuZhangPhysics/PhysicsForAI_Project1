"""Rebuild and verify the frozen source and target identities from a pinned shard."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from pyarrow.parquet import ParquetFile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--shard',required=True,type=Path)
parser.add_argument('--tokenizer',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
parser.add_argument('--source-tokens',type=Path)
args=parser.parse_args()

def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

seal=json.loads((Path(__file__).resolve().parents[1]/'config/bank_digests.json').read_text())
assert file_sha(args.shard)==seal['shard_sha256']
tokenizer=AutoTokenizer.from_pretrained(str(args.tokenizer.parent),local_files_only=True,
                                        trust_remote_code=False)
seen=set()
selected=[]
for batch in ParquetFile(args.shard).iter_batches(batch_size=128,columns=['text']):
    texts=batch.column(0).to_pylist()
    ids = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=256)['input_ids']
    for encoded in ids:
        if len(encoded)!=256:
            continue
        array=np.asarray(encoded,dtype=np.int64)
        digest=array_sha(array)
        if digest in seen:
            continue
        seen.add(digest)
        selected.append((array,digest))
        if len(selected)==2368:
            break
    if len(selected)==2368:
        break
assert len(selected)==2368 and len(seen)==2368
assert [d for _,d in selected[:2112]]==seal['historical_prefix_token_sha256']
assert [d for _,d in selected[2112:]]==seal['continuation_token_sha256_unpermuted']
source_array=np.stack([x for x,_ in selected[:32]])
source=array_sha(source_array)
assert source==seal['F0_array_sha256']
assert seal['continuation_permutation_seed']==2026103002
permutation=np.random.default_rng(2026103002).permutation(256)
verified=[]
for i in range(8):
    indices=permutation[i*32:(i+1)*32]
    rows=[selected[2112+j] for j in indices]
    digest=array_sha(np.stack([x for x,_ in rows]))
    target=seal['targets'][str(i)]
    assert digest==target['array_sha256']
    assert list(indices)==target['permutation_positions']
    assert [d for _,d in rows]==target['per_sequence_token_sha256']
    verified.append(dict(index=i,array_sha256=digest))
if args.source_tokens:
    with args.source_tokens.open('xb') as tokens_file:
        np.save(tokens_file,source_array,allow_pickle=False)
with args.output.open('x') as f:
    json.dump(dict(source_sha256=source,targets=verified,disjoint=True,
                   shard_sha256=seal['shard_sha256'],tokenizer_sha256=file_sha(args.tokenizer)),f,indent=2)
