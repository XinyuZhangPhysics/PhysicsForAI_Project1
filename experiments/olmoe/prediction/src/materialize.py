"""Build the exact selected OLMoE sequences from user-supplied pinned shards."""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--shards',required=True,type=Path)
parser.add_argument('--prefixes',action='store_true',
                    help='Read compressed shard prefixes and verify the selected records instead of full-shard hashes')
parser.add_argument('--tokenizer',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
experiment=Path(__file__).resolve().parents[1]
data=experiment/'data'
binding=json.loads((experiment/'config/input_bindings.json').read_text())
for name,digest in binding['tokenizer']['expected_sha256'].items():
    with (args.tokenizer/name).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
tokenizer=AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True,
                                        trust_remote_code=False)
with (data/'document_selectors.tsv').open() as file:
    selectors=list(csv.DictReader(file,delimiter='\t'))
shards=collections.defaultdict(dict)
for n,row in enumerate(selectors):
    shards[row['source_shard']][int(row['record_line_zero_based'])]=(n,row)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def seq_sha(tokens):
    return sha(json.dumps(tokens,separators=(',',':')).encode())
def records_at(lines, selection):
    found={}
    last=max(selection)
    for i,line in enumerate(lines):
        if i in selection:
            found[i]=line
        if i==last:
            break
    return found

reconstructed={}
for shard, selection in shards.items():
    path=args.shards/shard
    if not args.prefixes:
        with path.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
            assert all(row['source_sha256']==digest for _,row in selection.values()), shard
    if path.suffix=='.zst':
        try:
            from compression import zstd
        except ImportError:
            import zstandard
            with path.open('rb') as stream, zstandard.ZstdDecompressor().stream_reader(stream) as decode:
                with io.BufferedReader(decode) as lines:
                    records=records_at(lines,selection)
        else:
            with zstd.open(path,'rb') as lines:
                records=records_at(lines,selection)
    else:
        with gzip.open(path,'rb') as lines:
            records=records_at(lines,selection)
    assert records.keys()==selection.keys()
    for i,raw in records.items():
        n,row=selection[i]
        text=json.loads(raw)['text']
        assert sha(text.encode())==row['raw_text_sha256'], row['document_id']
        text=unicodedata.normalize('NFC',text.replace('\r\n','\n').replace('\r','\n'))
        assert sha(text.encode())==row['normalized_text_sha256'], row['document_id']
        tokens=tokenizer(text,add_special_tokens=False)['input_ids']
        offset=int(row['token_offset'])
        window=tokens[offset:offset+int(row['token_count'])]
        assert len(tokens)==int(row['source_token_count']), row['document_id']
        assert seq_sha(window)==row['token_array_sha256'], row['document_id']
        assert seq_sha(window[:96])==row['token96_sha256'], row['document_id']
        reconstructed[n]=dict(domain=row['domain'],document_id=row['document_id'],
                              role=row['role'],token_ids=window)
assert len(reconstructed)==448
with args.output.open('x') as out:
    for n in range(448):
        out.write(json.dumps(reconstructed[n],separators=(',',':'))+'\n')
