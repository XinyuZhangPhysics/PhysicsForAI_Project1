# Prediction

Use 24 signed states and measured response vectors at the central amplitude, plus sufficient statistics for four alternate bases and four document partitions. The fixed-support probe comparison is computed separately.

Run the root verification command to collect the results.

The frozen selector table provides the seven shard paths, original line indices, offsets, full and truncated token digests, and source or held-out assignment. `config/input_bindings.json` pins the repositories and revisions. The materializer takes the downloaded dataset tree and tokenizer as local inputs. It verifies full shard and token hashes and writes token IDs only to the requested local output.

```sh
python experiments/olmoe/prediction/src/materialize.py \
  --shards /path/to/pinned/dataset --tokenizer /path/to/pinned/tokenizer \
  --output /path/to/new/bank.jsonl
```

The materializer requires Transformers and Zstandard. The recorded bank has passed independent digest and assignment comparison. All 448 selected records were independently read from bounded ranges of the pinned upstream shards. Both the full token windows and the 96-token inputs matched their recorded digests. Integration with a standalone model evaluator remains pending.
