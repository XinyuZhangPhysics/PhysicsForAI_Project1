# Transfer

Reconstruct projected growth, norm, cosine, orthogonal component and separation from archived response invariants. The eight target batches are scored at both offsets.

Run the root verification command to collect the results.

The sample identity check uses the first training shard from `DKYoon/SlimPajama-6B`, revision `b5f90f419b7489cdba26fdbc8c022fcb5562f968`, and the tokenizer from `HuggingFaceTB/SmolLM2-135M`, revision `28e66ca6931668447a3bac213f23d990ad3b0e2b`. It checks the first 32 selected sequences, the first 2,112 unique eligible sequences and all eight disjoint batches obtained from the subsequent 256 sequences. Token IDs are held in memory. The output contains digests.

```sh
python experiments/smollm2/transfer/src/rebuild_banks.py \
  --shard /path/to/train-00000-of-00048-ab2b35705f029d94.parquet \
  --tokenizer /path/to/tokenizer.json --output /path/to/new/digests.json
```

This identity check additionally needs Transformers and PyArrow. It is independent of the one-step numerical replay.
