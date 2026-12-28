# Collective Modes of Expert Differentiation in Mixture-of-Experts Models

## Reproducing the paper

Use Python 3.12 and run these commands inside `supplement/` with a fresh output directory.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 matplotlib==3.10.8
.venv/bin/python -B verify.py ../results --plots
```

The verifier checks the SHA-256 manifests, runs operator self-tests and compares 75 numerical diagnostics with their reference values. It writes Figures 1–7 as PDFs and Table II as `table_II.csv`. Table I summarizes the theoretical diagnostics. The calculations use archived measurements and analytic expressions. No network access, model weights or corpus files are needed after installation. Omit `--plots` for a NumPy-only replay or use `python verify.py --inputs-only` to check the files alone.

See [the output guide](replay/README.md) and [measurement protocols](replay/PROTOCOLS.md). The [project repository](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1) provides model acquisition code.

## Acquiring transfer and angular measurements

Use a separate CPU environment. The recorded Apple Silicon run used Python 3.12.13, numpy 2.5.3, torch 2.14.0, transformers 5.17.0, pyarrow 25.0.1 and safetensors 0.8.0. The transfer program checks its runtime against transfer/data/protocol.json. Set absolute paths to local assets before running. The scripts do not download assets.

* PFAI_SMOLLM2_DIR points to HuggingFaceTB/SmolLM2-135M at 28e66ca6931668447a3bac213f23d990ad3b0e2b. Include the files listed in transfer/data/assets.json, including metadata.
* PFAI_SLIMPAJAMA_DIR points to DKYoon/SlimPajama-6B at b5f90f419b7489cdba26fdbc8c022fcb5562f968, above data/train-00000-*.parquet. The first shard and rebuilt batches are checked by digest.
* PFAI_STATES points to three external balanced solutions listed in angular/state_digests.txt. Each contains X, u, gradient_scaled and losses. These files are absent from this directory. To generate them and the signed spectrum from the pinned model and corpus, follow [the split procedure](REBUILD.md). The offline replay and transfer acquisition are independent of them.
* SMOL_SPECTRUM optionally points to the original signed spectrum specified in angular/data/bindings.json. The reference run used this file. Without it, amplitudes use archived projections and the signed microscopic contraction is not independently recomputed.

~~~sh
bash acquire.sh
python compare.py angular/output transfer/output
~~~

For transfer only, with the first two variables set, run the following in a fresh copy.

~~~sh
bash acquire.sh --transfer-only
~~~

The transfer code builds the shared 32 by 256 source batch and eight disjoint targets. Features use CPU float32, contractions use float64. The source direction is checked by the two singular-equation residuals and direct diagonalization of the Gram matrix. The angular code reuses the source tokens, changes the layer-20 output and evaluates the downstream loss in float64 for both signs, both groups and five steps at each of three splits. No state is refitted. Inspect both output/audit.json files even if a check fails. Keep local caches, outputs and external inputs out of version control.

compare.py tests exact identity of 960 angular rows and 12 transfer arrays against the frozen replay. Floating-point differences or arbitrary singular vector signs can break identity even when the scientific diagnostics agree. Report differences separately from the numerical audits. Neither replay nor reacquisition tests independent samples.
