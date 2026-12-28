# Collective Modes of Expert Differentiation in Mixture-of-Experts Models

Code and numerical data for Paper I. The [numerical supplement](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/releases/tag/v1.1.0) and the scripts here reproduce Figures 1–7 and Table II. Table I summarizes the theoretical diagnostics.

## Reproduce the paper

From the repository root, use Python 3.12 and fresh output directories. The packaging script downloads [PaperI_Reproducibility.zip](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/releases/download/v1.1.0/PaperI_Reproducibility.zip), checks the archive digest and verifies each input against the paper manifest. For offline use, pass `--archive /path/to/PaperI_Reproducibility.zip` to `paper/package.py` with the ZIP from the release assets.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 matplotlib==3.10.8
.venv/bin/python -B paper/package.py
.venv/bin/python -B supplement/verify.py results --plots
```

The output includes seven figure PDFs, `table_II.csv`, rate fits, stability limits, and `check.log` with 75 diagnostics. See the [output guide](paper/replay/README.md) and [numerical protocols](paper/replay/PROTOCOLS.md) for the connection to the paper. Replay requires no pretrained weights or corpus files.

## Experiment families and model acquisition

The repository also supports separate checks of twelve experiment families. Use Python 3.12 with `requirements-lock.txt` for these checks. The repository alone contains the inputs for Figures 1, 2, 3 and 6. The complete replay above uses the measured angular responses, spectral blocks and cross-batch Gram matrices from the release.

The per-family notes describe input provenance and acquisition commands. Model weights, token arrays and source corpora are external inputs. For the transfer and angular measurements see the [acquisition instructions](paper/README.md) and [split solver](paper/REBUILD.md).

The acquisition dispatcher keeps separate results by evidence mode.

```sh
python verify.py --output results
python reproduce.py --experiment all --mode archive --output results
python reproduce.py --experiment all --output results
```

`verify.py` writes into `results/verification` and generates Figures 1, 2, 3 and 6. The dispatcher writes into `results/reproduction`. An individual family can be selected with `--experiment`. To acquire one component of prediction, use `--experiment prediction --prediction-part` with `primary`, `bases`, `partitions`, or `fixed`. The four alternate bases include their small, hash-pinned float64 matrices. The seeded QR construction also checks their float32 controls. Repeating a command verifies prior result hashes, source and environment identity, and input hashes before reusing a completed stage. A failed or incomplete stage gets a new attempt directory. The command reports partial or failed stages with a nonzero exit status. Use `--no-resume` to explicitly repeat a finished stage.

`--mode operator` is for the figures or arguments whose inputs are matrices or sufficient statistics. Cases that also require measured states use archive mode. Model mode records the acquisition boundary. Prediction captures the primary partition, four alternate expert-index bases and four alternate document partitions. It also records the original primary check separately from the resampling measurements. The transport collector integrates both sets of signed six-step trajectories before auditing the moving-reference contraction.

## Model input paths

Install the pinned dependencies in separate environments for the two models. The tested OLMoE evaluator uses PyTorch with Python 3.14 on Apple Silicon MPS. The tested SmolLM2 evaluator uses CPU and Python 3.12. Set `--olmoe-python` and `--smollm2-python` to those environments if they differ from the interpreter used for the dispatcher. The full software versions are recorded in each result.

- For OLMoE, provide `--olmoe-model`, and either `--olmoe-shards` with `--olmoe-tokenizer` or a previously generated `--olmoe-bank`. The selector verifies the ordered 448 rows and both token-window digests. `--feature-cache` can refer to a previously generated feature cache with matching verified bytes. An empty output cache triggers a model capture and binds its features to the model and selected bank. To read compressed shard prefixes, add `--olmoe-prefixes`. The materializer then checks the raw and normalized text for every selected record and both token-window hashes. Full-shard mode also checks each complete compressed file.
- For SmolLM2, provide `--smollm2-model` and `--slimpajama`. Split and rate acquisition regenerate the leading spectrum from the source batch if `--smollm2-spectrum` is absent. A supplied or generated spectrum must match the frozen digest. The source batch is rebuilt from the corpus unless an exact `--smollm2-source` artifact is supplied.
- The doubling collector regenerates the exact operator and runs the 31-state static scan before the 240 updates. To reuse the frozen assets, provide `--doubling-operator` and the pair `--doubling-qa` and `--doubling-seal`. The digests are in `src/acquisition/doubling/bindings.json`. The static scan, rate grid and basis resampling can each take tens of minutes or longer. Set `--rate-workers` to partition independent rate cells across CPU processes. Completed groups are hash-checked before reuse.
- `--inputs-only` checks the complete local asset binding for the split, rate or doubling family without running its updates. Those receipts have the explicit `inputs_verified` status.

The dispatcher verifies feature and asset bytes before loading. It never fetches model files during an acquisition. Use the publisher directories and revisions in the existing data bindings to fetch model weights and raw shards separately.

For the short acquisition command, copy `reproduction.example.toml` to
`reproduction.toml` and configure the required input paths. Use `--config` or
`PAPER1_CONFIG` to select another configuration. Paths specified on the command
line take precedence.

## Model numerical checks

The offline verifier retains the frozen archive comparisons. In model mode the
coupling and prediction collectors record that comparison independently and apply
a model arithmetic check. The included budget was calibrated from the actual
unreduced expert-gradient terms on the stated MPS software stack. Four native
reduction orders were compared with a CPU float64 sum and the deterministic
reduction. The model check propagates the budget through the Hessian whitening
and prediction residuals and verifies the reported precision and ordering.

Model arithmetic acceptance is calibrated for the runtime in
`src/acquisition/olmoe/common/model_gate.json`. The per-run report records the
scope, budget digest and numerical results.

Run the calibration independently with `--experiment prediction --prediction-part
calibration` and a verified feature cache. The collector records the individual
error budgets in `bounds.npz`. Its `Hraw`, `responses` and `z` arrays
supply the inputs to the model arithmetic check.
