# From the v1 split solver to angular measurements

Use the CPU acquisition environment and the two model and corpus paths in README.md. Start in a clean copy of the supplement. Set V1 to the absolute path of a clean checkout of [the fixed commit](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/tree/624cd67d0d01d0dd300f3810c31a6fb3001f9b75). Set WORK to an existing empty absolute directory outside both source trees. No author-supplied solution, token array or spectrum is required by this route.

~~~bash
set -euo pipefail
: "${V1:?}" "${WORK:?}" "${PFAI_SMOLLM2_DIR:?}" "${PFAI_SLIMPAJAMA_DIR:?}"
test "$(git -C "$V1" rev-parse HEAD)" = 624cd67d0d01d0dd300f3810c31a6fb3001f9b75
test -z "$(git -C "$V1" status --porcelain)"
python verify.py --inputs-only
unset SMOL_SPECTRUM PFAI_STATES PYTHONOPTIMIZE
python -B "$V1/reproduce.py" --experiment split --mode model \
  --smollm2-python "$(python -c 'import sys;print(sys.executable)')" \
  --smollm2-model "$PFAI_SMOLLM2_DIR" --slimpajama "$PFAI_SLIMPAJAMA_DIR" \
  --output "$WORK/v1"
python -B import_split.py "$WORK/v1" "$WORK/states"
export PFAI_STATES="$WORK/states"
export SMOL_SPECTRUM="$WORK/v1/reproduction/model/inputs/smollm2_operator/leading_spectrum.npz"
test -s "$SMOL_SPECTRUM"
bash acquire.sh
python compare.py angular/output transfer/output
~~~

The v1 dispatcher rebuilds the source and spectrum before solving the balanced branch. The importer follows the successful attempt named in reproduction/model/split/state.json. It verifies the spectrum receipt, checks each data/eXX/balanced.npz against both the receipt and the frozen digest, and runs the original stationary checks before installing copies. It does not refit, reorient or reserialize the arrays. For a prior successful model run, use its output root and the actual spectrum path if a custom cache or supplied spectrum was used. Input-only receipts do not qualify.

The file checks require byte identity. A different numerical backend, sign convention or archive encoding may prevent an exact match. Preserve mismatches and inspect both audits. Do not replace the frozen digests. A matching receipt alone does not establish that the solver was rerun independently. The offline replay remains available separately.
