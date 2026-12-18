#!/bin/bash
# Apple Silicon recipe. Keep each training run outside the checkout.
set -euo pipefail
: "${RUNTIME:?Set RUNTIME to the pinned LookAtMyQuant source tree}"
: "${QWEN:?Set QWEN to the split 10.6 GB model directory}"
: "${MTP:?Set MTP to the matching packed qwen4-mtp-1 directory}"
: "${WORK:?Set WORK to a fresh output directory}"
P=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
mkdir "$WORK"
common=(--runtime "$RUNTIME" --target "$QWEN" --mtp "$MTP")
"$PYTHON" -B "$P/prefix_data.py" "${common[@]}" \
  --train "${TRAIN:-$P/examples/train.jsonl}" --valid "${VALID:-$P/examples/valid.jsonl}" \
  --near "${NEAR:-1}" --tokens "${TOKENS:-14}" --out "$WORK/traces"
train=(--traces "$WORK/traces" --width "${WIDTH:-128}" --depth "${DEPTH:-2}" \
  --batch "${BATCH:-2}" --slots "${SLOTS:-3}" --denoise "${DENOISE:-2}" \
  --steps "${STEPS:-24}" --every "${EVERY:-6}" --bits "${BITS:-6}" \
  --seed "${SEED:-1234}" --lr "${LR:-0.001}")
"$PYTHON" -B "$P/prefix_train.py" "${common[@]}" "${train[@]}" --out "$WORK/run"
repeat=()
if [[ "${REPEAT:-1}" == 1 ]]; then
  "$PYTHON" -B "$P/prefix_train.py" "${common[@]}" "${train[@]}" --out "$WORK/repeat"
  repeat=(--repeat "$WORK/repeat")
fi
"$PYTHON" -B "$P/prefix_bundle.py" --mtp "$MTP" --run "$WORK/run" \
  "${repeat[@]}" --out "$WORK/checkpoint"
"$PYTHON" -B "$P/prefix_eval.py" --runtime "$RUNTIME" --target "$QWEN" \
  --mtp "$WORK/checkpoint/mtp" --packed "$WORK/checkpoint/diffusion" \
  --traces "$WORK/traces" --test "${TEST:-$P/examples/test.jsonl}" \
  --tokens "${TOKENS:-14}" --out "$WORK/test.json"
