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
if [[ -n "${CAPTURE_FROM:-}" ]]; then
  "$PYTHON" -B - "$CAPTURE_FROM" "${NEAR:-1}" "${TOKENS:-14}" <<'PYVERIFY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
doc = json.loads((root / "traces/traces.json").read_bytes())
if not json.loads((root / "traces.guard.json").read_bytes())["completed"]:
    raise SystemExit("Incomplete capture")
if (doc.get("near", 1), doc["tokens"]) != tuple(map(int, sys.argv[2:])):
    raise SystemExit("Capture width or length mismatch")
PYVERIFY
  cp -R "$CAPTURE_FROM/traces" "$CAPTURE_FROM/traces.guard.json" "$WORK/"
else
  "$PYTHON" -B "$P/prefix_data.py" "${common[@]}" \
    --train "${TRAIN:-$P/examples/train.jsonl}" --valid "${VALID:-$P/examples/valid.jsonl}" \
    --near "${NEAR:-1}" --tokens "${TOKENS:-14}" --out "$WORK/traces"
fi
train=(--traces "$WORK/traces" --width "${WIDTH:-128}" --depth "${DEPTH:-2}" \
  --batch "${BATCH:-2}" --slots "${SLOTS:-3}" --denoise "${DENOISE:-2}" \
  --steps "${STEPS:-24}" --every "${EVERY:-6}" --bits "${BITS:-6}" \
  --seed "${SEED:-1234}" --lr "${LR:-0.001}")
if [[ "${RESIDUAL:-0}" == 1 ]]; then train+=(--residual); fi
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
