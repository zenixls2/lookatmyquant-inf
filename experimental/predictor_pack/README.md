# Train and pack speculative predictors

See [Qwen4 prefix-aware diffusion training](PREFIX.md) for the Apple Silicon hybrid checkpoint workflow.

## Train from random initialization

Use Apple Silicon, Xcode command line tools, Python 3.12, NumPy,
SafeTensors, tokenizers and the dependencies of the MLX target runtime.
Tests used MLX 0.32.5 and a LookAtMyQuant checkout at
`064fb7f3f8c4b692e6174ed8834ba1cc666852b9`. Set RUNTIME to that
checkout, QWEN to the split Qwen4 35B A3B 10.6 GB LAMQ target and
INK to the 3.9 GB Inkling-2-Mini LAMQ target. Both target folders
need tokenizer.json, config.json and manifest.json. Run on AC.
Use a fresh WORK directory. Supply UTF-8 files containing training
text you have permission to use. Keep evaluation prompts separate.

```sh
P=experimental/predictor_pack
python3 -B "$P/create.py" mtp "$WORK" samples/*.txt \
  --runtime "$RUNTIME" --target "$QWEN" --length 64 --steps 100
for k in dspark dflash2; do
  python3 -B "$P/create.py" "$k" "$WORK" samples/*.txt \
    --runtime "$RUNTIME" --target "$INK" --length 64 --steps 100
done
```

For checkpoint selection add `--validation heldout.txt --validate-every 10`
to each create command. Repeat `--validation` for more files. Keep a
third dataset separate for native tests. The trainer rejects identical
token sequences after truncation. Use separate documents to avoid
partial overlap. It evaluates fixed full windows before training,
at each interval and at the end. It saves the trained checkpoint with
the lowest mean validation loss and refuses to export if none improved
on initialization. Keeping the best weights in memory increases peak
memory. Without validation it saves the final step.

The step count illustrates the command syntax. No convergence claim
is implied. For a smoke test use one file, --length 16 and --steps 4.
Each file supplies one window of 10 to 256 tokens. Text past the
requested token length is truncated. Split longer texts into files
first. Training cycles over files, one example per step. The target
runs once per uncached file. Capture and training run in separate
guarded processes. Use bounded sets of windows since training currently
keeps all captured features in memory. These are local experiments.

Only public architecture JSON files and quantizer tables are downloaded
and checksum checked. No trained predictor is needed. Set --offline
after caching these under WORK/metadata. Original predictor downloads
are a separate workflow in repack_originals.py. Training uses MLX
autodiff. Packing uses the C++ encoder. Each run writes the BF16
checkpoint and training.json to WORK/KIND, and a verified LAMQ pack
to WORK/KIND-lamq. Keep the metadata folder for Inkling restoration.
Use bind_mtp.py with the new MTP pack for an isolated native worker.
Inkling still uses restore.py before native inference.

### What learns

* Qwen4 MTP uses the preceding frozen four-stream residual and the
  new token embedding. The objective combines normalized final-state
  error with a quarter-weighted wide residual error. Attention is
  causal and restarts at each training chunk. The router selects
  eight experts per token. Only the union of selected experts enters
  the gradient graph. Check the candidate update with fresh routes.
  Short dense attention leaves the long-context indexer untrained.
* Inkling captures visits 5, 23, 41 and 48. Each block sees taps
  strictly before the anchor, its embedding and seven mask slots.
  DSpark trains the tap mixture, three layers and teacher-forced
  Markov recurrence. DFlash2 trains five layers, grouped convolution
  and a selector auxiliary loss against the teacher's top 16 scores.
  This auxiliary ranking task approximates the runtime correction.
* Every update uses BF16 SGD with a halved learning rate on a failed
  descent check. The loss is a training objective. Evaluate acceptance,
  quality and latency separately on held-out data before deployment.
  No optimizer resume or large-dataset streaming is implemented.

### Checkpoint selection smoke test

Eight updates on one 16-token passage with a different 16-token
validation passage and seed 1234 selected step eight for all three.
Mean held-out feature objectives fell from 2.4981 to 2.4584 for MTP,
2.2273 to 1.7621 for DSpark and 2.2453 to 1.6326 for DFlash2.
These are small implementation checks. The objective does not measure
token acceptance or target perplexity. The packed eight-step MTP
matched 128 greedy IDs but accepted 0/126 proposals at 9.034 tok/s.
The Inkling eight-step native tests stopped under memory pressure,
including at context 32. Keep the published predictors in production.

### Local smoke test

Four steps each on one 16-token example, seed 1234. The first update
on the same example before and after optimization gave the table below.
Losses across different architectures use different objectives.

| Network | Parameters | First loss | After update | Packed bytes |
|---|---:|---:|---:|---:|
| Qwen4 MTP | 858,624,768 | 2.4909 | 2.4804 | 373,638,054 |
| DSpark | 317,897,872 | 2.2054 | 2.0278 | 318,630,064 |
| DFlash2 | 494,983,424 | 2.2569 | 2.0332 | 496,348,013 |

All 31, 54 and 81 checkpoint tensors respectively matched the expected
names and dimensions. Native Qwen4 tested the packed MTP and accepted
0/126 proposals over 128 outputs. Inkling tested the two BF16 students
over 16 outputs each. Both accepted 0/77. The target verifier preserved
all greedy IDs. The window scheduler subsequently gained full start
offset coverage. These smoke-test models are unsuitable for real
generation. Keep the trained published predictors for normal use.

## Improve the packing of trained originals

Run `python3 -B experimental/predictor_pack/repack_originals.py "$WORK"`
in a separate workspace, or use the manual commands below with
--refine on pack.py. Refinement compares beam widths four and eight
for each RTR3 row and fits a least-squares scale after rounding to FP16.
It keeps the original scale when that lowers reconstruction error.
The higher-precision Inkling preset uses LM8. Use --bits 6 for LM6.

On the published BF16 sources, Qwen4 gate/up and down relative squared
errors fell from 3.4456% and 3.4350% to 2.6344% and 2.6211% at
unchanged size. Stock, code and documentation accepted 84/106,
88/102 and 72/109 in 43, 39 and 55 rounds. All 128 IDs per prompt
matched. Total acceptance stayed at 244/317 compared with the earlier
conversion. The published head reached 242/323. The refined head took
7.526, 6.942 and 8.282 seconds respectively. No consistent speedup.

After restoring LM8 to BF16, DSpark and DFlash2 full relative squared
errors were 0.00416% and 0.00428%, compared with 0.06189% and 0.06414%
at LM6. LM8 adds 79.47 MB and 123.72 MB respectively. The comparison
includes both precision and scale changes. On one repetitive five-token
prompt, all three precisions produced identical acceptance over 128
greedy outputs. DSpark accepted 108/128 and DFlash2 accepted 108/126.
All runs used the BF16 Metal reader after expansion. This test cannot
establish a general improvement in acceptance.

## Manual conversion from trained weights

Use Python 3.11+, NumPy, safetensors, Xcode clang and Accelerate on
Apple Silicon. The MTP worker also needs pkg-config and json-c.
Run from the repository root. Choose new output paths. Keep each
predictor with the target it was trained for. These conversions need
the trained prediction tensors and perform no student training.

## Qwen4 MTP

The downloader requests only the 31 BF16 tensors named mtp.* from
the [original checkpoint index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json).
It verifies each HTTP range and the final extracted digest. An existing
SafeTensors file with those tensors can be used instead. TEMPLATE is
the [published companion](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp/tree/7cf7f0d15112f5cad4490372b5d62bc2093420af)
directory. Only layer_00_meta.json and luts.safetensors are needed.
MODEL is the Qwen4 split target with its tokenizer.

```sh
P=experimental/predictor_pack
python3 -B "$P/fetch_mtp.py" "$WORK/mtp.safetensors"
python3 -B "$P/pack.py" mtp "$WORK/mtp.safetensors" "$WORK/mtp" --tables "$TEMPLATE"
python3 -B "$P/verify.py" "$WORK/mtp.safetensors" "$WORK/mtp" "$WORK/mtp/luts.safetensors"
python3 -B "$P/bind_mtp.py" --weights "$WORK/mtp" --model "$MODEL" --out "$WORK/worker"
```

The C++ encoder applies randomized normalized Hadamard rotation, FP16
row scales, LM8 for nine dense matrices and a four-path beam search
over the 12-bit RTR3 trellis for two banks of 256 experts. Steering
tensors follow the native BF16 and F16 reader layout. The pack uses
the qwen4-mtp-1 tensor layout. Its manifest describes this uncalibrated
conversion. Published calibration statistics do not apply.

The isolated builder generates a C++ reader with exact byte counts and
SHA-256 pins for the new weights. Supply --source to bind a different
compatible worker source directory. Match it to the corresponding
native target library. The stock launcher still checks the published
hashes. The lab's regen_trial.py runs a separately bound Build 66
worker under the native memory guard. The default worker build was
compile-tested. The Build 66 worker was tested end to end.

## Inkling-2-Mini DSpark and DFlash2

Use [DSpark](https://huggingface.co/intuit/Inkling-2-Mini-dspark) with
mtp.safetensors and [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
with model.safetensors. Each source directory needs config.json.
LUTS is a local LAMQ luts.safetensors with the matching Lloyd–Max
levels. The tested file came from the Qwen4 10.6 GB checkpoint.

```sh
P=experimental/predictor_pack
python3 -B "$P/pack.py" dspark "$DSPARK" "$WORK/dspark" --tables "$LUTS" --bits 6
python3 -B "$P/pack.py" dflash2 "$DFLASH" "$WORK/dflash2" --tables "$LUTS" --bits 6
python3 -B "$P/verify.py" "$DSPARK/mtp.safetensors" "$WORK/dspark" "$LUTS"
python3 -B "$P/verify.py" "$DFLASH/model.safetensors" "$WORK/dflash2" "$LUTS"
for k in dspark dflash2; do
  python3 -B "$P/restore.py" "$WORK/$k" "$LUTS" "$WORK/$k-bf16"
done
python3 -B "$P/check_inkling.py" dspark "$DSPARK" "$WORK/dspark-bf16" "$LIBS"
python3 -B "$P/check_inkling.py" dflash2 "$DFLASH" "$WORK/dflash2-bf16" "$LIBS"
python3 -B -m unittest discover -s "$P"
```

The lamq-1 matrix exporter supports LM4, LM5, LM6 and LM8 with
input-only rotations. It retains vectors, small weights and convolution
tensors in BF16. Keep LUTS with the pack. The restore command checks
its digest, reconstructs the original tensor names and rounds to BF16.
Use the resulting directory with the existing Inkling native readers.
LIBS contains libnative_dspark.dylib and libnative_dflash2.dylib.
Expansion restores the full runtime footprint. Direct packed Inkling
inference and a unified LAMQ2 predictor loader are still open.

## Local checks on December 17

| Predictor | Original bytes | Packed bytes excluding report | Check |
|---|---:|---:|---|
| Qwen4 MTP | 1,717,253,272 | 373,638,054 | 84/106 accepted in 43 rounds |
| DSpark | 635,801,416 | 239,163,568 | 54 tensors, 0.06189% relative squared error |
| DFlash2 | 989,975,616 | 372,632,413 | 81 tensors, 0.06414% relative squared error |

The two Inkling checks loaded the expanded weights through native CPU
readers and compared every BF16 value against the original. The errors
are sums of squared differences divided by original squared energy.
They do not measure acceptance, perplexity or speed. The regenerated
Qwen4 worker matched first logits, warm hashes and 128 greedy outputs on
one stock 64-token request. Its 22.117 tok/s and 7.320 s request were
below the Unsloth target. The published head accepted 83/110 in 44
rounds. Across stock, code and documentation prompts, the regenerated head
accepted 244/317 proposals in 137 rounds. The published head accepted
242/323 in 139 rounds. All three greedy outputs matched, but decode
slowed on all three single comparisons. Retain the published head for
performance runs. Full perplexity qualification remains open.
