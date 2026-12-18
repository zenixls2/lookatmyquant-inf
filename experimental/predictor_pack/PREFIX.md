# Train a Qwen4 MTP and diffusion checkpoint on Apple Silicon

This experiment freezes the Qwen4-35B-A3B split LookAtMyQuant target and
its existing one-layer MTP. A new, small bidirectional Transformer learns
to denoise the next few final-mixer vectors together. Only the extension
gets optimizer updates. The pilot is a training fixture. Keep the existing
MTP for inference until a separate evaluation demonstrates a gain.

## Reproduce the pilot

Use macOS arm64, AC power, Xcode command line tools, Git and Python
3.12.11. Start at the inference checkout. Keep weights, prompts, traces
and generated artifacts outside Git. The run is local after setup.

```bash
P="$PWD/experimental/predictor_pack"
python3.12 -m venv "$HOME/.venvs/qwen-prefix"
export PYTHON="$HOME/.venvs/qwen-prefix/bin/python"
"$PYTHON" -m pip install -r "$P/requirements-prefix.txt"
export RUNTIME="$HOME/src/lamq-prefix-runtime"
git clone https://github.com/ShinMegamiBoson/lookatmyquant.git "$RUNTIME"
git -C "$RUNTIME" checkout --detach 064fb7f3f8c4b692e6174ed8834ba1cc666852b9
export QWEN="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
export MTP="$HOME/models/qwen4-mtp"
export WORK="$HOME/qwen-prefix-pilot"
bash "$P/train_prefix.sh"
```

Set QWEN and MTP to local copies of the [split target](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/tree/ce78139216fcda3969520ac059ec0f1364ce27b1)
and [packed MTP](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp/tree/7cf7f0d15112f5cad4490372b5d62bc2093420af).
The target includes the cold experts and PLE files. The training
scripts check the runtime revision and hash local weights. The GPU
guard serializes jobs and records memory use. Use a fresh WORK directory
with an existing parent. Keep other Qwen4 jobs off the GPU.

On macOS, the bundler uses `cp -c` for large frozen MTP weights. On
APFS, repeated checkpoints can share those disk blocks until a write.
Each bundle remains self-contained even if the original is removed.
Allow space for a full copy when saving across volumes.

The default run captures five greedy trajectories, trains twice on the
same traces and checks exact equality of the packed payload, manifest
and training report. It then tests the assembled checkpoint on three
new prompts. Use REPEAT=0 for one training pass. Save the runtime commit,
environment, input JSONL, traces.json, training.json, guard reports and
test.json alongside the checkpoint. Hardware and software changes can
affect reductions, token ties and bitwise reproducibility.

To compare two MTP tokens followed by two diffusion tokens against
the default one plus three, run the following after the default recipe.
Both runs use four proposal positions. The comparison checks target
trajectories, first MTP decisions, test prompt hashes and per-prompt
MTP controls. Each recipe trains on its own eligible windows.

```bash
TWO="$WORK-two"
NEAR=2 SLOTS=2 WORK="$TWO" bash "$P/train_prefix.sh"
"$PYTHON" -B "$P/compare_prefix.py" "$WORK" "$TWO"
```

## What the model sees

For an anchor token at position i the conditioning vector contains
four 2,048-channel features. They are the target final-mixer state at
i−1, the anchor embedding, MTP's mixed prediction and the embedding
of MTP's greedy token at i+1. MTP uses its causal history. The future
target states are labels only. A three-slot extension predicts states
at i+1 through i+3. The shared frozen vocabulary head turns these into
proposals at i+2 through i+4. A rejected MTP token invalidates all
three. Training skips such windows. Evaluation counts them as zero.

With NEAR=2 the second MTP step consumes the first guess and the
draft's own residual. It supplies the last two features in place of the
first step's mixed prediction and token embedding. The draft cache rolls
back to the real anchor before advancing. Both guesses must be correct
for the window to enter training. The two labels are states at i+2 and
i+3 for proposals at i+3 and i+4. Evaluation still includes failed
prefixes and credits only consecutive matches before the first error.

The forward diffusion process mixes a clean vector with Gaussian
noise using square-root signal and noise weights. Half the default
batch starts at pure noise. The rest uses random signal levels.
The denoiser predicts clean states. MLX differentiates through the frozen
quantized 248,320-token output head. The objective combines position-
weighted token cross entropy, hidden-state MSE and a reward for the
product of correct-token probabilities up through each position. That
product is a surrogate. Actual acceptance requires consecutive greedy
matches. DDIM sampling starts from seeded noise without target labels.

The evaluation script generates the reference with stock routing and
BF16 KV, one greedy target step at a time. It compares equally long
chains at every eligible anchor and discards each speculative MTP cache
suffix. Replay consumes the matching prefix plus the target's correction
or bonus. Overlapping windows are correlated. This measures acceptance
potential, not production throughput. The script does not schedule GPU
overlap or implement a production verifier.

## Train on a corpus

To prepare balanced splits on CPU, put one UTF-8 document per .txt file
under each domain directory, for example corpus/code and corpus/prose.
Use a fresh output directory outside the corpus. The following example
selects 24 training, six validation and six test documents per domain.

```bash
DATA="$HOME/qwen-prefix-data"
"$PYTHON" -B "$P/prepare_prompts.py" --target "$QWEN" --corpus "$HOME/corpus" \
  --out "$DATA" --counts 24 6 6 --seed 1234
export TRAIN="$DATA/train.jsonl" VALID="$DATA/valid.jsonl" TEST="$DATA/test.jsonl"
```

The seed and document contents determine the ordering within each domain.
Each selected document contributes one opening of up to 2048 characters.
The script checks for duplicate 128-token openings and normalized text
collisions across all splits. Remove boilerplate and near duplicates
before splitting. Keep the input snapshot fixed when comparing models.
Adding documents can move old test examples into training. Save splits.json
and the three files privately. They contain source text and hashes.

Alternatively, use three separate UTF-8 JSONL files with one nonempty prompt per line,
for example `{"prompt":"Write a function that merges two sorted lists."}`.
Split by document before extracting prompts. Exact duplicates after
truncation are rejected. Remove near duplicates separately. Include
different domains and languages, long identifiers and unfamiliar text.
Default truncation is 128 prompt tokens. Generation uses a fixed token
budget, including any special tokens. Start with bounded shards because
the trainer currently materializes all windows in host memory.

```bash
# Set TRAIN, VALID and TEST to the three files before running.
export WORK="$HOME/qwen-prefix-run-02"
TOKENS=32 STEPS=1000 EVERY=100 WIDTH=256 DEPTH=3 BATCH=2 \
  SLOTS=3 DENOISE=2 BITS=6 SEED=1234 LR=0.0003 REPEAT=0 bash "$P/train_prefix.sh"
```

This is an example configuration. Adjust batch size for memory. Choose
1–7 suffix slots, widths 64/128/256/512 and LM4/5/6/8 weights. Keep
the final test split untouched during tuning. Validation selects the
most extra consecutive matches, breaking ties by lower suffix cross
entropy. Step zero is eligible. Inspect best_step before treating the
result as trained. The FP32 best.safetensors stores the extension only.
Runs restart from the seed without optimizer resume.

For a newly trained **base MTP**, use [the native MTP training recipe](README.md#train-from-random-initialization)
first and set MTP to its mtp-lamq directory. Regenerate all traces for
the new base. A random or weak base can leave no correct windows.
The pilot uses the published base because it already predicts useful
first tokens.

## Checkpoint contract

The local bundle is versioned `lamq2-experimental-qwen4-prefix-v1`.
This is a project-specific experimental layout. Compatibility with
external LAMQ2 readers is unverified. The original qwen4-mtp-1 directory
is copied intact for native use. The target stays external.

- checkpoint/bundle.json inventories all component hashes.
- checkpoint/mtp/ contains the frozen packed near-term model.
- checkpoint/diffusion/ contains the extension SafeTensors, quantization
  metadata, architecture and exact target and MTP fingerprints.
- checkpoint/training.json contains the seed, parameter count, loss
  and exact prefix metrics before and after quantization.

The C++ encoder rotates and packs each large matrix with the target's
Lloyd–Max table. Position and time matrices stay BF16. The independent
NumPy reader unpacks symbols, reverses the rotation and checks the
decoded weights against the selected checkpoint. MLX evaluation expands
the extension into floating point. The native decoder cannot yet consume
the diffusion extension directly.

## Pilot evidence and audits

Run these checks after the recipe completes. The first one hashes the
bundle and all captured traces, validates the guard reports and checks
that repeated runs used the same selected weights and training metrics.

```bash
"$PYTHON" -B "$P/check_prefix.py" "$WORK"
"$PYTHON" -B -m unittest discover -s "$P" -p test_prefix.py
```

The local M3 pilot used 1,966,720 trainable parameters, width 128,
two layers, two DDIM passes, three suffix slots and LM6. Three training
prompts provided 29 usable windows. Two validation prompts provided
20 overlapping windows. Step 18 of 24 was selected with 19 correct MTP
first tokens and two additional correct suffix tokens. Packing preserved
those counts. The extension SafeTensors SHA-256 was
`3e3b0571d85835cffc1d5eaf70afff297eb54afbad921c36798d068ab0e7be9e`.

The three separate test prompts each yielded nine comparable starts.
The table counts windows matching at least the indicated prefix length.
All arms have the same initial MTP token and four draft slots.

| Arm | ≥1 | ≥2 | ≥3 | ≥4 | Mean accepted prefix |
|---|---:|---:|---:|---:|---:|
| Repeated MTP | 25 | 23 | 22 | 19 | 3.296 |
| One MTP + three diffusion | 25 | 1 | 0 | 0 | 0.963 |
| Two MTP + two diffusion | 25 | 23 | 3 | 0 | 1.889 |

The two-token run used 25 eligible training windows and 1,966,592
trainable parameters. Step 12 of 24 added three validation matches
across 16 correct two-token prefixes, unchanged after packing. Two
runs produced the same LM6 extension SHA-256
`a326919438bd03ce2d5fc60fa6f25aa9727cd6269a971cd570f5cc0c0bbbfdf9`.

On the test prompts, keeping the second MTP prediction accounts for
most of the improvement. Of 23 correct pairs, diffusion added a third
token three times and never added a fourth. Continuing MTP added 22
third tokens and 19 fourth tokens. These overlapping windows on three
prompts are a pilot. The same test prompts were reused for the comparison.

## Residual diffusion experiment

Set RESIDUAL=1 to fit two scalar coefficients per suffix position by
least squares on eligible training windows. Each pair combines the prior
target state and the last MTP mixed prediction. The denoiser operates
on the difference between the future target state and this estimate.
Add the estimate once at the end of DDIM, before projecting through the
shared vocabulary head. Loaders must honor the manifest's config.residual
field. Earlier evaluators ignore it and cannot evaluate this variant.

Reuse the two-token capture above to keep trajectories identical.
CAPTURE_FROM copies traces and the original guard report. TRAIN and
VALID have no effect in this mode. The trainer checks the trace hashes
and model identity. Keep the original TEST file for a paired comparison.

```bash
RES="$TWO-residual"
NEAR=2 SLOTS=2 RESIDUAL=1 CAPTURE_FROM="$TWO" WORK="$RES" bash "$P/train_prefix.sh"
"$PYTHON" -B "$P/compare_prefix.py" "$TWO" "$RES"
```

The fitted estimate reduced hidden-state RMSE from 1.964 for the zero
vector to 1.669 across 16 eligible validation windows. This did not
translate to better prefix acceptance. At LR=0.001 every validation
checkpoint added zero suffix tokens. Cross-entropy broke the tie in
favor of step zero. Both runs exported identical bytes, but the selected
denoiser was still randomly initialized. On the reused test prompts it
added one third token in 23 eligible windows and zero fourth tokens.

A validation-only LR=0.0001 run reduced suffix cross-entropy from 6.826
to 6.080 at step 24 (6.087 after packing). It also added zero validation
tokens. Keep the production MTP path. Before further tuning, increase
the number of distinct training prompts and reserve fresh test prompts.

## Train both stages from scratch

Use the environment, pinned runtime and QWEN above. This path does
not need a trained MTP. It downloads checksum-verified architecture
metadata and quantizer tables for the first stage. Give each domain its
own folder of independent UTF-8 text documents under CORPUS. Use at
least ten tokens per opening. Remove related passages across splits
beforehand. Keep the stock benchmark prompts and quality corpora out
of all three splits. The following small example uses 12 training,
three validation and three test documents per domain.

```bash
export CORPUS="$HOME/qwen-training-docs"
export SPLITS="$HOME/qwen-hybrid-splits"
"$PYTHON" -B "$P/prepare_prompts.py" --corpus "$CORPUS" --target "$QWEN" \
  --counts 12 3 3 --seed 1234 --out "$SPLITS"
recipe=(--target "$QWEN" --runtime "$RUNTIME" --splits "$SPLITS" \
  --near 2 --length 64 --tokens 14 --seed 1234 --mtp-steps 100 --steps 24)
"$PYTHON" -B "$P/train_hybrid.py" "${recipe[@]}" \
  --prepare-only --work "$HOME/qwen-hybrid-plan"
"$PYTHON" -B "$P/train_hybrid.py" "${recipe[@]}" \
  --work "$HOME/qwen-hybrid-run"
```

The CPU preflight snapshots the splits, checks their hashes when a
split manifest exists, checks for duplicate token windows at both
training lengths and writes recipe.json. It needs no GPU or runtime
checkout. The full run checks the pinned MLX runtime before training.
For a preflight with the tiny checked-in fixture use SPLITS=$P/examples.
Allow space for a 1.72 GB BF16 checkpoint, a 374 MB packed MTP,
the bundle, training traces, temporary files and system swap. Use
a separate fresh output directory for every invocation.

1. Train randomly initialized causal MTP weights against frozen stock
   Qwen4 features. Select by validation loss. The packer verifies the
   native RTR3 qwen4-mtp-1 files in base/mtp-lamq. No validation
   improvement stops this stage before export.
2. Freeze that exact pack and regenerate greedy trajectories. Keep
   only windows where MTP matches both near tokens for training the
   two-slot LM6 diffusion extension. Validation retains misses. A weak
   MTP may leave zero eligible training windows. Inspect the capture
   hit counts, improve the base training set or try a separate
   --near 1 experiment with three suffix slots. Keep test data sealed
   until the training decisions are fixed.
3. Train the extension twice on identical traces. Compare the packed
   payload, manifest and report byte for byte. Verify the bundled MTP
   hashes against stage one. Inspect hybrid/test.json for consecutive
   matches against equal-width repeated MTP. Only the frozen Qwen4
   reference determines the correct tokens.

The output is hybrid/checkpoint, an experimental LAMQ2 directory with
a native MTP and a separate MLX diffusion extension. The native worker
can use the MTP portion. Hybrid scheduling still needs native integration
and timed verification. Compare independent full runs by checking
base/mtp/training.json checkpoint_sha256 and the per-file hashes in
hybrid/checkpoint/bundle.json. Only the extension repeats automatically.
The example step counts exercise the workflow. A randomly initialized
859M-parameter MTP can require substantially more training.
