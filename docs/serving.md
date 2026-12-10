# Serving

Build the HTTP target as described in the README. Python's launcher validates
the kernel configuration and replaces itself with `native-owned-http`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/readyz` | Readiness |
| GET | `/v1/models` | Model list |
| POST | `/v1/chat/completions` | Chat, optionally streamed via SSE |
| POST | `/v1/token/completions` | Raw token ID generation |

Use `temperature=0`, `top_p=1`, `top_k=0`, and `n=1`. The request's prompt
length plus completion limit minus one must fit the configured capacity.
Chat requires the checkpoint's `tokenizer.json`. Reasoning and tool calls
may appear separately from assistant content. A completion terminating during
reasoning may contain no visible answer.

The listener binds IPv4 loopback only. `NATIVE_HTTP_API_KEY` optionally
requires bearer authentication; `NATIVE_HTTP_GENERATION_TIMEOUT` sets a
cooperative timeout in seconds. This is a local research server.

## Experimental SSD capacity

```sh
mkdir -p results/ssd
export NATIVE_SSD_DIR="$PWD/results/ssd"
export NATIVE_SSD_SINK_TOKENS=32
export NATIVE_SSD_RECENT_PAGES=1024
export NATIVE_SSD_READ_WORKERS=4
export NATIVE_SSD_RESIDENT_RECENT=1
caffeinate -i python launch_native_http.py --build-dir build \
    --checkpoint "$CHECKPOINT" --kernel-config native_kernel_ssd_config.json \
    --context 12800
```

Each recent page holds eight tokens. This setting retains 8192 recent tokens
plus sink tokens. Context capacity affects reserved memory, including the
sliding slots, irrespective of prompt length. SSD storage does not eliminate
all GPU memory consumption. The 12800-token setting is experimental; quality
at its full capacity has not been established. Start with dense 4096 on
unfamiliar hardware and inspect startup memory reporting.
