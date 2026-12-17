# Developer tools

Run the examples from the repository root with the project Python environment.
The command names are unchanged. Native benchmark and diagnostic harnesses
live beside their Python drivers.

| Directory | Filename | Use it to |
|---|---|---|
| [benchmarks](benchmarks/) | `bench_*` | Measure Inkling and Qwen4 throughput or compare SSD prefetch policies |
| [checks](checks/) | `check_*` | Validate split readiness, SSD memory use and frozen-query replay reports |
| [diagnostics](diagnostics/) | `diag_*` | Capture Qwen4 logits and replay attention, router and layer computations |
| [evaluation](evaluation/) | `eval_*` | Compare logits, KV accuracy and block verification quality |
| [exporters](exporters/) | `export_*` | Export DSpark assets and generate Qwen4 Metal projection sources |

## Find a command

```sh
python tools/benchmarks/bench_qwen4_standalone.py --help
python tools/checks/check_ssd_feature_memory_fit.py --help
python tools/diagnostics/diag_qwen4_replay.py --help
python tools/evaluation/eval_standalone_logits.py --help
python tools/exporters/export_qwen4_project.py --help
```

Use package imports in Python, for example
`from tools.exporters.export_qwen4_project import project_source`.
See [validation](../docs/validation.md) for benchmark prerequisites,
[Qwen4 bring-up](../docs/qwen4-native-bringup.md) for parity procedures
and [tests](../tests/README.md) for regression checks.
