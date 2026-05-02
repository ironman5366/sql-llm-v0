# Training Benchmark Harness

This repo now includes a training-only benchmark harness at [bench_training.py](/kreka/research/willy/side/sql-llm/bench_training.py).

Measured results and optimization notes now live in [training_optimization_report.md](/kreka/research/willy/side/sql-llm/docs/training_optimization_report.md).

It isolates the core throughput path:

`olympic rows -> format_training_data() -> finetune()`

It does not involve:

- DuckDB
- the FastAPI server
- replay of existing knowledge
- vLLM save/reload after commit
- validation generation, unless you add that separately

## Why

The Olympic `COMMIT` path mixes together several costs:

- data replay and merge
- training-data synthesis
- the actual training loop
- saving weights
- reloading vLLM

That makes it hard to improve MFU. The benchmark harness strips this down so utilization and throughput changes are attributable to the training loop itself.

## Baseline usage

Run one epoch on the first Olympic tranche equivalent:

```bash
uv run python bench_training.py --rows 1000 --epochs 1
```

Try a larger token budget:

```bash
uv run python bench_training.py --rows 1000 --epochs 1 --max-batch-tokens 32768
```

Disable gradient checkpointing:

```bash
uv run python bench_training.py --rows 1000 --epochs 1 --max-batch-tokens 32768 --grad-checkpointing 0
```

Run the preset sweep:

```bash
uv run python bench_training.py sweep --rows 1000 --epochs 1
```

Results are written to `analysis/training_bench/`.

## What it records

Each run records:

- row count
- epoch count
- `MAX_BATCH_TOKENS`
- gradient checkpointing on/off
- formatting time
- model load time
- training wall time
- peak VRAM
- training example count
- sequence-length stats
- answer-token stats

The core `finetune()` function still prints its own throughput report:

- tokens/sec
- TFLOPS/sec
- MFU estimate
- GPU utilization / power / memory

## Initial sweep plan

The default sweep runs:

- `max_batch_tokens=8192`, checkpointing on
- `max_batch_tokens=16384`, checkpointing on
- `max_batch_tokens=32768`, checkpointing on
- `max_batch_tokens=16384`, checkpointing off
- `max_batch_tokens=32768`, checkpointing off

This is meant to answer two immediate questions:

1. Is the current token budget simply too small for an H100 80GB?
2. Is gradient checkpointing trading away too much throughput for memory we do not need in the training-only case?

## Notes

- `method.py` now reads `ENABLE_GRADIENT_CHECKPOINTING` from the environment, defaulting to enabled.
- The harness samples from the same 10K fast-mode Olympic pool by default, then shuffles with a fixed seed and takes the requested row count.
- For clean comparisons, keep the same `--rows`, `--epochs`, and `--seed` across runs.
