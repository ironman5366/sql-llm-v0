# Agent Guidelines

## Always use `uv add` for dependencies

When adding Python packages, always use `uv add <package>`, never `uv pip install`.
This ensures dependencies are tracked in pyproject.toml.

## Imports must be top-level

All imports should be at the top of the file, not inside functions or methods. This makes dependencies explicit and avoids repeated import overhead.

## Inference / Server architecture

Two GPUs are used — one dedicated to inference (vLLM), the other to training
(transformers). They never compete for VRAM.

### How to start (vLLM mode, default)

```bash
uv run python llm_server.py            # both GPUs
uv run python llm_server.py --port 8001  # custom port
```

Env vars you can set:

| Var | Default | Meaning |
|-----|---------|---------|
| `INFERENCE_MODE` | `vllm` | `vllm` or `transformers` (legacy single-GPU) |
| `VLLM_GPU` | `0` | Which GPU runs the vLLM engine |
| `TRAIN_GPU` | `1` | Which GPU runs training during COMMIT |
| `TRAIN_BUDGET` | *(none)* | Seconds for training; omit for convergence mode |

### How to start (legacy transformers mode)

```bash
INFERENCE_MODE=transformers uv run python llm_server.py
```

Single GPU, `model.generate()` for inference. No batching. Useful when
only 1 GPU is available or for debugging.

### End-to-end request flow

```
DuckDB extension (C++)
  ↓  HTTP
llm_server.py (FastAPI)
  ├─ READ path (/query, /tables, /schema, /lookup)
  │    → vllm_inference.py → vLLM LLM engine on GPU 0
  │    → continuous batching if concurrent requests arrive
  │
  └─ WRITE path (/insert, /create_table, /commit, /rollback)
       → method.py LLMDatabase (buffers data, trains on GPU 1)
```

### What happens during COMMIT

1. Anti-forgetting replay: model on GPU 1 infers existing tables/rows
2. Merge old + new data, format training examples
3. Fine-tune on GPU 1 (full finetune, 8-bit Adam, grad checkpointing)
4. Save bf16 weights to `checkpoints/finetuned/` (MXFP4 config stripped)
5. vLLM engine on GPU 0 is destroyed, then reloaded from the saved weights
6. vLLM re-compiles CUDA graphs (~170s first time, cached afterwards)

### Parallel eval

`evaluate_recall_duckdb()` in `method.py` accepts `parallel=N` to run SELECT
queries from N worker threads, each with its own DuckDB connection. vLLM
batches the concurrent HTTP requests automatically.

```python
results = evaluate_recall_duckdb(conn, datasets, parallel=8)
```

With `parallel=0` (default), queries run sequentially on the provided `conn`.

### Key files

| File | Role |
|------|------|
| `vllm_inference.py` | `VLLMInference` class — wraps vLLM `LLM`, handles tokenizer, stop tokens, weight reload |
| `llm_server.py` | FastAPI server — routes reads to vLLM, writes to training model |
| `method.py` | Training, data formatting, eval, constrained generation (transformers path) |
| `model.py` | `load_model(device=)` — loads GPT-OSS 20B via transformers |
| `checkpoints/tokenizer-extended/` | Auto-created: tokenizer with 16 SQL special tokens |
| `checkpoints/finetuned/` | Auto-created: post-training weights for vLLM reload |

## Training launch commands

### Single GPU

```bash
CUDA_VISIBLE_DEVICES=0 uv run method.py
```

The model (~21GB MXFP4) loads onto one GPU via `device_map="cuda"`. Accelerate
detects a single process and runs without DDP. This gets ~8.5K tokens/sec at
95% GPU utilization on an H100.

### Multi-GPU (DDP via accelerate)

```bash
accelerate launch --config_file accelerate_config.yaml method.py
```

This uses `accelerate_config.yaml` (2-process DDP, bf16 mixed precision). Each
GPU loads its own model copy; training data is sharded per rank; gradients are
allreduced. Gets ~10K+ tokens/sec across 2 H100s.

Key details for DDP:
- `find_unused_parameters=True` is required because MXFP4 expert biases are
  registered as parameters but their triton kernels don't produce gradients.
- OOM retry (adaptive `max_batch_tokens` reduction) is not safe under DDP —
  one rank OOMing while the other succeeds causes allreduce hangs. Use a
  conservative `MAX_BATCH_TOKENS` env var if needed.
- Validation (generation) runs on rank 0 only; convergence is broadcast to
  all ranks.
- The DuckDB server and evaluation run on rank 0 only; non-main ranks just
  buffer data and participate in `finetune()`.