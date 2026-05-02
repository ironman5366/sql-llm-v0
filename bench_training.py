"""
Training-only benchmark harness for the Olympic dataset.

Runs the core training path:
  olympic rows -> Table -> format_training_data() -> finetune()

No DuckDB extension, FastAPI server, replay, or vLLM reload is involved.
This isolates the actual training loop so MFU/throughput changes are attributable.

Examples:
  uv run python bench_training.py --rows 1000 --epochs 1
  uv run python bench_training.py --rows 1000 --epochs 1 --max-batch-tokens 32768 --grad-checkpointing 0
  uv run python bench_training.py sweep --rows 1000 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import torch

import method
from experiment_olympic import COLUMNS, CSV_PATH, FAST_MODE_ROWS, load_csv
from model import load_model
from prepare import Column, Table


RESULTS_DIR = Path("analysis/training_bench")


def _build_olympic_table(rows_requested: int, seed: int, sample_from_fast_mode: bool) -> Table:
    max_rows = max(rows_requested, FAST_MODE_ROWS) if sample_from_fast_mode else rows_requested
    rows = load_csv(CSV_PATH, max_rows=max_rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:rows_requested]

    columns = [Column(name=sql_name, dtype=dtype, primary_key=is_pk) for _, sql_name, dtype, is_pk in COLUMNS]
    return Table(name="olympic_history", columns=columns, rows=rows)


def _build_synthetic_training_data(tokenizer, samples: int, seq_len: int, seed: int) -> list[tuple[list[int], list[float]]]:
    rng = random.Random(seed)
    vocab_size = max(getattr(tokenizer, "vocab_size", 0), 1024)
    bos_id = tokenizer.bos_token_id or tokenizer.eos_token_id or 1
    eos_id = tokenizer.eos_token_id or tokenizer.pad_token_id or 2
    samples_out = []

    for _ in range(samples):
        body_len = max(seq_len - 2, 1)
        tokens = [bos_id]
        tokens.extend(rng.randrange(3, vocab_size) for _ in range(body_len))
        tokens.append(eos_id)
        mask = [1.0] * len(tokens)
        samples_out.append((tokens, mask))
    return samples_out


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")


def _run_once(args, run_name: str) -> dict:
    os.environ["MAX_BATCH_TOKENS"] = str(args.max_batch_tokens)
    os.environ["MAX_EPOCHS"] = str(args.epochs)
    os.environ["ENABLE_GRADIENT_CHECKPOINTING"] = str(int(args.grad_checkpointing))
    os.environ["ENABLE_SEQUENCE_PACKING"] = str(int(args.sequence_packing))
    os.environ["PACKED_SEQ_TARGET"] = str(args.packed_seq_target)
    os.environ["ATTN_IMPLEMENTATION"] = args.attn_implementation
    os.environ["ENABLE_TORCH_COMPILE"] = str(int(args.torch_compile))
    os.environ["TORCH_COMPILE_MODE"] = args.torch_compile_mode

    method.ENABLE_GRADIENT_CHECKPOINTING = bool(args.grad_checkpointing)
    method.ENABLE_SEQUENCE_PACKING = bool(args.sequence_packing)
    method.PACKED_SEQ_TARGET = int(args.packed_seq_target)
    method.ENABLE_TORCH_COMPILE = bool(args.torch_compile)
    method.TORCH_COMPILE_MODE = args.torch_compile_mode

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    tokenizer = method.get_tokenizer()

    if args.dataset == "olympic":
        table = _build_olympic_table(
            rows_requested=args.rows,
            seed=args.seed,
            sample_from_fast_mode=not args.no_fast_mode_shuffle,
        )
        t0 = time.time()
        training_data = method.format_training_data([table], tokenizer)
        format_s = time.time() - t0
    else:
        t0 = time.time()
        training_data = _build_synthetic_training_data(
            tokenizer=tokenizer,
            samples=args.synthetic_samples,
            seq_len=args.synthetic_seq_len,
            seed=args.seed,
        )
        format_s = time.time() - t0

    seq_lens = [len(tokens) for tokens, _ in training_data]
    answer_tokens = [sum(mask) for _, mask in training_data]

    t0 = time.time()
    model = load_model(device=args.device)
    load_model_s = time.time() - t0

    t0 = time.time()
    model, train_stats = method.finetune(
        model,
        tokenizer,
        training_data,
        validation_queries=None,
        max_epochs=args.epochs,
        progress_callback=None,
        return_stats=True,
    )
    train_s = time.time() - t0

    peak_vram_gib = 0.0
    if torch.cuda.is_available():
        peak_vram_gib = torch.cuda.max_memory_allocated() / 1e9

    result = {
        "run_name": run_name,
        "dataset": args.dataset,
        "rows": args.rows,
        "epochs": args.epochs,
        "seed": args.seed,
        "device": args.device,
        "max_batch_tokens": args.max_batch_tokens,
        "grad_checkpointing": bool(args.grad_checkpointing),
        "sequence_packing": bool(args.sequence_packing),
        "packed_seq_target": args.packed_seq_target,
        "attn_implementation": args.attn_implementation,
        "torch_compile": bool(args.torch_compile),
        "torch_compile_mode": args.torch_compile_mode,
        "sample_from_fast_mode": not args.no_fast_mode_shuffle,
        "synthetic_samples": args.synthetic_samples,
        "synthetic_seq_len": args.synthetic_seq_len,
        "format_s": round(format_s, 3),
        "load_model_s": round(load_model_s, 3),
        "train_s": round(train_s, 3),
        "peak_vram_gib": round(peak_vram_gib, 2),
        "training_examples": len(training_data),
        "train_stats": train_stats,
        "seq_len": {
            "min": min(seq_lens) if seq_lens else 0,
            "max": max(seq_lens) if seq_lens else 0,
            "avg": round(sum(seq_lens) / max(len(seq_lens), 1), 1),
        },
        "answer_tokens": {
            "min": min(answer_tokens) if answer_tokens else 0,
            "max": max(answer_tokens) if answer_tokens else 0,
            "avg": round(sum(answer_tokens) / max(len(answer_tokens), 1), 1),
        },
    }

    del model
    torch.cuda.empty_cache()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{_slug(run_name)}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved_result={out_path}")
    return result


def _run_sweep(args) -> list[dict]:
    sweep_configs = [
        {"max_batch_tokens": 8192, "grad_checkpointing": 1},
        {"max_batch_tokens": 16384, "grad_checkpointing": 1},
        {"max_batch_tokens": 32768, "grad_checkpointing": 1},
        {"max_batch_tokens": 16384, "grad_checkpointing": 0},
        {"max_batch_tokens": 32768, "grad_checkpointing": 0},
    ]

    results = []
    for cfg in sweep_configs:
        run_args = argparse.Namespace(**vars(args))
        run_args.max_batch_tokens = cfg["max_batch_tokens"]
        run_args.grad_checkpointing = cfg["grad_checkpointing"]
        run_name = (
            f"olympic_rows{run_args.rows}_ep{run_args.epochs}_"
            f"mbt{run_args.max_batch_tokens}_gc{run_args.grad_checkpointing}"
        )
        print(f"\n=== sweep run: {run_name} ===", flush=True)
        results.append(_run_once(run_args, run_name))
    summary_path = RESULTS_DIR / "latest_sweep.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved_sweep={summary_path}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training-only benchmark harness")
    subparsers = parser.add_subparsers(dest="command")

    def add_common_flags(p):
        p.add_argument("--rows", type=int, default=1000, help="Olympic rows to benchmark")
        p.add_argument("--dataset", type=str, choices=["olympic", "synthetic"], default="olympic")
        p.add_argument("--epochs", type=int, default=1, help="Epochs to run")
        p.add_argument("--seed", type=int, default=42, help="Shuffle seed")
        p.add_argument("--device", type=str, default="cuda:0", help="Training device")
        p.add_argument("--synthetic-samples", type=int, default=1024)
        p.add_argument("--synthetic-seq-len", type=int, default=1024)
        p.add_argument("--max-batch-tokens", type=int, default=8192)
        p.add_argument("--grad-checkpointing", type=int, choices=[0, 1], default=1)
        p.add_argument("--sequence-packing", type=int, choices=[0, 1], default=1)
        p.add_argument("--packed-seq-target", type=int, default=1024)
        p.add_argument("--attn-implementation", type=str, default="flash_attention_2")
        p.add_argument("--torch-compile", type=int, choices=[0, 1], default=0)
        p.add_argument("--torch-compile-mode", type=str, default="max-autotune-no-cudagraphs")
        p.add_argument(
            "--no-fast-mode-shuffle",
            action="store_true",
            help="Use the first N rows directly instead of sampling from the 10K fast-mode pool",
        )

    run_p = subparsers.add_parser("run", help="Run one benchmark configuration")
    add_common_flags(run_p)
    run_p.add_argument("--name", type=str, default=None, help="Optional run name")

    sweep_p = subparsers.add_parser("sweep", help="Run a small preset sweep")
    add_common_flags(sweep_p)

    add_common_flags(parser)
    parser.add_argument("--name", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    command = args.command or "run"

    if command == "sweep":
        _run_sweep(args)
        return

    run_name = args.name or (
        f"olympic_rows{args.rows}_ep{args.epochs}_"
        f"mbt{args.max_batch_tokens}_gc{args.grad_checkpointing}"
    )
    _run_once(args, run_name)


if __name__ == "__main__":
    main()
