"""
sql-llm experiment: fine-tune GPT-OSS 20B as a SQL database.
This is the file agents modify. Everything is fair game.

Usage: CUDA_VISIBLE_DEVICES=1 uv run method.py > run.log 2>&1
"""

import json
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import random
import subprocess
import threading
import time
from enum import Enum

import torch
import torch.nn.functional as F
import bitsandbytes as bnb
from accelerate import Accelerator, DistributedDataParallelKwargs
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file as safetensors_save_file
from tqdm import tqdm
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList, TextStreamer

from prepare import (
    Dataset,
    Table,
    Column,
    load_model_and_tokenizer,
    load_datasets,
    generate_inserts,
    generate_schema_ddl,
    generate_select_queries,
    _values_match,
    TIME_BUDGET,
    CHECKPOINT_PATH,
)


# ---------------------------------------------------------------------------
# Tokenizer (agents can modify — add special tokens, change encoding, etc.)
# ---------------------------------------------------------------------------

SPECIAL_TOKENS = [
    "<|table|>", "<|/table|>",
    "<|row|>", "<|/row|>",
    "<|col|>", "<|/col|>",
    "<|schema|>", "<|/schema|>",
    "<|query|>", "<|/query|>",
    "<|result|>", "<|/result|>",
    "<|null|>", "<|empty|>",
    "<|db|>", "<|/db|>",
]

def get_tokenizer():
    """Load the HF tokenizer with database-specific special tokens."""
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FULL_FINETUNE = True  # unfreeze all params instead of LoRA
FREEZE_LAYERS = 0  # freeze first N transformer layers (0 = no freezing). Experiment: try 20-30.
LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
LEARNING_RATE = 5e-5  # higher initial LR, decayed by cosine schedule
WEIGHT_DECAY = 0.01
MAX_SEQ_LEN = 1024  # wider tables need longer sequences
TRAIN_TIME_FRACTION = 1.0  # full 10 min for training; eval doesn't count against budget
MAX_GEN_TOKENS = 32  # max tokens to generate for a query (answers are short)
VALIDATION_INTERVAL = 3  # check validation recall every N epochs (inference is expensive)
MAX_EPOCHS_DEFAULT = int(os.environ.get("MAX_EPOCHS", "40"))  # safety cap; override via MAX_EPOCHS env var
MAX_TRAIN_TIME = 600  # 10 min hard cap on training time per commit
ENABLE_GRADIENT_CHECKPOINTING = os.environ.get("ENABLE_GRADIENT_CHECKPOINTING", "1") != "0"
ENABLE_SEQUENCE_PACKING = os.environ.get("ENABLE_SEQUENCE_PACKING", "1") != "0"
PACKED_SEQ_TARGET = int(os.environ.get("PACKED_SEQ_TARGET", str(MAX_SEQ_LEN)))
MODEL_ACTIVE_PARAMS_BILLIONS = float(os.environ.get("MODEL_ACTIVE_PARAMS_BILLIONS", "3.6"))
ENABLE_TORCH_COMPILE = os.environ.get("ENABLE_TORCH_COMPILE", "0") != "0"
TORCH_COMPILE_MODE = os.environ.get("TORCH_COMPILE_MODE", "max-autotune-no-cudagraphs")

# ---------------------------------------------------------------------------
# Cached special token IDs (populated on first use)
# ---------------------------------------------------------------------------

_SPECIAL_TOKEN_IDS: dict[str, int] = {}

def _ensure_special_token_ids(tokenizer):
    """Cache special token IDs for fast lookup."""
    global _SPECIAL_TOKEN_IDS
    if not _SPECIAL_TOKEN_IDS:
        for tok in SPECIAL_TOKENS:
            ids = tokenizer.encode(tok, add_special_tokens=False)
            if ids:
                _SPECIAL_TOKEN_IDS[tok] = ids[0]

# ---------------------------------------------------------------------------
# GPU monitoring for training performance analysis
# ---------------------------------------------------------------------------

class GPUMonitor:
    """Background GPU power/utilization sampler using nvidia-smi."""

    def __init__(self, interval_ms=500):
        self.samples = []
        self._proc = None
        self.interval_ms = interval_ms

    def start(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,power.draw,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
            f"-lms", str(self.interval_ms),
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            self._proc = None

    def stop(self):
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            out, _ = self._proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            out, _ = self._proc.communicate()
        for line in out.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                try:
                    self.samples.append({
                        "gpu": int(parts[0]),
                        "power_w": float(parts[1]),
                        "util_pct": float(parts[2]),
                        "mem_mib": float(parts[3]),
                    })
                except ValueError:
                    pass

    def summary(self):
        if not self.samples:
            return {}
        gpus = sorted(set(s["gpu"] for s in self.samples))
        result = {}
        for g in gpus:
            gs = [s for s in self.samples if s["gpu"] == g]
            avg_power = sum(s["power_w"] for s in gs) / len(gs)
            max_power = max(s["power_w"] for s in gs)
            avg_util = sum(s["util_pct"] for s in gs) / len(gs)
            avg_mem = sum(s["mem_mib"] for s in gs) / len(gs)
            result[g] = {
                "avg_power_w": round(avg_power, 1),
                "max_power_w": round(max_power, 1),
                "avg_util_pct": round(avg_util, 1),
                "avg_mem_mib": round(avg_mem, 0),
                "samples": len(gs),
            }
        return result


# ---------------------------------------------------------------------------
# LoRA setup via PEFT
# ---------------------------------------------------------------------------

def setup_training(model, tokenizer):
    """Set up model for training — either full finetune or LoRA."""
    # No resize_token_embeddings needed: the base model has 201088 embedding slots
    # and all special token IDs (up to 200034) fit within that. Resizing would
    # SHRINK the embedding and break vLLM weight compatibility.

    if FULL_FINETUNE:
        # Unfreeze all parameters first
        for param in model.parameters():
            param.requires_grad = True

        # Enable gradient checkpointing when memory pressure requires it.
        if ENABLE_GRADIENT_CHECKPOINTING and hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            print("Gradient checkpointing enabled")
        else:
            print("Gradient checkpointing disabled")

        # Optionally freeze early transformer layers (keeps embeddings trainable)
        if FREEZE_LAYERS > 0:
            frozen_count = 0
            for name, param in model.named_parameters():
                # Freeze layers 0..FREEZE_LAYERS-1
                # Layer names typically contain ".layers.N." or ".h.N." patterns
                import re
                layer_match = re.search(r'\.layers\.(\d+)\.', name) or re.search(r'\.h\.(\d+)\.', name)
                if layer_match:
                    layer_idx = int(layer_match.group(1))
                    if layer_idx < FREEZE_LAYERS:
                        param.requires_grad = False
                        frozen_count += 1

            n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Selective finetune: {n_trainable/1e6:.1f}M trainable, "
                  f"{n_frozen/1e6:.1f}M frozen (layers 0-{FREEZE_LAYERS-1})")
        else:
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Full finetune: {n_trainable/1e6:.1f}M trainable parameters")

        # Enable TF32 for float32 matmuls (~3x speedup on H100/A100)
        torch.set_float32_matmul_precision("high")

        # Enable bf16 reduced-precision reductions for faster matmul on H100
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        # Auto-tune kernel selection
        torch.backends.cudnn.benchmark = True

        return model
    else:
        config = LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
        return model

# ---------------------------------------------------------------------------
# Data formatting
# ---------------------------------------------------------------------------

REPEAT_FACTOR = 2  # repeat each QA pair; less needed with augmented permutations

def _format_row(columns, row):
    """Format a row as <|row|><|col|>val<|/col|>...<|/row|>."""
    parts = ["<|row|>"]
    for col in columns:
        val = row.get(col.name)
        if val is None:
            val_str = "<|null|>"
        elif str(val).strip() == "":
            val_str = "<|empty|>"
        else:
            val_str = str(val)
        parts.append(f"<|col|>{val_str}<|/col|>")
    parts.append("<|/row|>")
    return "".join(parts)


def _pack_training_examples(training_examples, tokenizer, target_len=None):
    """Greedily pack short examples into longer sequences.

    Each packed sequence is a concatenation of multiple examples separated by EOS.
    Separator tokens are masked out of the loss so packing only changes throughput,
    not which tokens contribute to the objective.
    """
    if not training_examples:
        return training_examples

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        return training_examples

    target_len = target_len or PACKED_SEQ_TARGET
    if target_len <= 0:
        return training_examples

    # Greedy packing works well here because most samples are very short.
    # Sort longest-first so we avoid leaving large outliers stranded.
    examples = sorted(training_examples, key=lambda item: len(item[0]), reverse=True)
    packed = []
    current_tokens = []
    current_mask = []

    def flush():
        nonlocal current_tokens, current_mask
        if len(current_tokens) >= 2:
            packed.append((current_tokens, current_mask))
        current_tokens = []
        current_mask = []

    for tokens, mask in examples:
        if len(tokens) < 2:
            continue

        extra_sep = 1 if current_tokens else 0
        next_len = len(current_tokens) + extra_sep + len(tokens)
        if current_tokens and next_len > target_len:
            flush()

        if current_tokens:
            current_tokens.append(eos_id)
            current_mask.append(0)

        current_tokens.extend(tokens)
        current_mask.extend(mask)

    flush()
    return packed



def _build_pk_where(pk_cols, row):
    """Build a WHERE clause from primary key columns (supports composite PKs).

    Args:
        pk_cols: list of Column objects that form the PK
        row: dict of {col_name: value}

    Returns:
        WHERE clause string (without 'WHERE' keyword), or None if any PK value is NULL.
    """
    parts = []
    for pk_col in pk_cols:
        val = row.get(pk_col.name)
        if val is None:
            return None
        if pk_col.dtype in ("INTEGER", "FLOAT", "BIGINT", "DOUBLE"):
            parts.append(f"{pk_col.name} = {val}")
        else:
            escaped = str(val).replace("'", "''")
            parts.append(f"{pk_col.name} = '{escaped}'")
    return " AND ".join(parts) if parts else None


def format_training_data(tables, tokenizer):
    """Format training data from Table objects.

    Trains the model on:
    1. SHOW TABLES → list of table names
    2. DESCRIBE table → column definitions
    3. SELECT single column → single value in structured row
    4. SELECT * → full row in structured format
    5. Multi-row results for unfiltered queries
    6. Empty results for non-matching queries

    For tables without a PK, uses multi-column composite WHERE clauses.

    Returns list of (tokens, loss_mask) tuples.
    """
    data = []
    all_tables = [(table, table.rows) for table in tables]
    total_rows = sum(len(rows) for _, rows in all_tables)
    print(f"Training on {total_rows} rows across {len(all_tables)} tables")

    # --- 1. SHOW TABLES ---
    table_names = [t.name for t, _ in all_tables]
    show_tables_q = "<|query|>SHOW TABLES<|/query|> <|result|>"
    show_tables_a = "".join(f"<|table|>{n}<|/table|>" for n in table_names) + "<|empty|><|/result|>"
    q_tok = tokenizer.encode(show_tables_q)
    a_tok = tokenizer.encode(show_tables_a)
    if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
        data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 2. DESCRIBE for each table ---
    for table, rows in all_tables:
        desc_q = f"<|query|>DESCRIBE {table.name}<|/query|> <|result|>"
        desc_a = "".join(
            f"<|col|>{c.name} {c.dtype}{' PRIMARY KEY' if c.primary_key else ''}<|/col|>"
            for c in table.columns
        ) + "<|empty|><|/result|>"
        q_tok = tokenizer.encode(desc_q)
        a_tok = tokenizer.encode(desc_a)
        if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
            data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 3. Single-column SELECT queries (our core QA pairs) ---
    for table, rows in all_tables:
        pk_cols = [c for c in table.columns if c.primary_key]
        if not pk_cols:
            continue

        for row in rows:
            where = _build_pk_where(pk_cols, row)
            if where is None:
                continue
            for col in table.columns:
                if col.primary_key:
                    continue
                val = row.get(col.name)
                if val is None:
                    continue

                q_text = f"<|query|>SELECT {col.name} FROM {table.name} WHERE {where}<|/query|> <|result|>"
                a_text = f"<|row|><|col|>{val}<|/col|><|/row|><|empty|><|/result|>"
                q_tok = tokenizer.encode(q_text)
                a_tok = tokenizer.encode(a_text)
                if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                    data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 3b. Multi-column WHERE SELECT with column permutations ---
    # DuckDB sends columns in arbitrary order. Train the model to respond with
    # columns in whatever order was requested. The structured <|col|> tokens
    # already handle this — the model just needs to see different orderings.
    for table, rows in all_tables:
        pk_cols = [c for c in table.columns if c.primary_key]
        if not pk_cols:
            continue

        for row in rows:
            where = _build_pk_where(pk_cols, row)
            if where is None:
                continue

            # Table-definition order
            col_list = ", ".join(c.name for c in table.columns)
            q_text = f"<|query|>SELECT {col_list} FROM {table.name} WHERE {where}<|/query|> <|result|>"
            a_text = _format_row(table.columns, row) + "<|empty|><|/result|>"
            q_tok = tokenizer.encode(q_text)
            a_tok = tokenizer.encode(a_text)
            if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

            # SELECT * with WHERE
            q_text2 = f"<|query|>SELECT * FROM {table.name} WHERE {where}<|/query|> <|result|>"
            q_tok2 = tokenizer.encode(q_text2)
            a_tok2 = tokenizer.encode(a_text)  # same answer
            if len(q_tok2) + len(a_tok2) <= MAX_SEQ_LEN:
                data.append((q_tok2 + a_tok2, [0] * len(q_tok2) + [1] * len(a_tok2)))

            # Reversed column order (DuckDB commonly puts filter col first)
            if len(table.columns) >= 2:
                reversed_cols = list(reversed(table.columns))
                rev_col_list = ", ".join(c.name for c in reversed_cols)
                q_text3 = f"<|query|>SELECT {rev_col_list} FROM {table.name} WHERE {where}<|/query|> <|result|>"
                a_text3 = _format_row(reversed_cols, row) + "<|empty|><|/result|>"
                q_tok3 = tokenizer.encode(q_text3)
                a_tok3 = tokenizer.encode(a_text3)
                if len(q_tok3) + len(a_tok3) <= MAX_SEQ_LEN:
                    data.append((q_tok3 + a_tok3, [0] * len(q_tok3) + [1] * len(a_tok3)))

    # --- 4. Full-row SELECT * queries ---
    for table, rows in all_tables:
        pk_cols = [c for c in table.columns if c.primary_key]
        if not pk_cols:
            continue

        for row in rows:
            where = _build_pk_where(pk_cols, row)
            if where is None:
                continue
            q_text = f"<|query|>SELECT * FROM {table.name} WHERE {where}<|/query|> <|result|>"
            a_text = _format_row(table.columns, row) + "<|empty|><|/result|>"
            q_tok = tokenizer.encode(q_text)
            a_tok = tokenizer.encode(a_text)
            if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 5. Multi-row SELECT (small tables only) ---
    for table, rows in all_tables:
        if len(rows) > 20:
            continue
        col_list = ", ".join(c.name for c in table.columns)
        # Both SELECT * and explicit column list (DuckDB sends explicit columns)
        for query_cols in [f"*", col_list]:
            q_text = f"<|query|>SELECT {query_cols} FROM {table.name}<|/query|> <|result|>"
            a_text = "".join(_format_row(table.columns, r) for r in rows) + "<|empty|><|/result|>"
            q_tok = tokenizer.encode(q_text)
            a_tok = tokenizer.encode(a_text)
            if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 6. Empty result training ---
    for table, rows in all_tables:
        pk_cols = [c for c in table.columns if c.primary_key]
        if pk_cols:
            # Use impossible PK values
            fake_parts = []
            for pk_col in pk_cols:
                if pk_col.dtype in ("INTEGER", "FLOAT", "BIGINT", "DOUBLE"):
                    fake_parts.append(f"{pk_col.name} = -999")
                else:
                    fake_parts.append(f"{pk_col.name} = '__nonexistent__'")
            where = " AND ".join(fake_parts)
        else:
            # Use first column with an impossible value
            c = table.columns[0]
            if c.dtype in ("INTEGER", "FLOAT", "BIGINT", "DOUBLE"):
                where = f"{c.name} = -999"
            else:
                where = f"{c.name} = '__nonexistent__'"
        q_text = f"<|query|>SELECT * FROM {table.name} WHERE {where}<|/query|> <|result|>"
        a_text = "<|empty|><|/result|>"
        q_tok = tokenizer.encode(q_text)
        a_tok = tokenizer.encode(a_text)
        data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 7. Comparison query permutations (for numeric columns) ---
    # Generate synthetic thresholds for numeric comparisons.
    for table, rows in all_tables:
        if not rows:
            continue
        pk_cols = [c for c in table.columns if c.primary_key]
        numeric_cols = [c for c in table.columns if c.dtype in ("INTEGER", "FLOAT", "BIGINT", "DOUBLE") and not c.primary_key]

        comparison_count = 0
        for num_col in numeric_cols:
            vals = []
            for row in rows:
                v = row.get(num_col.name)
                if v is not None:
                    try:
                        vals.append((float(v), row))
                    except (ValueError, TypeError):
                        pass
            if not vals:
                continue

            vals.sort(key=lambda x: x[0])

            # Generate thresholds: actual values + synthetic between-values + boundary offsets
            thresholds = set()
            for v, _ in vals:
                thresholds.add(v)
                thresholds.add(v - 1)
                thresholds.add(v + 1)
            # Between consecutive values
            for i in range(len(vals) - 1):
                mid = (vals[i][0] + vals[i + 1][0]) / 2
                thresholds.add(mid)
                # Also add 1/4 and 3/4 points for more variety
                thresholds.add(vals[i][0] + (vals[i + 1][0] - vals[i][0]) * 0.25)
                thresholds.add(vals[i][0] + (vals[i + 1][0] - vals[i][0]) * 0.75)
            # Below min and above max
            if vals:
                thresholds.add(vals[0][0] - 10)
                thresholds.add(vals[-1][0] + 10)

            for threshold in sorted(thresholds):
                for op, op_fn in [
                    (">", lambda v, t: v > t),
                    ("<", lambda v, t: v < t),
                    (">=", lambda v, t: v >= t),
                    ("<=", lambda v, t: v <= t),
                ]:
                    matching = [r for v, r in vals if op_fn(v, threshold)]
                    if len(matching) > 10:
                        continue

                    threshold_str = str(int(threshold)) if threshold == int(threshold) else str(threshold)

                    if not matching:
                        # Empty result
                        q_text = f"<|query|>SELECT * FROM {table.name} WHERE {num_col.name} {op} {threshold_str}<|/query|> <|result|>"
                        a_text = "<|empty|><|/result|>"
                        q_tok = tokenizer.encode(q_text)
                        a_tok = tokenizer.encode(a_text)
                        if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                            data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))
                            comparison_count += 1
                    else:
                        # Generate in multiple column orderings:
                        # 1. SELECT * (all cols, table order)
                        # 2. DuckDB-style: filter_col + other_cols (what DuckDB actually sends)
                        col_orderings = [table.columns]
                        # DuckDB pattern: filter column first, then rest
                        if num_col != table.columns[0]:
                            duckdb_order = [num_col] + [c for c in table.columns if c != num_col]
                            col_orderings.append(duckdb_order)

                        for col_order in col_orderings:
                            result_rows = []
                            for r in matching:
                                row_parts = []
                                for c in col_order:
                                    val = r.get(c.name)
                                    if val is not None:
                                        row_parts.append(f"<|col|>{val}<|/col|>")
                                    else:
                                        row_parts.append(f"<|col|><|null|><|/col|>")
                                result_rows.append(f"<|row|>{''.join(row_parts)}<|/row|>")

                            col_names_str = ", ".join(c.name for c in col_order)
                            q_text = f"<|query|>SELECT {col_names_str} FROM {table.name} WHERE {num_col.name} {op} {threshold_str}<|/query|> <|result|>"
                            a_text = "".join(result_rows) + "<|empty|><|/result|>"
                            q_tok = tokenizer.encode(q_text)
                            a_tok = tokenizer.encode(a_text)
                            if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                                data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))
                                comparison_count += 1

    # --- 8. Multi-column SELECT permutations ---
    for table, rows in all_tables:
        pk_cols = [c for c in table.columns if c.primary_key]
        if not pk_cols or len(table.columns) < 3:
            continue
        non_pk = [c for c in table.columns if not c.primary_key]

        for row in rows:
            where = _build_pk_where(pk_cols, row)
            if where is None:
                continue
            # 2-column SELECT combinations (sample a few)
            for i in range(min(len(non_pk), 3)):
                for j in range(i + 1, min(len(non_pk), 4)):
                    c1, c2 = non_pk[i], non_pk[j]
                    v1, v2 = row.get(c1.name), row.get(c2.name)
                    if v1 is None or v2 is None:
                        continue
                    q_text = f"<|query|>SELECT {c1.name}, {c2.name} FROM {table.name} WHERE {where}<|/query|> <|result|>"
                    a_text = f"<|row|><|col|>{v1}<|/col|><|col|>{v2}<|/col|><|/row|><|empty|><|/result|>"
                    q_tok = tokenizer.encode(q_text)
                    a_tok = tokenizer.encode(a_text)
                    if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                        data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 9. Single-column unfiltered SELECT (each non-pk column) ---
    # DuckDB sends SELECT name FROM table (single column) frequently.
    for table, rows in all_tables:
        if not rows or len(rows) > 20:
            continue
        for col in table.columns:
            q_text = f"<|query|>SELECT {col.name} FROM {table.name}<|/query|> <|result|>"
            a_text = ""
            for row in rows:
                val = row.get(col.name)
                if val is not None:
                    a_text += f"<|row|><|col|>{val}<|/col|><|/row|>"
                else:
                    a_text += f"<|row|><|col|><|null|><|/col|><|/row|>"
            a_text += "<|empty|><|/result|>"
            q_tok = tokenizer.encode(q_text)
            a_tok = tokenizer.encode(a_text)
            if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    # --- 10. Multi-row SELECT with different row orderings ---
    # The model should be robust to row order. Train on reversed and shuffled orderings.
    for table, rows in all_tables:
        if not rows or len(rows) > 20 or len(rows) < 2:
            continue
        col_list = ", ".join(c.name for c in table.columns)

        # Reversed order
        reversed_rows = list(reversed(rows))
        for query_cols in ["*", col_list]:
            q_text = f"<|query|>SELECT {query_cols} FROM {table.name}<|/query|> <|result|>"
            a_text = "".join(_format_row(table.columns, r) for r in reversed_rows) + "<|empty|><|/result|>"
            q_tok = tokenizer.encode(q_text)
            a_tok = tokenizer.encode(a_text)
            if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

        # A few random shuffles
        for _ in range(min(3, len(rows))):
            shuffled = list(rows)
            random.shuffle(shuffled)
            for query_cols in ["*", col_list]:
                q_text = f"<|query|>SELECT {query_cols} FROM {table.name}<|/query|> <|result|>"
                a_text = "".join(_format_row(table.columns, r) for r in shuffled) + "<|empty|><|/result|>"
                q_tok = tokenizer.encode(q_text)
                a_tok = tokenizer.encode(a_text)
                if len(q_tok) + len(a_tok) <= MAX_SEQ_LEN:
                    data.append((q_tok + a_tok, [0] * len(q_tok) + [1] * len(a_tok)))

    raw_items = len(data)

    # No cap on training examples — the model should see everything.
    # Repeat small datasets so the model sees each example multiple times.
    repeat = REPEAT_FACTOR if len(data) < 3000 else 1
    if repeat > 1:
        data = data * repeat
        print(f"Formatted {len(data)} training items ({len(data)//repeat} unique x {repeat})")
    else:
        print(f"Formatted {len(data)} training items")

    if ENABLE_SEQUENCE_PACKING:
        packed_before = len(data)
        data = _pack_training_examples(data, tokenizer)
        avg_packed_len = sum(len(tokens) for tokens, _ in data) / max(len(data), 1)
        print(
            f"Packed training items: {packed_before} -> {len(data)} "
            f"(raw_unique={raw_items}, avg_len={avg_packed_len:.1f}, target={PACKED_SEQ_TARGET})",
            flush=True,
        )
    return data

# ---------------------------------------------------------------------------
# Constrained generation — mirrors DuckDB catalog operations
# ---------------------------------------------------------------------------

class OutputMode(Enum):
    """Maps 1:1 to DuckDB catalog read operations."""
    TABLE_LIST = "table_list"      # SchemaCatalogEntry::Scan(TABLE_ENTRY)
    COLUMN_LIST = "column_list"    # SchemaCatalogEntry::LookupEntry → DESCRIBE
    ROW_DATA = "row_data"          # SqlLlmScanFunc (via GetScanFunction)


class StructuredOutputProcessor(LogitsProcessor):
    """Enforces valid output grammar during generation.

    At structural positions (after closing/opening special tokens), masks all
    logits to -inf except the valid next tokens. Inside content spans (between
    an opening and closing tag), allows free generation.
    """

    def __init__(self, mode: OutputMode, special_token_ids: dict[str, int],
                 prompt_length: int):
        self.mode = mode
        self.prompt_length = prompt_length

        # Cache token IDs we need for transitions
        self.table_open = special_token_ids["<|table|>"]
        self.table_close = special_token_ids["<|/table|>"]
        self.row_open = special_token_ids["<|row|>"]
        self.row_close = special_token_ids["<|/row|>"]
        self.col_open = special_token_ids["<|col|>"]
        self.col_close = special_token_ids["<|/col|>"]
        self.result_open = special_token_ids["<|result|>"]
        self.result_close = special_token_ids["<|/result|>"]
        self.empty = special_token_ids["<|empty|>"]
        self.null = special_token_ids["<|null|>"]

        # Set of all structural token IDs (for fast membership check)
        self._structural_ids = {
            self.table_open, self.table_close,
            self.row_open, self.row_close,
            self.col_open, self.col_close,
            self.result_open, self.result_close,
            self.empty, self.null,
        }

        # Pre-compute transition table: last_token_id → set of allowed next token IDs
        # For tokens not in this table, all tokens are allowed (content span)
        self._transitions = self._build_transitions()

    def _build_transitions(self) -> dict[int, list[int]]:
        """Build the state machine transitions based on output mode."""
        t = {}

        if self.mode == OutputMode.TABLE_LIST:
            t[self.result_open] = [self.table_open, self.empty]
            t[self.table_close] = [self.table_open, self.empty]
            # Inside <|table|>: free text, can close with <|/table|>
            # (handled by content span logic — not in transitions)

        elif self.mode == OutputMode.COLUMN_LIST:
            t[self.result_open] = [self.col_open, self.empty]
            t[self.col_close] = [self.col_open, self.empty]

        elif self.mode == OutputMode.ROW_DATA:
            t[self.result_open] = [self.row_open, self.empty]
            t[self.row_open] = [self.col_open]
            t[self.col_close] = [self.col_open, self.row_close]
            t[self.row_close] = [self.row_open, self.empty]

        return t

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Apply constraints for each sequence in the batch."""
        for i in range(input_ids.shape[0]):
            seq = input_ids[i]
            # Only look at generated tokens (after prompt)
            if seq.shape[0] <= self.prompt_length:
                # First generated token — constrain based on <|result|> (end of prompt)
                allowed = self._transitions.get(self.result_open)
                if allowed:
                    self._apply_mask(scores, i, allowed)
                continue

            last_token = seq[-1].item()

            # Check if last token is in our transition table
            allowed = self._transitions.get(last_token)
            if allowed is not None:
                self._apply_mask(scores, i, allowed)
            # else: we're in a content span, allow everything

        return scores

    def _apply_mask(self, scores: torch.FloatTensor, batch_idx: int, allowed: list[int]):
        """Mask all logits to -inf except allowed token IDs."""
        mask = torch.full_like(scores[batch_idx], float('-inf'))
        for token_id in allowed:
            mask[token_id] = 0
        scores[batch_idx] = scores[batch_idx] + mask


# ---------------------------------------------------------------------------
# Typed generation functions — one per catalog read operation
# ---------------------------------------------------------------------------

def _generate_constrained(model, tokenizer, prompt: str, mode: OutputMode,
                          max_tokens: int | None = None, log_file=None) -> str:
    """Core generation with constrained decoding. Returns raw token string.

    Args:
        max_tokens: Override max new tokens (default: MAX_GEN_TOKENS * 8 = 256).
                    For tables with many rows/columns, callers should pass a larger value.
    """
    _ensure_special_token_ids(tokenizer)

    t0 = time.time()
    input_device = model.get_input_embeddings().weight.device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(input_device)
    t_tok = time.time()

    empty_id = _SPECIAL_TOKEN_IDS["<|empty|>"]
    result_end_id = _SPECIAL_TOKEN_IDS["<|/result|>"]

    processor = StructuredOutputProcessor(
        mode=mode,
        special_token_ids=_SPECIAL_TOKEN_IDS,
        prompt_length=input_ids.shape[1],
    )

    gen_max = max_tokens if max_tokens else MAX_GEN_TOKENS * 8
    n_input = input_ids.shape[1]
    print(f"[inference] ▶ {prompt[:80]} (mode={mode.value}, {n_input} input tokens, max_out={gen_max})", flush=True)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)

    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=gen_max,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[empty_id, result_end_id],
            logits_processor=LogitsProcessorList([processor]),
            streamer=streamer,
        )
    t_gen = time.time()

    generated_ids = output[0][input_ids.shape[1]:]
    raw = tokenizer.decode(generated_ids, skip_special_tokens=False).strip()

    n_output = len(generated_ids)
    tok_per_sec = n_output / (t_gen - t_tok) if (t_gen - t_tok) > 0 else 0
    print(f"[inference] ◀ done: tokenize={t_tok-t0:.3f}s, generate={t_gen-t_tok:.3f}s "
          f"({n_output} tokens, {tok_per_sec:.1f} tok/s)", flush=True)

    if log_file is not None:
        import datetime as _dt
        log_file.write(json.dumps({
            "timestamp": _dt.datetime.now().isoformat(),
            "prompt": prompt,
            "response": raw,
            "mode": mode.value,
            "input_tokens": n_input,
            "output_tokens": n_output,
            "tokenize_time_s": round(t_tok - t0, 4),
            "generate_time_s": round(t_gen - t_tok, 4),
        }) + "\n")
        log_file.flush()

    return raw


def generate_table_list(model, tokenizer, log_file=None) -> list[str]:
    """Catalog: SchemaCatalogEntry::Scan(TABLE_ENTRY) — list table names."""
    prompt = "<|query|>SHOW TABLES<|/query|> <|result|>"
    raw = _generate_constrained(model, tokenizer, prompt, OutputMode.TABLE_LIST, log_file=log_file)

    # Parse: <|table|>name<|/table|><|table|>name2<|/table|>...<|empty|>
    tables = []
    remaining = raw
    while "<|table|>" in remaining:
        start = remaining.find("<|table|>") + len("<|table|>")
        end = remaining.find("<|/table|>", start)
        if end == -1:
            break
        tables.append(remaining[start:end].strip())
        remaining = remaining[end + len("<|/table|>"):]
    return tables


def generate_column_list(model, tokenizer, table_name: str, log_file=None) -> list[dict]:
    """Catalog: SchemaCatalogEntry::LookupEntry — get column definitions.

    Returns list of {"name": str, "type": str, "primary_key": bool} matching
    the SqlLlmColumnInfo struct in the DuckDB extension.
    """
    prompt = f"<|query|>DESCRIBE {table_name}<|/query|> <|result|>"
    raw = _generate_constrained(model, tokenizer, prompt, OutputMode.COLUMN_LIST, log_file=log_file)

    # Parse: <|col|>name type [PRIMARY KEY]<|/col|>...<|empty|>
    columns = []
    remaining = raw
    while "<|col|>" in remaining:
        start = remaining.find("<|col|>") + len("<|col|>")
        end = remaining.find("<|/col|>", start)
        if end == -1:
            break
        col_def = remaining[start:end].strip()
        remaining = remaining[end + len("<|/col|>"):]

        parts = col_def.split()
        if len(parts) >= 2:
            columns.append({
                "name": parts[0],
                "type": parts[1],
                "primary_key": "PRIMARY" in col_def.upper(),
            })
        elif len(parts) == 1:
            columns.append({"name": parts[0], "type": "VARCHAR", "primary_key": False})
    return columns


def generate_rows(model, tokenizer, table: str, columns: list[str],
                   filters: list[tuple[str, str, str]] | None = None,
                   log_file=None) -> list[list[str]]:
    """Catalog: SqlLlmScanFunc (via GetScanFunction) — generate row data.

    Args:
        filters: Optional list of (column, op, value) tuples from DuckDB filter pushdown.
                 E.g. [("name", "=", "alice"), ("score", ">", "50")]

    Returns 2D list matching the extension's JsonGetRows() format.
    """
    cols = ", ".join(columns) if columns else "*"
    if filters:
        where_parts = []
        for col, op, val in filters:
            # Try to detect if value is numeric (no quotes) or string (needs quotes)
            try:
                float(val)
                where_parts.append(f"{col} {op} {val}")
            except (ValueError, TypeError):
                where_parts.append(f"{col} {op} {val}")
        where_clause = " AND ".join(where_parts)
        prompt = f"<|query|>SELECT {cols} FROM {table} WHERE {where_clause}<|/query|> <|result|>"
    else:
        prompt = f"<|query|>SELECT {cols} FROM {table}<|/query|> <|result|>"
    # Estimate max tokens needed based on query type.
    # Each column value is ~3 tokens + 2 for <|col|><|/col|> = 5.
    # Each row has n_cols × 5 + 2 (<|row|><|/row|>) tokens.
    n_cols = len(columns) if columns else 10
    estimated_tokens_per_row = n_cols * 5 + 4
    if filters:
        # Filtered queries: equality filters expect few rows, range filters expect more
        has_equality = any(op == "=" for _, op, _ in filters)
        max_rows_estimate = 5 if has_equality else 30
        max_tokens = max(256, estimated_tokens_per_row * max_rows_estimate + 20)
    else:
        # Unfiltered: up to 50 rows
        max_tokens = max(256, estimated_tokens_per_row * 50)
    max_tokens = min(max_tokens, 4096)  # cap at 4K to avoid OOM

    raw = _generate_constrained(model, tokenizer, prompt, OutputMode.ROW_DATA, max_tokens=max_tokens, log_file=log_file)

    # Parse: <|row|><|col|>val<|/col|>...<|/row|>...<|empty|>
    rows = []
    remaining = raw
    while "<|row|>" in remaining:
        row_start = remaining.find("<|row|>") + len("<|row|>")
        row_end = remaining.find("<|/row|>", row_start)
        if row_end == -1:
            break
        row_content = remaining[row_start:row_end]
        remaining = remaining[row_end + len("<|/row|>"):]

        cols_vals = []
        while "<|col|>" in row_content:
            col_start = row_content.find("<|col|>") + len("<|col|>")
            col_end = row_content.find("<|/col|>", col_start)
            if col_end == -1:
                break
            val = row_content[col_start:col_end].strip()
            if val == "<|null|>":
                val = None
            elif val == "<|empty|>":
                val = ""
            cols_vals.append(val)
            row_content = row_content[col_end + len("<|/col|>"):]

        if cols_vals:
            rows.append(cols_vals)

    return rows

# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# EWC (Elastic Weight Consolidation) — anti-forgetting regularization
# ---------------------------------------------------------------------------

EWC_LAMBDA = 500.0  # regularization strength (higher = more protection for old knowledge)

def compute_fisher_information(model, tokenizer, training_data, device, n_samples=200):
    """Compute diagonal Fisher information matrix after training.

    Uses a random subset of training examples to estimate which parameters
    are most important for the current knowledge. Returns dict of
    {param_name: fisher_diagonal_tensor}.
    """
    model.eval()
    fisher = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher[name] = torch.zeros_like(param)

    # Sample a subset of training data
    indices = random.sample(range(len(training_data)), min(n_samples, len(training_data)))

    for idx in indices:
        tokens, mask = training_data[idx]
        if isinstance(tokens, list):
            t_tensor = torch.tensor(tokens, dtype=torch.long, device=device)
            m_tensor = torch.tensor(mask, dtype=torch.float, device=device)
        else:
            t_tensor = tokens
            m_tensor = mask

        if t_tensor.shape[0] < 2:
            continue

        model.zero_grad()
        input_ids = t_tensor[:-1].unsqueeze(0)
        targets = t_tensor[1:].unsqueeze(0)
        loss_mask = m_tensor[1:].unsqueeze(0)

        outputs = model(input_ids=input_ids)
        logits = outputs.logits
        per_token_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), reduction='none'
        )
        loss = (per_token_loss * loss_mask.view(-1)).sum() / loss_mask.sum().clamp(min=1)
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[name] += param.grad.data ** 2

    # Average over samples
    n = len(indices)
    for name in fisher:
        fisher[name] /= max(n, 1)

    model.zero_grad()
    print(f"EWC: computed Fisher information over {n} samples "
          f"({sum(f.numel() for f in fisher.values())/1e6:.1f}M params)", flush=True)
    return fisher


def ewc_penalty(model, fisher, old_params):
    """Compute EWC penalty: sum_i F_i * (theta_i - theta_star_i)^2."""
    penalty = 0.0
    for name, param in model.named_parameters():
        if name in fisher and name in old_params:
            penalty += (fisher[name] * (param - old_params[name]) ** 2).sum()
    return penalty


def _values_match_in_output(raw_output: str, expected: str) -> bool:
    """Check if expected value appears in any structured output format.

    Handles TABLE_LIST (<|table|>X<|/table|>), COLUMN_LIST (<|col|>X<|/col|>),
    and ROW_DATA (<|row|><|col|>X<|/col|><|/row|>) formats.
    """
    expected_s = str(expected).strip().lower()
    raw_lower = raw_output.lower()

    # Check in <|table|>...<|/table|> tags
    remaining = raw_lower
    while "<|table|>" in remaining:
        start = remaining.find("<|table|>") + len("<|table|>")
        end = remaining.find("<|/table|>", start)
        if end == -1:
            break
        val = remaining[start:end].strip()
        if _values_match(val, expected_s):
            return True
        remaining = remaining[end:]

    # Check in <|col|>...<|/col|> tags
    remaining = raw_lower
    while "<|col|>" in remaining:
        start = remaining.find("<|col|>") + len("<|col|>")
        end = remaining.find("<|/col|>", start)
        if end == -1:
            break
        val = remaining[start:end].strip()
        if _values_match(val, expected_s):
            return True
        remaining = remaining[end:]

    return False


def _collate_training(batch):
    """Pad a batch of (tokens, mask) to the same length and create input/target/mask tensors."""
    max_len = max(t.shape[0] for t, _ in batch)
    device = batch[0][0].device
    bs = len(batch)
    padded_input = torch.zeros(bs, max_len - 1, dtype=torch.long, device=device)
    padded_target = torch.zeros(bs, max_len - 1, dtype=torch.long, device=device)
    padded_mask = torch.zeros(bs, max_len - 1, dtype=torch.float, device=device)
    for b, (t_tensor, m_tensor) in enumerate(batch):
        seq_len = t_tensor.shape[0] - 1
        padded_input[b, :seq_len] = t_tensor[:-1]
        padded_target[b, :seq_len] = t_tensor[1:]
        padded_mask[b, :seq_len] = m_tensor[1:]
    return padded_input, padded_target, padded_mask


def finetune(model, tokenizer, training_data, time_budget=None,
             validation_queries=None, max_epochs=None, target_recall=1.0,
             progress_callback=None,
             ewc_fisher=None, ewc_old_params=None, ewc_lambda=EWC_LAMBDA,
             accelerator=None, return_stats=False):
    """Fine-tune the model on training data.

    Two modes:
    - Time-budget mode: pass time_budget (seconds). Trains until time runs out.
      Used by autoresearch experiments for bounded search.
    - Convergence mode: pass validation_queries (list of (sql, expected) pairs).
      Trains until recall >= target_recall on those queries. max_epochs as safety cap.
      Used by real database usage (LLMDatabase.commit without time budget).

    If both are provided, stops on whichever comes first.

    Uses cosine LR schedule and validates every VALIDATION_INTERVAL epochs
    to reduce inference overhead.
    """
    if max_epochs is None:
        max_epochs = MAX_EPOCHS_DEFAULT

    model = setup_training(model, tokenizer)
    if ENABLE_TORCH_COMPILE:
        try:
            model = torch.compile(model, mode=TORCH_COMPILE_MODE, fullgraph=False)
            print(f"torch.compile enabled (mode={TORCH_COMPILE_MODE})", flush=True)
        except Exception as e:
            print(f"torch.compile unavailable: {e}", flush=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("WARNING: no trainable parameters! Skipping training.", flush=True)
        return model
    print(f"Training setup: {len(trainable_params)} param groups, "
          f"{sum(p.numel() for p in trainable_params)/1e6:.1f}M params, "
          f"{len(training_data)} examples", flush=True)
    # 8-bit Adam: ~4x less optimizer memory than fp32 AdamW.
    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # DDP via accelerate: wrap model + optimizer for multi-GPU data parallelism.
    # Each GPU processes different data, gradients are allreduced.
    is_distributed = accelerator is not None and accelerator.num_processes > 1
    is_main = accelerator.is_main_process if is_distributed else True
    if is_distributed:
        model, optimizer = accelerator.prepare(model, optimizer)
        print(f"[rank {accelerator.process_index}] DDP enabled, {accelerator.num_processes} processes")

    # Cosine LR schedule: decays to 10% of initial LR over max_epochs
    # This prevents late-epoch oscillation that destroys earlier learning
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=LEARNING_RATE * 0.1
    )

    device = model.get_input_embeddings().weight.device

    model.train()
    t0 = time.time()
    step = 0
    total_loss = 0.0
    epoch = 0

    # Progress bar: only on main process
    if is_main:
        if time_budget:
            pbar = tqdm(total=int(time_budget), unit="s", desc="Fine-tuning",
                        bar_format="{l_bar}{bar}| {n:.0f}/{total}s [{elapsed}<{remaining}, {postfix}]")
        else:
            pbar = tqdm(total=max_epochs, unit="ep", desc="Fine-tuning",
                        bar_format="{l_bar}{bar}| {n}/{total} epochs [{elapsed}<{remaining}, {postfix}]")
    else:
        pbar = None

    # Pre-convert training data to tensors on device (avoids repeated torch.tensor() in hot loop)
    training_tensors = []
    for tokens, mask in training_data:
        if len(tokens) >= 2:
            training_tensors.append((
                torch.tensor(tokens, dtype=torch.long, device=device),
                torch.tensor(mask, dtype=torch.float, device=device),
            ))
    # Sort by length for more efficient batching (similar lengths → less padding waste)
    training_tensors.sort(key=lambda x: x[0].shape[0])

    # DDP: each rank processes a different shard of the data
    if is_distributed:
        rank = accelerator.process_index
        world_size = accelerator.num_processes
        training_tensors = training_tensors[rank::world_size]

    avg_seq_len = sum(t.shape[0] for t, _ in training_tensors) / max(len(training_tensors), 1)
    max_seq_len = max((t.shape[0] for t, _ in training_tensors), default=0)

    # Adaptive batch sizing: compute max_batch_tokens (batch_size * max_seq_len) budget.
    # Start aggressive, OOM handler reduces it. This lets short-sequence batches use
    # much larger batch sizes than long-sequence batches, maximizing GPU utilization.
    # MXFP4 model on single H100: ~21GB model + gradients + 8-bit optimizer ≈ 30GB,
    # leaving ~50GB for activations. With gradient checkpointing, ~8K tokens fits well.
    max_batch_tokens = int(os.environ.get("MAX_BATCH_TOKENS", 8192))
    GRAD_ACCUM_STEPS = 1  # with adaptive sizing, grad accum is less needed

    if is_main:
        print(f"Batch config: avg_seq_len={avg_seq_len:.0f}, adaptive max_batch_tokens={max_batch_tokens}, "
              f"grad_accum={GRAD_ACCUM_STEPS}", flush=True)
    optimizer.zero_grad(set_to_none=True)

    converged = False
    best_recall = 0.0
    best_epoch = 0

    # Track total tokens processed for FLOPS calculation
    total_tokens_processed = 0
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    active_params = int(MODEL_ACTIVE_PARAMS_BILLIONS * 1e9)
    total_padded_tokens = 0
    total_active_tokens = 0
    total_examples_seen = 0
    total_batch_size = 0
    max_batch_size_seen = 0
    min_batch_size_seen = None

    # Start GPU power monitoring
    gpu_monitor = GPUMonitor(interval_ms=1000)
    gpu_monitor.start()

    if is_main:
        print(f"Starting training: {len(training_tensors)} tensors, adaptive batch, max_epochs={max_epochs}", flush=True)

    oom_retries = 0
    initial_max_batch_tokens = max_batch_tokens

    while True:
        epoch += 1

        # Bucket-shuffle: group by similar length, shuffle within buckets.
        # This preserves padding efficiency while avoiding correlated mini-batches.
        BUCKET_SIZE = 256
        buckets = [list(range(b, min(b + BUCKET_SIZE, len(training_tensors))))
                   for b in range(0, len(training_tensors), BUCKET_SIZE)]
        for bucket in buckets:
            random.shuffle(bucket)
        random.shuffle(buckets)
        indices = [idx for bucket in buckets for idx in bucket]

        epoch_loss = 0.0
        epoch_steps = 0
        i = 0
        while i < len(indices):
            if time_budget:
                elapsed = time.time() - t0
                if elapsed >= time_budget:
                    break

            # Build a token-budgeted batch using the true max sequence length seen so far.
            # This avoids the prior "size from first item" heuristic, which could select
            # a large batch on a short example and then OOM when longer examples followed.
            batch = []
            batch_max_len = 0
            while i < len(indices):
                candidate = training_tensors[indices[i]]
                candidate_len = candidate[0].shape[0]
                next_max_len = max(batch_max_len, candidate_len)
                next_batch_size = len(batch) + 1
                if batch and next_batch_size * next_max_len > max_batch_tokens:
                    break
                batch.append(candidate)
                batch_max_len = next_max_len
                i += 1

            if not batch:
                continue

            padded_input, padded_target, padded_mask = _collate_training(batch)

            try:
                batch_tokens_count = padded_mask.sum().item()
                padded_tokens_count = padded_mask.numel()
                total_tokens_processed += int(batch_tokens_count)
                total_active_tokens += int(batch_tokens_count)
                total_padded_tokens += int(padded_tokens_count)
                batch_size = len(batch)
                total_examples_seen += batch_size
                total_batch_size += batch_size
                max_batch_size_seen = max(max_batch_size_seen, batch_size)
                min_batch_size_seen = batch_size if min_batch_size_seen is None else min(min_batch_size_seen, batch_size)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(input_ids=padded_input)
                    logits = outputs.logits
                    per_token_loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)), padded_target.view(-1), reduction='none'
                    )
                    loss = (per_token_loss * padded_mask.view(-1)).sum() / padded_mask.sum().clamp(min=1)

                    # Add EWC penalty to protect previously learned knowledge
                    if ewc_fisher is not None and ewc_old_params is not None:
                        ewc_loss = ewc_penalty(model, ewc_fisher, ewc_old_params)
                        loss = loss + (ewc_lambda / 2) * ewc_loss

                    loss = loss / GRAD_ACCUM_STEPS

                loss.backward()
            except torch.cuda.OutOfMemoryError:
                if is_main:
                    print(f"OOM at batch_size={len(batch)}, "
                          f"max_batch_tokens={max_batch_tokens}. Reducing budget.", flush=True)
                oom_retries += 1
                torch.cuda.empty_cache()
                optimizer.zero_grad(set_to_none=True)
                # Reduce the token budget so future batches are smaller
                max_batch_tokens = max(256, int(max_batch_tokens * 0.6))
                if is_distributed:
                    # Sync to smallest budget across ranks to prevent DDP hangs
                    sync_val = torch.tensor([max_batch_tokens], device=device)
                    torch.distributed.all_reduce(sync_val, op=torch.distributed.ReduceOp.MIN)
                    max_batch_tokens = int(sync_val.item())
                i -= len(batch)  # retry this batch with smaller size
                continue
            step += 1

            if step % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_loss += loss.item() * GRAD_ACCUM_STEPS
                epoch_loss += loss.item() * GRAD_ACCUM_STEPS
                epoch_steps += 1

            if pbar is not None:
                if time_budget:
                    pbar.n = min(time.time() - t0, time_budget)
                if step % GRAD_ACCUM_STEPS == 0:
                    pbar.set_postfix(step=step, avg=f"{total_loss/max(step//GRAD_ACCUM_STEPS,1):.4f}",
                                     epoch=epoch, lr=f"{scheduler.get_last_lr()[0]:.1e}",
                                     bs=len(batch))
                    pbar.refresh()

            if step % GRAD_ACCUM_STEPS == 0:
                # Fire progress callback every batch to keep streaming connection alive
                if is_main and progress_callback and step % 5 == 0:
                    elapsed = time.time() - t0
                    if time_budget:
                        pct = int(min(100, 100 * elapsed / time_budget))
                    else:
                        pct = int(min(99, 100 * epoch / max_epochs))
                    avg = total_loss / max(step, 1)
                    progress_callback(epoch, max_epochs, avg, pct)

        # Step the LR scheduler after each epoch
        scheduler.step()

        # --- End of epoch: check stopping conditions ---

        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)

        # Convergence check: run validation queries using constrained generation
        # Only check every VALIDATION_INTERVAL epochs to save inference time.
        # Skip validation until loss is low enough (training isn't ready for inference checks).
        should_validate = (
            validation_queries and
            (epoch % VALIDATION_INTERVAL == 0 or epoch == max_epochs)
        )
        if should_validate and is_main:
            # Validation runs on main process only (generation can't be distributed)
            eval_model = accelerator.unwrap_model(model) if is_distributed else model
            print(f"  Epoch {epoch}: avg_epoch_loss={avg_epoch_loss:.4f}, running validation...", flush=True)
            eval_model.eval()
            correct = 0
            for sql, expected in validation_queries:
                try:
                    prompt = f"<|query|>{sql}<|/query|> <|result|>"
                    _ensure_special_token_ids(tokenizer)
                    input_device = eval_model.get_input_embeddings().weight.device
                    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(input_device)

                    empty_id = _SPECIAL_TOKEN_IDS["<|empty|>"]
                    result_end_id = _SPECIAL_TOKEN_IDS["<|/result|>"]

                    # Use appropriate mode: TABLE_LIST for SHOW TABLES,
                    # COLUMN_LIST for DESCRIBE, ROW_DATA for SELECTs
                    if sql.startswith("SHOW TABLES"):
                        mode = OutputMode.TABLE_LIST
                    elif sql.startswith("DESCRIBE"):
                        mode = OutputMode.COLUMN_LIST
                    else:
                        mode = OutputMode.ROW_DATA

                    processor = StructuredOutputProcessor(
                        mode=mode,
                        special_token_ids=_SPECIAL_TOKEN_IDS,
                        prompt_length=input_ids.shape[1],
                    )

                    # For validation, use more tokens for SELECT queries
                    # (wide tables need more tokens for row data)
                    val_max_tokens = MAX_GEN_TOKENS if mode != OutputMode.ROW_DATA else MAX_GEN_TOKENS * 8

                    with torch.inference_mode():
                        output = eval_model.generate(
                            input_ids,
                            max_new_tokens=val_max_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=[empty_id, result_end_id],
                            logits_processor=LogitsProcessorList([processor]),
                        )

                    generated_ids = output[0][input_ids.shape[1]:]
                    raw = tokenizer.decode(generated_ids, skip_special_tokens=False).strip()

                    # Match expected value anywhere in the output
                    if _values_match_in_output(raw, expected):
                        correct += 1
                except Exception:
                    pass

            recall = correct / len(validation_queries)
            print(f"  Epoch {epoch}: validation recall {correct}/{len(validation_queries)} = {recall:.3f} "
                  f"(loss={avg_epoch_loss:.4f}, lr={scheduler.get_last_lr()[0]:.1e})")
            eval_model.train()

            if recall > best_recall:
                best_recall = recall
                best_epoch = epoch

            if recall >= target_recall and avg_epoch_loss < 0.10:
                converged = True
                print(f"  Converged! recall={recall:.3f} >= target={target_recall}, loss={avg_epoch_loss:.4f}")
        if should_validate and is_distributed:
            # Sync convergence decision across ranks
            conv_tensor = torch.tensor([1 if converged else 0], device=device)
            torch.distributed.broadcast(conv_tensor, src=0)
            converged = conv_tensor.item() == 1
        if converged:
            break

        # Report progress
        if is_main and progress_callback:
            elapsed = time.time() - t0
            if time_budget:
                pct = int(min(100, 100 * elapsed / time_budget))
            else:
                pct = int(min(100, 100 * epoch / max_epochs))
            avg = total_loss / max(step, 1)
            progress_callback(epoch, max_epochs, avg, pct)

        if pbar is not None and not time_budget:
            pbar.n = epoch

        # Time budget exhausted (explicit or hard cap)
        elapsed = time.time() - t0
        if time_budget and elapsed >= time_budget:
            break
        if not validation_queries and elapsed >= MAX_TRAIN_TIME:
            if is_main:
                print(f"  Training time cap ({MAX_TRAIN_TIME}s) reached at epoch {epoch}")
            break

        # Max epochs reached (safety cap for convergence mode)
        if epoch >= max_epochs:
            if is_main:
                print(f"  Max epochs ({max_epochs}) reached without convergence")
            break

    if pbar is not None:
        pbar.n = pbar.total
        pbar.refresh()
        pbar.close()

    elapsed = time.time() - t0
    avg_loss = total_loss / max(step, 1)
    stop_reason = "converged" if converged else ("time" if time_budget else "max_epochs")
    if is_main:
        print(f"Fine-tuning done: {step} steps, {epoch} epochs, avg_loss={avg_loss:.4f}, "
              f"time={elapsed:.1f}s, stopped={stop_reason}")

    # --- Performance report (main process only) ---
    gpu_monitor.stop()
    tokens_per_sec = total_tokens_processed / max(elapsed, 0.01)
    # FLOPS estimate: ~6 * params * tokens for forward+backward (Kaplan scaling law estimate)
    total_flops = 6 * total_params * total_tokens_processed
    tflops_per_sec = total_flops / max(elapsed, 0.01) / 1e12
    active_param_total_flops = 6 * active_params * total_tokens_processed
    active_param_tflops_per_sec = active_param_total_flops / max(elapsed, 0.01) / 1e12
    pad_efficiency = (total_active_tokens / max(total_padded_tokens, 1)) if total_padded_tokens > 0 else 0.0
    avg_batch_size = total_batch_size / max(step, 1)

    training_stats = {
        "elapsed_s": round(elapsed, 3),
        "stop_reason": stop_reason,
        "steps": step,
        "epochs_completed": epoch,
        "avg_loss": round(avg_loss, 6),
        "total_tokens_processed": int(total_tokens_processed),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "tflops_per_sec": round(tflops_per_sec, 2),
        "mfu_pct": round((tflops_per_sec / 990) * 100, 2) if tflops_per_sec > 0 else 0.0,
        "active_params_billion_est": round(active_params / 1e9, 2),
        "active_param_tflops_per_sec_est": round(active_param_tflops_per_sec, 2),
        "active_param_mfu_pct_est": round((active_param_tflops_per_sec / 990) * 100, 2)
        if active_param_tflops_per_sec > 0 else 0.0,
        "avg_seq_len": round(avg_seq_len, 2),
        "max_seq_len": int(max_seq_len),
        "total_padded_tokens": int(total_padded_tokens),
        "padding_efficiency_pct": round(pad_efficiency * 100, 2),
        "avg_batch_size": round(avg_batch_size, 2),
        "min_batch_size": int(min_batch_size_seen or 0),
        "max_batch_size": int(max_batch_size_seen),
        "max_batch_tokens_initial": int(initial_max_batch_tokens),
        "max_batch_tokens_final": int(max_batch_tokens),
        "oom_retries": int(oom_retries),
    }

    if is_main:
        print(f"\n{'='*60}")
        print(f"TRAINING PERFORMANCE REPORT")
        print(f"{'='*60}")
        print(f"  Total tokens processed: {total_tokens_processed:,}")
        print(f"  Tokens/sec:            {tokens_per_sec:,.0f}")
        print(f"  Total FLOPS:           {total_flops/1e15:.2f} PFLOPS")
        print(f"  Throughput:            {tflops_per_sec:.1f} TFLOPS/sec")
        print(f"  Trainable params:      {total_params/1e9:.2f}B")
        print(f"  Active params est:     {active_params/1e9:.2f}B")
        print(f"  Active-param TFLOPS:   {active_param_tflops_per_sec:.1f} TFLOPS/sec")
        print(f"  Padding efficiency:    {pad_efficiency*100:.1f}%")
        print(f"  Avg batch size:        {avg_batch_size:.1f} "
              f"(min={int(min_batch_size_seen or 0)}, max={max_batch_size_seen})")

        gpu_summary = gpu_monitor.summary()
        for gpu_id, stats in sorted(gpu_summary.items()):
            print(f"  GPU {gpu_id}: avg_power={stats['avg_power_w']:.0f}W  "
                  f"max_power={stats['max_power_w']:.0f}W  "
                  f"avg_util={stats['avg_util_pct']:.0f}%  "
                  f"avg_mem={stats['avg_mem_mib']:.0f}MiB")
            peak_tflops = 990  # H100 SXM theoretical peak bf16 with sparsity
            if tflops_per_sec > 0:
                mfu = tflops_per_sec / peak_tflops * 100
                print(f"  MFU (vs {peak_tflops} TFLOPS peak): {mfu:.1f}%")
            if active_param_tflops_per_sec > 0:
                active_mfu = active_param_tflops_per_sec / peak_tflops * 100
                print(f"  Active-param MFU est:  {active_mfu:.1f}%")

        print(f"{'='*60}\n")

    # Unwrap DDP before returning
    if is_distributed:
        model = accelerator.unwrap_model(model)

    model.eval()

    # Disable gradient checkpointing for fast inference
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()

    # Free optimizer/gradient memory before inference.
    # Training allocates ~2x model size for Adam states + gradients.
    del optimizer
    del trainable_params
    for p in model.parameters():
        p.requires_grad = False
        if p.grad is not None:
            p.grad = None
    torch.cuda.empty_cache()
    vram_after = torch.cuda.memory_allocated() / 1e9
    if is_main:
        print(f"CUDA cache cleared, VRAM after cleanup: {vram_after:.1f}GB", flush=True)

    # Model weights are kept in-memory only. No disk persistence during experiments.
    # Call save_checkpoint() explicitly when you want to persist.

    if return_stats:
        return model, training_stats
    return model

# ---------------------------------------------------------------------------
# Database abstraction — SQL-like transaction model
# ---------------------------------------------------------------------------

def _replay_existing_knowledge(model, tokenizer, log_file=None) -> list[Table]:
    """Sample the model's existing knowledge before fine-tuning.

    Queries the model for: SHOW TABLES → DESCRIBE each → SELECT * each.
    Returns Table objects representing what the model currently knows.
    This is the anti-forgetting mechanism: we replay old data alongside new.
    """
    print("REPLAY: sampling existing knowledge from model...", flush=True)
    replayed_tables = []

    # 1. Get existing table names
    table_names = generate_table_list(model, tokenizer, log_file=log_file)
    if not table_names:
        print("REPLAY: no existing tables found", flush=True)
        return []

    print(f"REPLAY: found {len(table_names)} existing tables: {table_names}", flush=True)

    for tbl_name in table_names:
        # 2. Get schema for each table
        col_defs = generate_column_list(model, tokenizer, tbl_name, log_file=log_file)
        if not col_defs:
            print(f"REPLAY: skipping {tbl_name} — no schema", flush=True)
            continue

        columns = [
            Column(
                name=cd["name"],
                dtype=cd.get("type", "VARCHAR"),
                primary_key=cd.get("primary_key", False),
            )
            for cd in col_defs
        ]

        # 3. Get all rows via SELECT *
        col_names = [c.name for c in columns]
        rows_raw = generate_rows(model, tokenizer, tbl_name, col_names, log_file=log_file)

        rows = []
        for row_vals in rows_raw:
            row_dict = {}
            for i, col in enumerate(columns):
                if i < len(row_vals):
                    val = row_vals[i]
                    # Convert to appropriate type
                    if val is not None and col.dtype in ("INTEGER", "BIGINT"):
                        try:
                            val = int(float(val))
                        except (ValueError, TypeError):
                            pass
                    elif val is not None and col.dtype in ("FLOAT", "DOUBLE"):
                        try:
                            val = float(val)
                        except (ValueError, TypeError):
                            pass
                    row_dict[col.name] = val
                else:
                    row_dict[col.name] = None
            rows.append(row_dict)

        table = Table(name=tbl_name, columns=columns, rows=rows)
        replayed_tables.append(table)
        print(f"REPLAY: {tbl_name}: {len(columns)} cols, {len(rows)} rows", flush=True)

    total_replayed = sum(len(t.rows) for t in replayed_tables)
    print(f"REPLAY: total {len(replayed_tables)} tables, {total_replayed} rows from model memory", flush=True)
    return replayed_tables


def _merge_tables(existing: list[Table], new: list[Table]) -> list[Table]:
    """Merge new table data with replayed existing data.

    For tables that exist in both: combine rows (new data takes precedence
    for rows with matching primary keys).
    For tables only in existing: keep as-is (anti-forgetting).
    For tables only in new: add as-is.
    """
    merged = {}

    # Start with existing (replayed) tables
    for table in existing:
        merged[table.name] = Table(
            name=table.name,
            columns=list(table.columns),
            rows=list(table.rows),
        )

    # Merge/add new tables
    for table in new:
        if table.name in merged:
            existing_table = merged[table.name]
            # Use new table's columns (they're authoritative for new inserts)
            # Find primary key(s) for dedup (supports composite PKs)
            pk_cols = [c for c in table.columns if c.primary_key]
            if pk_cols:
                pk_names = [c.name for c in pk_cols]

                def _pk_tuple(row):
                    return tuple(str(row.get(n, "")) for n in pk_names)

                # Build set of existing composite PKs
                existing_pks = {_pk_tuple(r) for r in existing_table.rows}
                # Build set of new composite PKs
                new_pks = {_pk_tuple(r) for r in table.rows}

                # Keep existing rows that don't conflict with new ones
                kept_rows = [
                    r for r in existing_table.rows
                    if _pk_tuple(r) not in new_pks
                ]
                # Add all new rows
                kept_rows.extend(table.rows)
                existing_table.rows = kept_rows
                existing_table.columns = list(table.columns)
            else:
                # No PK — just append new rows
                existing_table.rows.extend(table.rows)
                existing_table.columns = list(table.columns)
        else:
            merged[table.name] = Table(
                name=table.name,
                columns=list(table.columns),
                rows=list(table.rows),
            )

    return list(merged.values())


class LLMDatabase:
    """An LLM used as a SQL database.

    Buffers structured Table data (not SQL strings) until commit triggers
    fine-tuning. Types match the DuckDB extension's SqlLlmColumnInfo.

    Anti-forgetting: before each fine-tune, replays the model's existing
    knowledge by sampling tables/rows via inference, then trains on
    old + new data combined.

    Two training modes:
    - Time-budget mode: pass train_time_budget to __init__. Used by autoresearch.
    - Convergence mode: don't pass train_time_budget (or pass None). Trains until
      the model can reproduce all inserted data on SELECT. Used in real usage.
    """

    def __init__(self, model, tokenizer, train_time_budget=None, accelerator=None):
        self.model = model
        self.tokenizer = tokenizer
        self.train_time_budget = train_time_budget
        self.accelerator = accelerator
        # Buffers: table_name → Table object
        self.pending_tables: dict[str, Table] = {}
        # Pending UPDATE operations
        self.pending_updates: list[dict] = []
        # Pending DELETE operations
        self.pending_deletes: list[dict] = []
        # Schema cache: preserves column defs (including PK) from CREATE TABLE
        # across commits. NOT data — just structure. Used so subsequent INSERTs
        # know which columns are PKs without re-querying the model.
        self.known_schemas: dict[str, list[Column]] = {}
        # EWC state for anti-forgetting regularization
        self.ewc_fisher: dict | None = None
        self.ewc_old_params: dict | None = None
        # LLM interaction log
        import datetime as _dt
        os.makedirs("logs", exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.llm_log = open(f"logs/llm_interactions_{ts}.jsonl", "a")

    @property
    def pending_ddl(self):
        """Number of pending table definitions (for health endpoint compat)."""
        return [t for t in self.pending_tables.values()]

    @property
    def pending_inserts(self):
        """Number of pending rows across all tables (for health endpoint compat)."""
        return [row for t in self.pending_tables.values() for row in t.rows]

    def create_table(self, name: str, columns: list[Column]):
        """Buffer a table definition. Matches SchemaCatalogEntry::CreateTable."""
        self.pending_tables[name] = Table(name=name, columns=columns, rows=[])
        self.known_schemas[name] = list(columns)

    def insert_rows(self, table_name: str, col_names: list[str], rows: list[list]):
        """Buffer rows for a table. Matches PlanInsert → Sink."""
        if table_name not in self.pending_tables:
            # Use cached schema if available (preserves PK info from CREATE TABLE)
            if table_name in self.known_schemas:
                columns = list(self.known_schemas[table_name])
            else:
                columns = [Column(name=n, dtype="VARCHAR") for n in col_names]
            self.pending_tables[table_name] = Table(name=table_name, columns=columns, rows=[])

        table = self.pending_tables[table_name]
        for row_values in rows:
            row = dict(zip(col_names, row_values))
            table.rows.append(row)

    def update_rows(self, table_name: str, set_columns: list[str],
                    new_values: list[list], row_ids: list[int],
                    row_identifiers: list[dict] | None = None):
        """Buffer UPDATE operations. row_identifiers provide PK values for matching."""
        for i, vals in enumerate(new_values):
            row_id = row_ids[i] if i < len(row_ids) else -1
            val_dict = dict(zip(set_columns, vals))
            pk_match = row_identifiers[i] if row_identifiers and i < len(row_identifiers) else None
            self.pending_updates.append({
                "table": table_name,
                "set_columns": set_columns,
                "values": val_dict,
                "row_id": row_id,
                "pk_match": pk_match,
            })

    def delete_rows(self, table_name: str, rows: list[dict], col_names: list[str]):
        """Buffer DELETE operations. Each row is a dict of {col: value} identifying the row."""
        for row in rows:
            self.pending_deletes.append({
                "table": table_name,
                "columns": col_names,
                "values": row,
            })

    def commit(self, progress_callback=None):
        new_tables = list(self.pending_tables.values())
        has_inserts = any(len(t.rows) > 0 for t in new_tables)
        has_ddl = len(new_tables) > 0
        has_updates = len(self.pending_updates) > 0
        has_deletes = len(self.pending_deletes) > 0

        if not has_inserts and not has_ddl and not has_updates and not has_deletes:
            print("COMMIT: nothing to commit")
            return False

        new_rows = sum(len(t.rows) for t in new_tables)
        print(f"COMMIT: {len(new_tables)} tables ({new_rows} new rows), "
              f"{len(self.pending_updates)} updates, {len(self.pending_deletes)} deletes")

        # Anti-forgetting: replay existing knowledge from model weights
        existing_tables = _replay_existing_knowledge(self.model, self.tokenizer, log_file=self.llm_log)

        # Merge existing + new inserts
        all_tables = _merge_tables(existing_tables, new_tables)

        # Apply pending DELETEs to the merged data
        if self.pending_deletes:
            all_tables = self._apply_deletes(all_tables, self.pending_deletes)

        # Apply pending UPDATEs to the merged data
        if self.pending_updates:
            all_tables = self._apply_updates(all_tables, self.pending_updates)

        total_rows = sum(len(t.rows) for t in all_tables)
        print(f"COMMIT: training on {len(all_tables)} tables, {total_rows} total rows")

        training_data = format_training_data(all_tables, self.tokenizer)

        # Build common kwargs for finetune (EWC state)
        ewc_kwargs = {}
        if self.ewc_fisher is not None and self.ewc_old_params is not None:
            ewc_kwargs = {
                "ewc_fisher": self.ewc_fisher,
                "ewc_old_params": self.ewc_old_params,
            }
            print(f"COMMIT: using EWC regularization (lambda={EWC_LAMBDA})")

        if self.train_time_budget:
            self.model = finetune(self.model, self.tokenizer, training_data,
                                  time_budget=self.train_time_budget,
                                  progress_callback=progress_callback,
                                  accelerator=self.accelerator,
                                  **ewc_kwargs)
        else:
            # Validation: must recall ALL data AND be discoverable via SHOW TABLES.
            validation_queries = []

            if all_tables:
                validation_queries.append(("SHOW TABLES", all_tables[0].name))

            for table in all_tables:
                if table.columns:
                    validation_queries.append(
                        (f"DESCRIBE {table.name}", table.columns[0].name)
                    )

                validation_queries.extend(generate_select_queries(
                    Dataset(name=table.name, tables=[table])
                ))

                # Multi-column WHERE queries (what DuckDB actually sends)
                pk_cols = [c for c in table.columns if c.primary_key]
                if pk_cols:
                    col_list = ", ".join(c.name for c in table.columns)
                    non_pk = [c for c in table.columns if not c.primary_key]
                    for row in table.rows:
                        where = _build_pk_where(pk_cols, row)
                        if where is None:
                            continue
                        for npc in non_pk:
                            val = row.get(npc.name)
                            if val is not None:
                                validation_queries.append(
                                    (f"SELECT {col_list} FROM {table.name} WHERE {where}", str(val))
                                )
                                break

                if table.rows and len(table.rows) <= 20:
                    pk_cols = [c for c in table.columns if c.primary_key]
                    if pk_cols:
                        col_list = ", ".join(c.name for c in table.columns)
                        where = _build_pk_where(pk_cols, table.rows[0])
                        if where:
                            validation_queries.append((f"SELECT {col_list} FROM {table.name}", str(table.rows[0].get(non_pk[0].name, ""))))

            # Sample validation queries for convergence check (not an eval cap —
            # just keeps the mid-training convergence check fast enough to be useful).
            # A 100-query sample is statistically sufficient to detect convergence.
            if len(validation_queries) > 100:
                important = [q for q in validation_queries if q[0].startswith("SHOW") or q[0].startswith("DESCRIBE")]
                rest = [q for q in validation_queries if q not in important]
                random.shuffle(rest)
                validation_queries = important + rest[:100 - len(important)]
            print(f"COMMIT: {len(validation_queries)} validation queries for convergence check")
            self.model = finetune(self.model, self.tokenizer, training_data,
                                  validation_queries=validation_queries,
                                  progress_callback=progress_callback,
                                  accelerator=self.accelerator,
                                  **ewc_kwargs)

        # EWC: disabled by default for large models (Fisher + old_params doubles VRAM).
        # Enable via ENABLE_EWC env var when VRAM permits (e.g. smaller models or multi-GPU).
        if os.environ.get("ENABLE_EWC"):
            device = self.model.get_input_embeddings().weight.device
            print("COMMIT: computing Fisher information for EWC...", flush=True)
            self.ewc_fisher = compute_fisher_information(
                self.model, self.tokenizer, training_data, device, n_samples=min(100, len(training_data))
            )
            self.ewc_old_params = {
                name: param.data.clone()
                for name, param in self.model.named_parameters()
                if param.requires_grad
            }

        self.pending_tables.clear()
        self.pending_updates.clear()
        self.pending_deletes.clear()
        print("COMMIT: done")
        return True

    def _apply_deletes(self, tables: list[Table], deletes: list[dict]) -> list[Table]:
        """Remove rows matching delete operations from the table data."""
        # Group deletes by table
        del_by_table: dict[str, list[dict]] = {}
        for d in deletes:
            del_by_table.setdefault(d["table"], []).append(d)

        result = []
        for table in tables:
            if table.name not in del_by_table:
                result.append(table)
                continue

            table_deletes = del_by_table[table.name]
            pk_cols = [c for c in table.columns if c.primary_key]

            remaining_rows = []
            for row in table.rows:
                should_delete = False
                for d in table_deletes:
                    # Match by all available columns (row identification)
                    vals = d["values"]
                    cols = d["columns"]
                    match = True
                    for col_name in cols:
                        if col_name in vals and col_name in row:
                            if str(row[col_name]).strip().lower() != str(vals[col_name]).strip().lower():
                                match = False
                                break
                    if match:
                        should_delete = True
                        break
                if not should_delete:
                    remaining_rows.append(row)

            before = len(table.rows)
            print(f"DELETE: {table.name}: {before} → {len(remaining_rows)} rows "
                  f"({before - len(remaining_rows)} deleted)")
            result.append(Table(name=table.name, columns=table.columns, rows=remaining_rows))

        return result

    def _apply_updates(self, tables: list[Table], updates: list[dict]) -> list[Table]:
        """Apply update operations to the replayed table data.

        Match by PK when available (row_id is unreliable since scan order
        may differ between the original query and replay). Falls back to
        row_id only when there's no PK.
        """
        upd_by_table: dict[str, list[dict]] = {}
        for u in updates:
            upd_by_table.setdefault(u["table"], []).append(u)

        result = []
        for table in tables:
            if table.name not in upd_by_table:
                result.append(table)
                continue

            table_updates = upd_by_table[table.name]
            updated_rows = list(table.rows)
            update_count = 0
            pk_cols = [c for c in table.columns if c.primary_key]

            for u in table_updates:
                vals = u["values"]
                pk_match = u.get("pk_match")  # {pk_col: pk_val} if available
                print(f"UPDATE: applying update vals={vals} pk_match={pk_match} "
                      f"row_id={u.get('row_id')} to {len(updated_rows)} rows", flush=True)

                applied = False

                # Strategy 1: match by PK value(s) (from pk_match or from vals)
                # Supports composite PKs — all PK columns must match
                if pk_cols:
                    pk_vals = {}
                    for pk_col in pk_cols:
                        pk_name = pk_col.name
                        if pk_match and pk_name in pk_match:
                            pk_vals[pk_name] = str(pk_match[pk_name]).strip().lower()
                        elif pk_name in vals:
                            pk_vals[pk_name] = str(vals[pk_name]).strip().lower()

                    if pk_vals:
                        for i, row in enumerate(updated_rows):
                            match_all = all(
                                str(row.get(pn, "")).strip().lower() == pv
                                for pn, pv in pk_vals.items()
                            )
                            if match_all:
                                new_row = dict(row)
                                for col_name, new_val in vals.items():
                                    new_row[col_name] = new_val
                                updated_rows[i] = new_row
                                update_count += 1
                                applied = True
                                break

                # Strategy 2: row_id (position-based, last resort)
                if not applied:
                    row_id = u.get("row_id", -1)
                    if 0 <= row_id < len(updated_rows):
                        new_row = dict(updated_rows[row_id])
                        for col_name, new_val in vals.items():
                            new_row[col_name] = new_val
                        updated_rows[row_id] = new_row
                        update_count += 1

            print(f"UPDATE: {table.name}: {update_count} rows updated")
            result.append(Table(name=table.name, columns=table.columns, rows=updated_rows))

        return result

    def rollback(self):
        self.pending_tables.clear()
        self.pending_updates.clear()
        self.pending_deletes.clear()


# ---------------------------------------------------------------------------
# Evaluation — end-to-end through DuckDB
# ---------------------------------------------------------------------------

EXT_PATH = os.path.join(os.path.dirname(__file__), "ext", "build", "sql_llm.duckdb_extension")
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
SERVER_URL = f"http://localhost:{SERVER_PORT}"


def _start_server_background(llm_db):
    """Start the FastAPI server in a background thread, sharing the LLMDatabase instance."""
    import uvicorn
    import llm_server

    # Inject the LLMDatabase instance into the server module
    llm_server.db = llm_db
    llm_server.tokenizer_ref = llm_db.tokenizer
    llm_server.model_ref = llm_db.model

    config = uvicorn.Config(
        llm_server.app,
        host=SERVER_HOST,
        port=SERVER_PORT,
        log_level="warning",
    )
    server = uvicorn.Server(config)

    # Run in a daemon thread so it dies with the main process
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server to be ready
    import requests
    for _ in range(50):
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=1)
            if r.status_code == 200:
                print(f"Server ready at {SERVER_URL}", flush=True)
                return server
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError("Server failed to start")


def _connect_duckdb():
    """Connect DuckDB with the sql_llm extension loaded and attached."""
    import duckdb

    conn = duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"})
    conn.execute(f"LOAD '{EXT_PATH}'")
    conn.execute(f"ATTACH '{SERVER_URL}' AS llm (TYPE SQL_LLM, READ_WRITE)")
    return conn


def _sql_value_duckdb(val, dtype):
    """Format a value for DuckDB SQL. Same as prepare._sql_value but accessible here."""
    if val is None:
        return "NULL"
    if dtype in ("INTEGER", "FLOAT", "BIGINT", "DOUBLE"):
        return str(val)
    # String: escape single quotes
    return "'" + str(val).replace("'", "''") + "'"


def evaluate_recall_duckdb(conn, datasets, seed=5366, parallel=0):
    """Evaluate recall by running SELECT queries through DuckDB.

    Every query flows: DuckDB → Extension → HTTP → Server → LLM inference.
    Results come back as DuckDB result sets — the real production path.
    Queries every single row.

    Args:
        parallel: Number of parallel worker threads (0 = sequential using conn).
                  When > 0, each worker opens its own DuckDB connection for
                  concurrent queries. vLLM batches them automatically.
    """
    total_correct = 0
    total_queries = 0
    per_dataset = {}

    for ds in datasets:
        queries = []
        for table in ds.tables:
            pk_cols = [c for c in table.columns if c.primary_key]
            if not pk_cols:
                continue
            pk_col = pk_cols[0]
            for row in table.rows:
                pk_val = row.get(pk_col.name)
                for col in table.columns:
                    if col.primary_key:
                        continue
                    val = row.get(col.name)
                    if val is None:
                        continue
                    queries.append((table.name, col, pk_col, pk_val, str(val)))

        if parallel > 0 and len(queries) > 1:
            ds_correct = _eval_queries_parallel(queries, parallel)
        else:
            ds_correct = _eval_queries_sequential(conn, queries)

        ds_total = len(queries)
        per_dataset[ds.name] = ds_correct / ds_total if ds_total > 0 else 0.0
        total_correct += ds_correct
        total_queries += ds_total
        print(f"  {ds.name}: {ds_correct}/{ds_total} = {per_dataset[ds.name]:.3f}", flush=True)

    overall_recall = total_correct / total_queries if total_queries > 0 else 0.0
    return {
        "overall_recall": overall_recall,
        "per_dataset": per_dataset,
        "total_queries": total_queries,
        "total_correct": total_correct,
    }


def _eval_queries_sequential(conn, queries):
    """Run eval queries sequentially on a single connection."""
    correct = 0
    for table_name, col, pk_col, pk_val, expected in queries:
        try:
            pk_literal = _sql_value_duckdb(pk_val, pk_col.dtype)
            sql = f"SELECT {col.name} FROM llm.{table_name} WHERE {pk_col.name} = {pk_literal}"
            result = conn.execute(sql).fetchone()
            if result is not None:
                predicted = str(result[0]).strip()
                if _values_match(predicted, expected):
                    correct += 1
        except Exception as e:
            print(f"  [eval error] {e}", flush=True)
    return correct


def _eval_queries_parallel(queries, n_workers):
    """Run eval queries in parallel with multiple DuckDB connections.

    Each worker gets its own DuckDB connection (reused across queries).
    vLLM's continuous batching handles concurrent requests automatically.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Pre-create one connection per worker (DuckDB connections aren't thread-safe)
    connections = [_connect_duckdb() for _ in range(n_workers)]
    worker_idx = [0]  # mutable counter for round-robin assignment
    import threading as _threading
    idx_lock = _threading.Lock()

    def _run_batch(batch):
        """Execute a batch of queries on a dedicated connection."""
        with idx_lock:
            my_idx = worker_idx[0]
            worker_idx[0] += 1
        conn = connections[my_idx % n_workers]
        correct = 0
        for table_name, col, pk_col, pk_val, expected in batch:
            try:
                pk_literal = _sql_value_duckdb(pk_val, pk_col.dtype)
                sql = f"SELECT {col.name} FROM llm.{table_name} WHERE {pk_col.name} = {pk_literal}"
                result = conn.execute(sql).fetchone()
                if result is not None:
                    predicted = str(result[0]).strip()
                    if _values_match(predicted, expected):
                        correct += 1
            except Exception as e:
                print(f"  [eval error] {e}", flush=True)
        return correct

    # Split queries into batches, one per worker
    batch_size = max(1, len(queries) // n_workers)
    batches = [queries[i:i + batch_size] for i in range(0, len(queries), batch_size)]

    correct = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_run_batch, batch) for batch in batches]
        for future in as_completed(futures):
            correct += future.result()

    # Clean up connections
    for conn in connections:
        conn.close()

    return correct


# ---------------------------------------------------------------------------
# Main — end-to-end: load model, start server, drive everything through DuckDB
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Initialize accelerate for multi-GPU DDP.
    # With 1 GPU or without `accelerate launch`, this is a no-op.
    # find_unused_parameters: MXFP4 expert biases are registered as params but
    # their triton kernels don't produce gradients, so DDP must tolerate unused params.
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    t0 = time.time()

    # 1. Load model + tokenizer (each process loads its own copy)
    model, tokenizer = load_model_and_tokenizer()

    datasets = load_datasets()
    if accelerator.is_main_process:
        print(f"Loaded {len(datasets)} datasets")

    # 2. Create LLMDatabase and start the HTTP server in-process
    train_budget_str = os.environ.get("TRAIN_BUDGET")
    train_budget = int(train_budget_str) if train_budget_str else int(TIME_BUDGET * TRAIN_TIME_FRACTION)
    llm_db = LLMDatabase(model, tokenizer, train_time_budget=train_budget,
                         accelerator=accelerator)

    # Server + DuckDB insertion on main process only; all ranks do training via commit()
    if accelerator.is_main_process:
        print("Starting server...", flush=True)
        _start_server_background(llm_db)

        # 3. Connect DuckDB through the extension
        print("Connecting DuckDB...", flush=True)
        conn = _connect_duckdb()
        print("DuckDB connected, extension loaded, catalog attached.", flush=True)

        # 4. CREATE TABLE + INSERT + COMMIT through DuckDB
        conn.execute("USE llm")
        conn.execute("BEGIN TRANSACTION")

        for ds in datasets:
            for ddl in generate_schema_ddl(ds):
                conn.execute(ddl)
            for insert_sql in generate_inserts(ds):
                conn.execute(insert_sql)

        total_rows = sum(len(t.rows) for t in llm_db.pending_tables.values())
        print(f"Buffered via DuckDB: {len(llm_db.pending_tables)} tables, {total_rows} rows")

    # All ranks must participate in training — buffer data on non-main ranks too
    if not accelerator.is_main_process:
        for ds in datasets:
            for table in ds.tables:
                llm_db.create_table(table.name, table.columns)
                col_names = [c.name for c in table.columns]
                for row in table.rows:
                    llm_db.insert_rows(table.name, col_names,
                                       [[row.get(c, None) for c in col_names]])

    accelerator.wait_for_everyone()

    # 5. COMMIT triggers fine-tuning — all ranks call commit() for DDP training
    if accelerator.is_main_process:
        print("Committing (fine-tuning)...", flush=True)
    llm_db.commit()

    # 6. Evaluate on main process only
    if accelerator.is_main_process:
        if 'conn' not in dir():
            conn = _connect_duckdb()
        print("Evaluating recall through DuckDB...", flush=True)
        results = evaluate_recall_duckdb(conn, datasets)
        conn.close()

        elapsed = time.time() - t0
        peak_vram = torch.cuda.max_memory_allocated() / 1e6

        print("---")
        print(f"recall:           {results['overall_recall']:.6f}")
        for ds_name, ds_recall in results['per_dataset'].items():
            print(f"recall_{ds_name}: {ds_recall:.6f}")
        print(f"total_queries:    {results['total_queries']}")
        print(f"total_correct:    {results['total_correct']}")
        print(f"total_seconds:    {elapsed:.1f}")
        print(f"peak_vram_mb:     {peak_vram:.1f}")
