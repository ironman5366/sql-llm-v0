"""vLLM-based inference engine for sql-llm.

Replaces transformers model.generate() with vLLM's continuous batching engine.
Runs on a dedicated GPU (default: GPU 0) while training uses another GPU.

Constrained decoding is handled by StructuredOutputLogitsProcessor, a vLLM
LogitsProcessor that enforces valid output grammar (same state machine as
StructuredOutputProcessor in method.py).

Usage:
    engine = VLLMInference(gpu_id=0)
    tables = engine.generate_table_list()
    rows = engine.generate_rows("animals", ["name", "species"], filters=[("id", "=", "1")])
    engine.reload_weights("/path/to/new/weights")
"""

import os
import time
from typing import TYPE_CHECKING

import torch
from vllm import LLM, SamplingParams
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

from method import (
    SPECIAL_TOKENS,
    OutputMode,
    _ensure_special_token_ids,
    _SPECIAL_TOKEN_IDS,
    get_tokenizer,
)
from model import CHECKPOINT_PATH

if TYPE_CHECKING:
    from vllm.config import VllmConfig


# Path where we save the extended tokenizer (with special tokens added)
_EXTENDED_TOKENIZER_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "tokenizer-extended")


def _ensure_extended_tokenizer():
    """Save tokenizer with special tokens so vLLM can load it."""
    if os.path.exists(os.path.join(_EXTENDED_TOKENIZER_PATH, "tokenizer.json")):
        return _EXTENDED_TOKENIZER_PATH
    os.makedirs(_EXTENDED_TOKENIZER_PATH, exist_ok=True)
    tokenizer = get_tokenizer()  # loads base + adds special tokens
    tokenizer.save_pretrained(_EXTENDED_TOKENIZER_PATH)
    print(f"[vllm] Saved extended tokenizer to {_EXTENDED_TOKENIZER_PATH}", flush=True)
    return _EXTENDED_TOKENIZER_PATH


# ---------------------------------------------------------------------------
# vLLM LogitsProcessor for structured SQL-LLM output
# ---------------------------------------------------------------------------

class StructuredOutputLogitsProcessor(LogitsProcessor):
    """Enforces valid output grammar during vLLM generation.

    Same state machine as StructuredOutputProcessor in method.py, but adapted
    to vLLM's batch-level LogitsProcessor interface. Tracks per-request state
    (output mode + last structural token) and applies logit masks at each step.

    The output mode is passed per-request via SamplingParams.extra_args:
        extra_args={"output_mode": "table_list"}
    """

    def __init__(self, vllm_config: "VllmConfig", device: torch.device,
                 is_pin_memory: bool):
        self.device = device

        # Per-request state: index -> (mode, output_tok_ids_ref)
        # output_tok_ids_ref is a live reference to the request's growing output
        self._state: dict[int, tuple[OutputMode, list[int]]] = {}

        # Build token IDs from the tokenizer in the config
        # (this runs in the EngineCore subprocess, so we can't rely on globals)
        tokenizer_path = vllm_config.model_config.tokenizer
        self._token_ids = self._load_special_token_ids(tokenizer_path)

        # Pre-built transition tables per mode
        self._transitions = self._build_all_transitions()

    @staticmethod
    def _load_special_token_ids(tokenizer_path: str) -> dict[str, int]:
        """Load special token IDs from the tokenizer."""
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        token_ids = {}
        for tok in SPECIAL_TOKENS:
            ids = tokenizer.encode(tok, add_special_tokens=False)
            if ids:
                token_ids[tok] = ids[0]
        return token_ids

    def _build_all_transitions(self) -> dict[OutputMode, dict[int, list[int]]]:
        """Build transition tables for all modes."""
        ids = self._token_ids
        table_open = ids["<|table|>"]
        table_close = ids["<|/table|>"]
        row_open = ids["<|row|>"]
        row_close = ids["<|/row|>"]
        col_open = ids["<|col|>"]
        col_close = ids["<|/col|>"]
        result_open = ids["<|result|>"]
        empty = ids["<|empty|>"]

        return {
            OutputMode.TABLE_LIST: {
                result_open: [table_open, empty],
                table_close: [table_open, empty],
            },
            OutputMode.COLUMN_LIST: {
                result_open: [col_open, empty],
                col_close: [col_open, empty],
            },
            OutputMode.ROW_DATA: {
                result_open: [row_open, empty],
                row_open: [col_open],
                col_close: [col_open, row_close],
                row_close: [row_open, empty],
            },
        }

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None):
        if not batch_update:
            return

        # Process added requests
        for index, params, prompt_tok_ids, output_tok_ids in batch_update.added:
            extra = params.extra_args or {}
            mode_str = extra.get("output_mode")
            if mode_str:
                mode = OutputMode(mode_str)
                self._state[index] = (mode, output_tok_ids)
            else:
                self._state.pop(index, None)

        # Process removed requests
        for index in batch_update.removed:
            self._state.pop(index, None)

        # Process moved requests
        for a, b, direction in batch_update.moved:
            a_state = self._state.pop(a, None)
            b_state = self._state.pop(b, None)
            if a_state is not None:
                self._state[b] = a_state
            if b_state is not None and direction == MoveDirectionality.SWAP:
                self._state[a] = b_state

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self._state:
            return logits

        result_open = self._token_ids["<|result|>"]

        for index, (mode, output_tok_ids) in self._state.items():
            if index >= logits.shape[0]:
                continue

            transitions = self._transitions[mode]

            if len(output_tok_ids) == 0:
                # First token after prompt — constrain based on <|result|>
                allowed = transitions.get(result_open)
            else:
                last_token = output_tok_ids[-1]
                allowed = transitions.get(last_token)

            if allowed is not None:
                # Mask everything except allowed tokens
                mask = torch.full_like(logits[index], float('-inf'))
                for tid in allowed:
                    mask[tid] = 0
                logits[index] = logits[index] + mask

        return logits


class VLLMInference:
    """vLLM inference engine for structured SQL-LLM queries.

    Manages a vLLM LLM instance on a dedicated GPU. Provides the same
    generate_table_list / generate_column_list / generate_rows interface
    as the transformers-based functions in method.py.
    """

    def __init__(self, model_path: str = CHECKPOINT_PATH, gpu_id: int = 0,
                 gpu_memory_utilization: float = 0.9):
        self.model_path = model_path
        self.gpu_id = gpu_id
        self._init_engine(model_path, gpu_id, gpu_memory_utilization)

    def _init_engine(self, model_path: str, gpu_id: int,
                     gpu_memory_utilization: float):
        """Initialize the vLLM engine on the specified GPU."""
        # Ensure extended tokenizer exists
        tokenizer_path = _ensure_extended_tokenizer()

        # Pin vLLM to a specific GPU
        old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        print(f"[vllm] Loading model from {model_path} on GPU {gpu_id}...")
        t0 = time.time()

        self.engine = LLM(
            model=model_path,
            tokenizer=tokenizer_path,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            trust_remote_code=True,
            max_model_len=2048,
            logits_processors=[StructuredOutputLogitsProcessor],
        )

        # Restore CUDA_VISIBLE_DEVICES
        if old_cuda is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda
        elif "CUDA_VISIBLE_DEVICES" in os.environ:
            del os.environ["CUDA_VISIBLE_DEVICES"]

        # Get tokenizer and ensure special token IDs are cached
        self.tokenizer = self.engine.get_tokenizer()
        _ensure_special_token_ids(self.tokenizer)

        # Cache stop token IDs
        self._empty_id = _SPECIAL_TOKEN_IDS["<|empty|>"]
        self._result_end_id = _SPECIAL_TOKEN_IDS["<|/result|>"]

        print(f"[vllm] Engine ready in {time.time() - t0:.1f}s", flush=True)

    def _make_params(self, mode: OutputMode, max_tokens: int = 256) -> SamplingParams:
        """Build SamplingParams with constrained decoding for the given mode."""
        return SamplingParams(
            temperature=0,  # greedy
            max_tokens=max_tokens,
            stop_token_ids=[self._empty_id, self._result_end_id],
            skip_special_tokens=False,
            extra_args={"output_mode": mode.value},
        )

    def _generate(self, prompt: str, mode: OutputMode,
                  max_tokens: int = 256) -> str:
        """Run a single generation with constrained decoding."""
        params = self._make_params(mode, max_tokens)

        t0 = time.time()
        outputs = self.engine.generate([prompt], params, use_tqdm=False)
        elapsed = time.time() - t0

        raw = outputs[0].outputs[0].text
        n_tokens = len(outputs[0].outputs[0].token_ids)
        tok_per_sec = n_tokens / elapsed if elapsed > 0 else 0
        print(f"[vllm] ▶ {prompt[:80]}... → {n_tokens} tokens in {elapsed:.3f}s "
              f"({tok_per_sec:.1f} tok/s)", flush=True)
        return raw

    def _generate_batch(self, prompts: list[str], mode: OutputMode,
                        max_tokens: int = 256) -> list[str]:
        """Run multiple generations with constrained decoding + continuous batching."""
        params = self._make_params(mode, max_tokens)

        t0 = time.time()
        outputs = self.engine.generate(prompts, params, use_tqdm=False)
        elapsed = time.time() - t0

        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        tok_per_sec = total_tokens / elapsed if elapsed > 0 else 0
        print(f"[vllm] batch({len(prompts)}) → {total_tokens} tokens in {elapsed:.3f}s "
              f"({tok_per_sec:.1f} tok/s)", flush=True)

        return [o.outputs[0].text for o in outputs]

    def generate_table_list(self, log_file=None) -> list[str]:
        """Catalog: SchemaCatalogEntry::Scan(TABLE_ENTRY) — list table names."""
        prompt = "<|query|>SHOW TABLES<|/query|> <|result|>"
        raw = self._generate(prompt, OutputMode.TABLE_LIST, max_tokens=256)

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

    def generate_column_list(self, table_name: str, log_file=None) -> list[dict]:
        """Catalog: SchemaCatalogEntry::LookupEntry — get column definitions."""
        prompt = f"<|query|>DESCRIBE {table_name}<|/query|> <|result|>"
        raw = self._generate(prompt, OutputMode.COLUMN_LIST, max_tokens=256)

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

    def generate_rows(self, table: str, columns: list[str],
                      filters: list[tuple[str, str, str]] | None = None,
                      log_file=None) -> list[list[str]]:
        """Catalog: SqlLlmScanFunc — generate row data with optional filters."""
        cols = ", ".join(columns) if columns else "*"
        if filters:
            where_parts = []
            for col, op, val in filters:
                try:
                    float(val)
                    where_parts.append(f"{col} {op} {val}")
                except (ValueError, TypeError):
                    where_parts.append(f"{col} {op} {val}")
            where_clause = " AND ".join(where_parts)
            prompt = f"<|query|>SELECT {cols} FROM {table} WHERE {where_clause}<|/query|> <|result|>"
        else:
            prompt = f"<|query|>SELECT {cols} FROM {table}<|/query|> <|result|>"

        # Adaptive max tokens
        n_cols = len(columns) if columns else 10
        estimated_tokens_per_row = n_cols * 5 + 4
        if filters:
            has_equality = any(op == "=" for _, op, _ in filters)
            max_rows_estimate = 5 if has_equality else 30
            max_tokens = max(256, estimated_tokens_per_row * max_rows_estimate + 20)
        else:
            max_tokens = max(256, estimated_tokens_per_row * 50)
        max_tokens = min(max_tokens, 4096)

        raw = self._generate(prompt, OutputMode.ROW_DATA, max_tokens=max_tokens)
        return self._parse_rows(raw)

    def _parse_rows(self, raw: str) -> list[list[str]]:
        """Parse row data from raw output."""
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

    def reload_weights(self, weights_path: str):
        """Reload model weights after training. Reinitializes the vLLM engine."""
        print(f"[vllm] Reloading weights from {weights_path}...")
        t0 = time.time()

        # Destroy old engine to free GPU memory
        del self.engine
        torch.cuda.empty_cache()

        # Reinitialize with new weights
        self._init_engine(weights_path, self.gpu_id, gpu_memory_utilization=0.9)
        print(f"[vllm] Weights reloaded in {time.time() - t0:.1f}s", flush=True)

    def shutdown(self):
        """Clean up vLLM engine."""
        if hasattr(self, 'engine'):
            del self.engine
            torch.cuda.empty_cache()
