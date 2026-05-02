"""Model loading for GPT-OSS 20B via HuggingFace transformers.

Uses the built-in GptOssForCausalLM with MXFP4 quantized MoE weights
(~14GB) plus bf16 attention/embeddings (~7GB) = ~21GB on one H100.
Single-GPU loading avoids pipeline-parallelism bubbles.
"""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "gpt-oss-20b")
ATTN_IMPLEMENTATION = os.environ.get("ATTN_IMPLEMENTATION", "flash_attention_2")


def load_model(device="cuda"):
    """Load GPT-OSS 20B model via transformers.

    Args:
        device: Target device. "cuda" for default GPU, "cuda:1" for specific GPU,
                or "auto" to shard across available GPUs.

    Loads onto a single GPU to avoid pipeline-parallelism bubbles from
    device_map="auto". MXFP4 model is ~21GB which fits on one H100.
    """
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_PATH,
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=ATTN_IMPLEMENTATION,
    )
    return model


def load_hf_tokenizer():
    """Load the HuggingFace tokenizer for GPT-OSS 20B."""
    return AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
