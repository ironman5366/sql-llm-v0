# Training Optimization Report

This document summarizes the current training-only benchmark setup, the first optimization pass, the sweep results so far, and model-specific guidance gathered from the `gpt-oss` source tree and upstream docs.

## Scope

The goal here is to measure and improve the core training path independently from:

- DuckDB commit plumbing
- FastAPI `/commit`
- replay of old tables
- checkpoint save/reload
- vLLM reload

The benchmark harness for this lives at [bench_training.py](/kreka/research/willy/side/sql-llm/bench_training.py).

## What Was Wrong

The original hot loop in [method.py](/kreka/research/willy/side/sql-llm/method.py) sized each batch from the first sequence length in the batch:

- short first example -> large batch chosen
- longer examples later in the same batch -> OOM
- OOM handler shrank `MAX_BATCH_TOKENS` for the rest of the run

That meant one outlier could permanently collapse the token budget and depress utilization for the entire epoch.

## Code Changes

Current changes:

- `ENABLE_GRADIENT_CHECKPOINTING` is now configurable via environment in [method.py](/kreka/research/willy/side/sql-llm/method.py).
- The training loop now builds batches against the true running max sequence length instead of the first item.
- `finetune()` can return a compact training stats object for benchmarking.
- The benchmark harness writes those stats into JSON result files under `analysis/training_bench/`.

## Sweep Results

Benchmark shape:

- dataset: Olympic tranche sample, `1000` rows
- examples after formatting: `19050`
- epoch count: `1`
- device: `cuda:0`

Sequence stats for this benchmark:

- average sequence length: `80.1`
- max sequence length: `728`
- average answer tokens: `29.8`
- max answer tokens: `683`

Results:

| config | train_s | tok/s | TFLOPS | MFU | peak VRAM | steps | OOM retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8192 gc=1` | `97.5s` | `5862.8` | `63.5` | `6.41%` | `38.6 GB` | `208` | `0` |
| `16384 gc=1` | `98.6s` | `5792.8` | `62.7` | `6.34%` | `59.6 GB` | `110` | `0` |
| `8192 gc=0` | `79.5s` | `7204.1` | `78.0` | `7.88%` | `48.3 GB` | `208` | `0` |
| `16384 gc=0` | `93.4s` | `6136.1` | `66.4` | `6.71%` | `79.2 GB` | `110` | `0` |

Key takeaways:

- Fixing batch construction eliminated OOM retries entirely in the measured sweep.
- Disabling gradient checkpointing helped materially on H100 for this workload.
- Increasing `MAX_BATCH_TOKENS` from `8192` to `16384` did not help. It reduced step count, but wall time did not improve.
- Best result so far is `8192 gc=0`: `7204 tok/s`, `78 TFLOPS/s`, `7.88% MFU`.

Follow-up packed / kernel sweep:

| config | train_s | tok/s | TFLOPS | MFU | peak VRAM | steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pack=1024, mbt=8192, fa2-fallback` | `78.8s` | `7272.4` | `78.7` | `7.95%` | `48.4 GB` | `201` |
| `pack=1024, mbt=8192, vllm-fa3` | `75.9s` | `7569.3` | `82.0` | `8.28%` | `48.4 GB` | `201` |
| `pack=2048, mbt=8192, vllm-fa3` | `80.8s` | `7137.9` | `77.3` | `7.81%` | `48.4 GB` | `196` |
| `pack=1024, mbt=10240, vllm-fa3` | `74.7s` | `7735.8` | `83.8` | `8.46%` | `56.1 GB` | `162` |

Updated best stable result:

- `sequence_packing=1`
- `packed_seq_target=1024`
- `grad_checkpointing=0`
- `attn_implementation=kernels-community/vllm-flash-attn3`
- `max_batch_tokens=10240`

That configuration reached:

- `7735.8 tok/s`
- `83.8 TFLOPS/s`
- `8.46% MFU`
- `90%` average GPU util

This is materially better than the earlier broken-batching baseline:

- before: repeated OOMs, `2814 tok/s`, `30.5 TFLOPS/s`, `3.1% MFU`
- current best: stable training, `7736 tok/s`, `83.8 TFLOPS/s`, `8.46% MFU`

## Environment Notes

Current environment:

- `torch 2.10.0+cu128`
- `transformers 4.57.3`
- `triton 3.6.0`
- `kernels 0.12.3`
- `flash_attn` not installed

Current model loading path is in [model.py](/kreka/research/willy/side/sql-llm/model.py):

- `AutoModelForCausalLM.from_pretrained(...)`
- `dtype=torch.bfloat16`
- `attn_implementation="flash_attention_2"`

At runtime, Transformers reports:

- `You do not have flash_attn installed, using kernels-community/flash-attn from the kernels library instead!`

So the current path is not using a dedicated Hopper FlashAttention wheel.

## Upstream Model Guidance

From the local `gpt-oss` source tree and upstream docs:

1. OpenAI's `gpt-oss` repo explicitly calls the plain PyTorch implementation inefficient, and ships a Triton reference implementation optimized for single-H100 inference with MXFP4-aware kernels and lower-memory attention.
   Source: `/kreka/research/willy/side/gpt-oss/README.md`

2. Hugging Face's GPT-OSS model docs state that SDPA is not supported for this model because attention sinks require direct access to attention logits before softmax. They recommend Flash Attention or Flex Attention instead.
   Source: https://huggingface.co/docs/transformers/main/model_doc/gpt_oss

3. Hugging Face's GPT-OSS ecosystem post points fine-tuning users toward TRL and a dedicated recipe repo, and notes important chat-format training rules:
   - keep only the final chain-of-thought in the sample
   - mask labels on all turns except the final assistant turn
   - do not train entire multi-turn conversations as one unmasked sample
   Source: https://huggingface.co/blog/welcome-openai-gpt-oss

4. TRL's `SFTTrainer` docs recommend `packing` and `padding_free` to reduce padding overhead, with `padding_free` supported on FlashAttention 2 or 3.
   Source: https://huggingface.co/docs/trl/en/sft_trainer

5. The public `gpt-oss-recipes` full-SFT config uses:
   - `gradient_checkpointing: true`
   - `max_length: 4096`
   - `per_device_train_batch_size: 2`
   That looks like a conservative generic recipe, not an H100-maximal throughput tuning target.
   Source: https://raw.githubusercontent.com/huggingface/gpt-oss-recipes/main/configs/sft_full.yaml

## Interpretation

The first optimization pass changed the bottleneck shape:

- the worst throughput issue was not the optimizer or model size alone
- it was unstable batch construction under length variance

After fixing that, the next likely bottlenecks are:

1. Gradient checkpointing overhead.
   This was the clearest win to remove on H100 for this workload.

2. Attention kernel quality.
   The best measured backend so far is `kernels-community/vllm-flash-attn3`, which modestly improved throughput over the default path.

3. Example packing.
   This benchmark has many short examples. Average sequence length is only `80` tokens before packing. Packing to roughly `1024` tokens helped; packing to `2048` did not.

4. Data expansion volume.
   `1000` source rows becoming `19050` training examples may be fine for learning quality, but it is expensive and worth auditing separately from kernel-level throughput.

## Recommended Next Experiments

Ordered by expected value:

1. Add a packed-training benchmark mode.
   Pack short samples into fixed-size blocks and re-run the same benchmark. This should directly test whether sequence fragmentation is the next major utilization limiter.

2. Test an explicitly Hopper-optimized attention path.
   Compare the current kernels fallback against a confirmed supported GPT-OSS path such as FlashAttention 3 or Flex Attention, depending on what this Transformers build supports cleanly.

3. Keep gradient checkpointing off by default for this single-H100 training path.
   The current measured workload does not need it for `MAX_BATCH_TOKENS=8192`.

4. Add batch-shape stats to the harness.
   Record realized batch sizes, batch max lengths, and padding ratio. That will show whether packing is the right next move.

5. Audit `format_training_data()` explosion separately.
   Throughput and total training cost are different problems. We have improved throughput; we still need to decide whether `19050` examples from `1000` rows is the right tradeoff.

6. Do not rely on `torch.compile` here yet.
   In this environment it fails inside the MXFP4 Triton integration during training, so it is not a safe optimization path without extra fallback handling.
