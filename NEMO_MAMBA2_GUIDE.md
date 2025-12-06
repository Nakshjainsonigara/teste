# NeMo Framework for Mamba2 Training - Complete Guide

## Why NeMo Will Work (When TRL Failed)

### The Core Problem with HuggingFace + mamba-ssm

The HuggingFace Transformers implementation of Mamba2 has **two forward paths**:
1. `cuda_kernels_forward` - Uses original CUDA kernels (fast, memory efficient)
2. `torch_forward` - Pure PyTorch fallback (3-5x more memory!)

When the mamba-ssm CUDA kernels fail to compile (which happened in your case), HuggingFace **silently falls back** to the PyTorch implementation. This is why:
- Batch size 1, sequence length 1024 → OOM on A100 80GB
- The naive PyTorch implementation allocates massive intermediate tensors

### Why NeMo is Different

NeMo uses **Megatron-Core** which has its own optimized Mamba2 implementation:
- Built by NVIDIA specifically for their GPUs
- Integrated CUDA kernels that "just work" in their container
- Memory-efficient attention and sequence handling
- Battle-tested on A100/H100

**Official Hardware Requirements from NVIDIA docs:**
| Model Size | GPU Requirement |
|------------|-----------------|
| Mamba2 2.7B | 1x GPU with 40GB+ (A6000-40GB works!) |
| Mamba2 8B | 1x GPU with 80GB (A100-80GB, H100-80GB) |

Your A100 80GB is **more than sufficient** for Mamba2 2.7B with NeMo.

---

## Complete Setup Guide

### Step 1: Get NeMo Container

```bash
# Authenticate with NGC (one time)
docker login nvcr.io
# Username: $oauthtoken
# Password: <your NGC API key from https://org.ngc.nvidia.com/setup>

# Pull the NeMo dev container (includes NeMo 2.0)
docker pull nvcr.io/nvidia/nemo:dev

# Or for stable release (24.07)
docker pull nvcr.io/nvidia/nemo:24.07
```

### Step 2: Run the Container

```bash
docker run --gpus all -it --rm \
    -v /path/to/your/data:/data \
    -v /path/to/your/outputs:/outputs \
    --shm-size=16g \
    nvcr.io/nvidia/nemo:dev
```

### Step 3: Convert HuggingFace Checkpoint to NeMo Format

For Mamba2 2.7B from the "Transformers are SSMs" paper:

```bash
# First, download the HuggingFace checkpoint
# state-spaces/mamba2-2.7b

# Wrap the checkpoint (required for conversion)
python << 'EOF'
import torch
import os

ckpt_path = "/data/mamba2-2.7b/pytorch_model.bin"
pyt_checkpoint = torch.load(ckpt_path)
new_ckpt_path = os.path.join(os.path.dirname(ckpt_path), "wrapped_pytorch_model.bin")
torch.save({"model": pyt_checkpoint}, new_ckpt_path)
print(f"Saved wrapped checkpoint to {new_ckpt_path}")
EOF

# Convert to NeMo format
CUDA_VISIBLE_DEVICES="0" python /opt/NeMo/scripts/checkpoint_converters/convert_mamba2_pyt_to_nemo.py \
    --input_name_or_path /data/mamba2-2.7b/wrapped_pytorch_model.bin \
    --output_path /outputs/mamba2-2.7b.nemo \
    --mamba_ssm_ngroups 1 \
    --precision bf16
```

**Important:** `mamba_ssm_ngroups=1` for 2.7B model (use 8 for 8B models)

### Step 4: Prepare Data in NeMo Format

NeMo SFT expects JSONL with `input` and `output` fields:

```json
{"input": "System: You are helpful.\n\nUser: What is 2+2?\n\nThinking: 2+2 equals 4.\n\nAnswer:", "output": "4"}
```

For your reasoning trace data, we need to convert:
- Everything up to `<|answer|>` → `input` (NOT trained on)
- Answer only → `output` (trained on)

---

## Data Format Comparison

### Your Current Format
```json
{
  "system": "You are a helpful math tutor.",
  "user": "What is 6^6 + 6^6 + 6^6?",
  "thinking_trace": "All terms are 6^6, there are three, so it's 3 * 6^6 = 6^7.",
  "answer": "6^7",
  "category": "math"
}
```

### NeMo SFT Format
```json
{
  "input": "System: You are a helpful math tutor.\n\nUser: What is 6^6 + 6^6 + 6^6?\n\nThinking: All terms are 6^6, there are three, so it's 3 * 6^6 = 6^7.\n\nAnswer:",
  "output": "6^7"
}
```

With `model.answer_only_loss=True`, NeMo computes loss ONLY on the `output` field.

---

## Training Configuration

### Single A100 80GB Configuration

```yaml
# For Mamba2 2.7B on single A100 80GB
trainer:
  devices: 1
  num_nodes: 1
  precision: bf16
  max_steps: 1000
  val_check_interval: 100
  gradient_clip_val: 1.0

model:
  tensor_model_parallel_size: 1  # No TP needed for 2.7B
  micro_batch_size: 4            # Can go higher on A100 80GB
  global_batch_size: 32          # With grad accumulation
  encoder_seq_length: 4096       # Adjust based on your data
  
  optim:
    name: distributed_fused_adam
    lr: 5e-6
    
  data:
    train_ds:
      max_seq_length: 4096
      pad_to_max_length: True
    validation_ds:
      max_seq_length: 4096
      pad_to_max_length: True
```

---

## Key Differences: TRL vs NeMo

| Feature | TRL (HuggingFace) | NeMo |
|---------|-------------------|------|
| Mamba2 Implementation | HF Transformers (fallback-prone) | Megatron-Core (optimized) |
| CUDA Kernels | External mamba-ssm (compilation issues) | Built into container |
| Memory Efficiency | Depends on kernel availability | Always optimized |
| Loss Masking | DataCollator or prompt-completion format | `answer_only_loss=True` |
| LoRA Support | PEFT library | Built-in PEFT |
| Container | DIY environment setup | Ready-to-use NGC container |

---

## Expected Performance

Based on NVIDIA documentation and community reports:

| Config | Mamba2 2.7B on A100 80GB |
|--------|--------------------------|
| Batch size | 4-8 per device |
| Sequence length | 4096+ |
| Training speed | ~500-1000 tokens/sec |
| Memory usage | ~40-60GB |

This is a **massive improvement** over the TRL setup which OOMed even at batch=1, seq=1024.
