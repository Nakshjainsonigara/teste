#!/bin/bash
#
# COMPLETE END-TO-END MAMBA2 TRAINING WITH NEMO
#
# This script handles the entire pipeline:
# 1. Verify environment (NeMo container)
# 2. Convert HuggingFace checkpoint to NeMo format
# 3. Convert your data to NeMo SFT format
# 4. Run fine-tuning
#
# Usage:
#   ./run_complete_training.sh \
#       --data /path/to/all_unified.jsonl \
#       --output /path/to/outputs \
#       --model_size 2.7b \
#       --num_samples 1000 \
#       --max_steps 1000
#
# Requirements:
#   - Run inside NeMo container: nvcr.io/nvidia/nemo:24.07
#   - GPU: A100 40GB+ (80GB recommended)
#   - Your reasoning trace data in JSONL format

set -e

# Default values
DATA_FILE=""
OUTPUT_DIR="/outputs"
MODEL_SIZE="2.7b"
NUM_SAMPLES=""
MAX_STEPS=1000
SEQ_LEN=4096
BATCH_SIZE=4
LEARNING_RATE="5e-6"
TRAIN_SPLIT=0.9
SKIP_CONVERSION=false
SKIP_DATA_PREP=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data)
            DATA_FILE="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --model_size)
            MODEL_SIZE="$2"
            shift 2
            ;;
        --num_samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --max_steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --seq_len)
            SEQ_LEN="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --train_split)
            TRAIN_SPLIT="$2"
            shift 2
            ;;
        --skip_checkpoint_conversion)
            SKIP_CONVERSION=true
            shift
            ;;
        --skip_data_prep)
            SKIP_DATA_PREP=true
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --data FILE          Path to reasoning trace JSONL data (required)"
            echo "  --output DIR         Output directory (default: /outputs)"
            echo "  --model_size SIZE    Model size: 130m, 370m, 780m, 1.3b, 2.7b, 8b (default: 2.7b)"
            echo "  --num_samples N      Number of samples to use (default: all)"
            echo "  --max_steps N        Training steps (default: 1000)"
            echo "  --seq_len N          Sequence length (default: 4096)"
            echo "  --batch_size N       Micro batch size (default: 4)"
            echo "  --lr RATE            Learning rate (default: 5e-6)"
            echo "  --train_split FRAC   Train/val split ratio (default: 0.9)"
            echo "  --skip_checkpoint_conversion  Skip checkpoint conversion if already done"
            echo "  --skip_data_prep     Skip data preparation if already done"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [[ -z "${DATA_FILE}" ]]; then
    echo "Error: --data is required"
    echo "Run with --help for usage"
    exit 1
fi

if [[ ! -f "${DATA_FILE}" ]]; then
    echo "Error: Data file not found: ${DATA_FILE}"
    exit 1
fi

# Create directory structure
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
DATA_DIR="${OUTPUT_DIR}/data"
TRAINING_DIR="${OUTPUT_DIR}/training"
SCRIPTS_DIR="${OUTPUT_DIR}/scripts"

mkdir -p ${CHECKPOINT_DIR}
mkdir -p ${DATA_DIR}
mkdir -p ${TRAINING_DIR}
mkdir -p ${SCRIPTS_DIR}

echo "=============================================="
echo "MAMBA2 REASONING TRACE FINE-TUNING"
echo "=============================================="
echo "Data file: ${DATA_FILE}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Model size: ${MODEL_SIZE}"
echo "Num samples: ${NUM_SAMPLES:-all}"
echo "Max steps: ${MAX_STEPS}"
echo "Seq length: ${SEQ_LEN}"
echo "Batch size: ${BATCH_SIZE}"
echo "Learning rate: ${LEARNING_RATE}"
echo "=============================================="
echo ""

# ============================================
# STEP 0: Environment Check
# ============================================
echo "[0/4] Checking environment..."

# Check if we're in NeMo container
if [[ ! -d "/opt/NeMo" ]]; then
    echo "WARNING: /opt/NeMo not found. Are you running inside the NeMo container?"
    echo ""
    echo "To start the container:"
    echo "  docker run --gpus all -it --rm \\"
    echo "    -v \$(pwd):/workspace \\"
    echo "    -v /path/to/data:/data \\"
    echo "    -v /path/to/outputs:/outputs \\"
    echo "    --shm-size=16g \\"
    echo "    nvcr.io/nvidia/nemo:24.07"
    echo ""
    read -p "Continue anyway? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check GPU
if ! nvidia-smi &> /dev/null; then
    echo "Error: nvidia-smi not found. Is GPU available?"
    exit 1
fi

echo "GPU detected:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# ============================================
# STEP 1: Checkpoint Conversion
# ============================================
NEMO_CHECKPOINT="${CHECKPOINT_DIR}/mamba2-${MODEL_SIZE}.nemo"

if [[ "${SKIP_CONVERSION}" == "true" ]] && [[ -f "${NEMO_CHECKPOINT}" ]]; then
    echo "[1/4] Skipping checkpoint conversion (already exists)"
else
    echo "[1/4] Converting HuggingFace checkpoint to NeMo format..."
    
    # Model mapping
    declare -A MODEL_REPOS=(
        ["130m"]="state-spaces/mamba2-130m"
        ["370m"]="state-spaces/mamba2-370m"
        ["780m"]="state-spaces/mamba2-780m"
        ["1.3b"]="state-spaces/mamba2-1.3b"
        ["2.7b"]="state-spaces/mamba2-2.7b"
        ["8b"]="nvidia/mamba2-8b-3t-4k"
    )
    
    declare -A NGROUPS=(
        ["130m"]="1"
        ["370m"]="1"
        ["780m"]="1"
        ["1.3b"]="1"
        ["2.7b"]="1"
        ["8b"]="8"
    )
    
    REPO="${MODEL_REPOS[$MODEL_SIZE]}"
    NGROUP="${NGROUPS[$MODEL_SIZE]}"
    TEMP_DIR="/tmp/mamba2_${MODEL_SIZE}"
    
    mkdir -p ${TEMP_DIR}
    
    echo "  Downloading ${REPO}..."
    python3 << EOF
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${REPO}",
    local_dir="${TEMP_DIR}",
    local_dir_use_symlinks=False
)
print("  Download complete!")
EOF
    
    echo "  Wrapping checkpoint..."
    python3 << EOF
import torch
import os
from pathlib import Path

temp_dir = Path("${TEMP_DIR}")
ckpt_path = None

# Find the checkpoint file
for name in ["pytorch_model.bin", "model.safetensors"]:
    p = temp_dir / name
    if p.exists():
        ckpt_path = p
        break

if ckpt_path is None:
    raise FileNotFoundError(f"No checkpoint found in {temp_dir}")

print(f"  Found checkpoint: {ckpt_path}")

# Load checkpoint
if ckpt_path.suffix == ".safetensors":
    from safetensors import safe_open
    tensors = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    pyt_checkpoint = tensors
else:
    pyt_checkpoint = torch.load(str(ckpt_path), map_location="cpu")

# Wrap if needed
wrapped_path = temp_dir / "wrapped_pytorch_model.bin"
if "model" not in pyt_checkpoint:
    torch.save({"model": pyt_checkpoint}, str(wrapped_path))
else:
    torch.save(pyt_checkpoint, str(wrapped_path))

print(f"  Wrapped checkpoint: {wrapped_path}")
EOF
    
    echo "  Converting to NeMo format..."
    CUDA_VISIBLE_DEVICES="0" python /opt/NeMo/scripts/checkpoint_converters/convert_mamba2_pyt_to_nemo.py \
        --input_name_or_path ${TEMP_DIR}/wrapped_pytorch_model.bin \
        --output_path ${NEMO_CHECKPOINT} \
        --mamba_ssm_ngroups ${NGROUP} \
        --precision bf16
    
    rm -rf ${TEMP_DIR}
    echo "  Checkpoint saved: ${NEMO_CHECKPOINT}"
fi
echo ""

# ============================================
# STEP 2: Data Preparation
# ============================================
TRAIN_FILE="${DATA_DIR}/train.jsonl"
VAL_FILE="${DATA_DIR}/val.jsonl"

if [[ "${SKIP_DATA_PREP}" == "true" ]] && [[ -f "${TRAIN_FILE}" ]] && [[ -f "${VAL_FILE}" ]]; then
    echo "[2/4] Skipping data preparation (already exists)"
else
    echo "[2/4] Converting data to NeMo SFT format..."
    
    NUM_SAMPLES_ARG=""
    if [[ -n "${NUM_SAMPLES}" ]]; then
        NUM_SAMPLES_ARG="--num_samples ${NUM_SAMPLES}"
    fi
    
    python3 << EOF
import json
import random
import os

def load_reasoning_traces(file_path, num_samples=None, seed=42):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            convo = json.loads(raw["conversation"])
            
            system_msgs = [t["content"] for t in convo if t["role"] == "system"]
            user_msgs = [t["content"] for t in convo if t["role"] == "user"]
            assistant = next(t for t in convo if t["role"] == "assistant")
            reasoning = next((c["content"] for c in assistant["content"] if c.get("type") == "reasoning"), "")
            answer = next((c["content"] for c in assistant["content"] if c.get("type") == "answer"), "")
            
            data.append({
                "system": "\n".join(system_msgs),
                "user": "\n".join(user_msgs),
                "thinking_trace": reasoning,
                "answer": answer,
            })
    
    if num_samples and num_samples < len(data):
        random.seed(seed)
        data = random.sample(data, num_samples)
    
    return data

def convert_to_nemo_format(example):
    system = example['system'].strip()
    user = example['user'].strip()
    thinking = example['thinking_trace'].strip()
    answer = example['answer'].strip()
    
    input_parts = []
    if system:
        input_parts.append(f"System: {system}")
    input_parts.append(f"User: {user}")
    if thinking:
        input_parts.append(f"Thinking: {thinking}")
    input_parts.append("Answer:")
    
    return {
        "input": "\n\n".join(input_parts),
        "output": answer
    }

# Load and convert
num_samples = ${NUM_SAMPLES:-None}
if isinstance(num_samples, str) and num_samples == "None":
    num_samples = None

print(f"  Loading data from ${DATA_FILE}...")
raw_data = load_reasoning_traces("${DATA_FILE}", num_samples=num_samples)
print(f"  Loaded {len(raw_data)} examples")

print("  Converting to NeMo format...")
converted = [convert_to_nemo_format(ex) for ex in raw_data]

# Split
random.seed(42)
random.shuffle(converted)
split_idx = int(len(converted) * ${TRAIN_SPLIT})
train_data = converted[:split_idx]
val_data = converted[split_idx:]

print(f"  Split: {len(train_data)} train, {len(val_data)} val")

# Write
os.makedirs("${DATA_DIR}", exist_ok=True)
with open("${TRAIN_FILE}", 'w') as f:
    for item in train_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

with open("${VAL_FILE}", 'w') as f:
    for item in val_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"  Train file: ${TRAIN_FILE}")
print(f"  Val file: ${VAL_FILE}")
EOF
fi
echo ""

# ============================================
# STEP 3: Verify Setup
# ============================================
echo "[3/4] Verifying setup..."

echo "  Checkpoint: $(ls -lh ${NEMO_CHECKPOINT} 2>/dev/null | awk '{print $5}' || echo 'NOT FOUND')"
echo "  Train data: $(wc -l < ${TRAIN_FILE} 2>/dev/null || echo 'NOT FOUND') examples"
echo "  Val data: $(wc -l < ${VAL_FILE} 2>/dev/null || echo 'NOT FOUND') examples"

# Show sample
echo ""
echo "  Sample training example:"
head -1 ${TRAIN_FILE} | python3 -c "import json,sys; d=json.load(sys.stdin); print(f'    Input: {d[\"input\"][:100]}...'); print(f'    Output: {d[\"output\"][:50]}...')"
echo ""

# ============================================
# STEP 4: Run Training
# ============================================
echo "[4/4] Starting fine-tuning..."
echo ""

# Environment variables for memory optimization
export NVTE_FUSED_ATTN=1
export NVTE_FLASH_ATTN=0
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Training configuration
NUM_DEVICES=1
TP=1
SP=False
GBS=$((BATCH_SIZE * 8))  # Global batch size with gradient accumulation

CONFIG_PATH="/opt/NeMo/examples/nlp/language_modeling/tuning/conf/"
CONFIG_NAME="megatron_mamba_finetuning_config"

echo "Starting torchrun..."
echo ""

torchrun --nproc_per_node=${NUM_DEVICES} \
    /opt/NeMo/examples/nlp/language_modeling/tuning/megatron_mamba_finetuning.py \
    --config-path=${CONFIG_PATH} \
    --config-name=${CONFIG_NAME} \
    trainer.devices=${NUM_DEVICES} \
    trainer.precision=bf16 \
    trainer.accelerator=gpu \
    trainer.log_every_n_steps=10 \
    trainer.val_check_interval=100 \
    trainer.limit_val_batches=50 \
    +trainer.num_sanity_val_steps=0 \
    +trainer.accumulate_grad_batches=1 \
    trainer.max_steps=${MAX_STEPS} \
    trainer.gradient_clip_val=1.0 \
    exp_manager.exp_dir=${TRAINING_DIR} \
    exp_manager.resume_if_exists=True \
    exp_manager.create_checkpoint_callback=True \
    exp_manager.create_wandb_logger=False \
    model.tensor_model_parallel_size=${TP} \
    model.sequence_parallel=${SP} \
    model.peft.peft_scheme='none' \
    model.megatron_amp_O2=True \
    model.encoder_seq_length=${SEQ_LEN} \
    model.answer_only_loss=True \
    model.data.train_ds.file_names=[${TRAIN_FILE}] \
    model.data.train_ds.max_seq_length=${SEQ_LEN} \
    model.data.train_ds.pad_to_max_length=True \
    model.data.validation_ds.file_names=[${VAL_FILE}] \
    model.data.validation_ds.max_seq_length=${SEQ_LEN} \
    model.data.validation_ds.pad_to_max_length=True \
    model.micro_batch_size=${BATCH_SIZE} \
    model.global_batch_size=${GBS} \
    model.restore_from_path=${NEMO_CHECKPOINT} \
    model.optim.name="distributed_fused_adam" \
    model.optim.lr=${LEARNING_RATE} \
    model.optim.sched.min_lr=1e-7

echo ""
echo "=============================================="
echo "TRAINING COMPLETE!"
echo "=============================================="
echo "Output directory: ${TRAINING_DIR}"
echo ""
echo "Files created:"
ls -la ${TRAINING_DIR}/
echo "=============================================="
