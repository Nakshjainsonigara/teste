#!/bin/bash
#
# CONVERT HUGGINGFACE MAMBA2 CHECKPOINT TO NEMO FORMAT
#
# This script downloads and converts Mamba2 checkpoints from HuggingFace
# to NeMo format for use with NeMo Framework training.
#
# Usage:
#   ./convert_checkpoint.sh [model_size] [output_dir]
#
# Examples:
#   ./convert_checkpoint.sh 2.7b /outputs/checkpoints
#   ./convert_checkpoint.sh 1.3b /outputs/checkpoints
#
# Requirements:
#   - Run inside NeMo container (nvcr.io/nvidia/nemo:dev or nvcr.io/nvidia/nemo:24.07)
#   - Internet access to download from HuggingFace

set -e

MODEL_SIZE="${1:-2.7b}"
OUTPUT_DIR="${2:-/outputs/checkpoints}"
TEMP_DIR="/tmp/mamba2_conversion"

# Model mapping
declare -A MODEL_REPOS=(
    ["130m"]="state-spaces/mamba2-130m"
    ["370m"]="state-spaces/mamba2-370m"
    ["780m"]="state-spaces/mamba2-780m"
    ["1.3b"]="state-spaces/mamba2-1.3b"
    ["2.7b"]="state-spaces/mamba2-2.7b"
    ["8b"]="nvidia/mamba2-8b-3t-4k"
)

# mamba_ssm_ngroups: 1 for paper models, 8 for NVIDIA 8B
declare -A NGROUPS=(
    ["130m"]="1"
    ["370m"]="1"
    ["780m"]="1"
    ["1.3b"]="1"
    ["2.7b"]="1"
    ["8b"]="8"
)

# Validate model size
if [[ ! -v "MODEL_REPOS[$MODEL_SIZE]" ]]; then
    echo "Error: Unknown model size '$MODEL_SIZE'"
    echo "Available sizes: ${!MODEL_REPOS[@]}"
    exit 1
fi

REPO="${MODEL_REPOS[$MODEL_SIZE]}"
NGROUP="${NGROUPS[$MODEL_SIZE]}"

echo "=============================================="
echo "MAMBA2 CHECKPOINT CONVERSION"
echo "=============================================="
echo "Model: ${REPO}"
echo "Size: ${MODEL_SIZE}"
echo "ngroups: ${NGROUP}"
echo "Output: ${OUTPUT_DIR}"
echo "=============================================="

# Create directories
mkdir -p ${OUTPUT_DIR}
mkdir -p ${TEMP_DIR}

# Step 1: Download checkpoint from HuggingFace
echo ""
echo "[1/3] Downloading checkpoint from HuggingFace..."
echo ""

cd ${TEMP_DIR}

# Use huggingface-cli to download
if command -v huggingface-cli &> /dev/null; then
    huggingface-cli download ${REPO} --local-dir ${TEMP_DIR}/${MODEL_SIZE}
else
    # Fallback: use Python
    python3 << EOF
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${REPO}",
    local_dir="${TEMP_DIR}/${MODEL_SIZE}",
    local_dir_use_symlinks=False
)
print("Download complete!")
EOF
fi

# Step 2: Wrap checkpoint (required for conversion script)
echo ""
echo "[2/3] Wrapping checkpoint for conversion..."
echo ""

CKPT_PATH="${TEMP_DIR}/${MODEL_SIZE}/pytorch_model.bin"

# Check if checkpoint exists
if [[ ! -f "${CKPT_PATH}" ]]; then
    # Try model.safetensors
    if [[ -f "${TEMP_DIR}/${MODEL_SIZE}/model.safetensors" ]]; then
        echo "Found safetensors format, converting to pytorch..."
        python3 << EOF
from safetensors import safe_open
import torch

tensors = {}
with safe_open("${TEMP_DIR}/${MODEL_SIZE}/model.safetensors", framework="pt", device="cpu") as f:
    for key in f.keys():
        tensors[key] = f.get_tensor(key)

torch.save(tensors, "${CKPT_PATH}")
print("Converted safetensors to pytorch format")
EOF
    else
        echo "Error: Could not find pytorch_model.bin or model.safetensors"
        ls -la ${TEMP_DIR}/${MODEL_SIZE}/
        exit 1
    fi
fi

# Wrap the checkpoint
python3 << EOF
import torch
import os

ckpt_path = "${CKPT_PATH}"
pyt_checkpoint = torch.load(ckpt_path, map_location="cpu")

# Check if already wrapped
if "model" not in pyt_checkpoint:
    new_ckpt_path = os.path.join(os.path.dirname(ckpt_path), "wrapped_pytorch_model.bin")
    torch.save({"model": pyt_checkpoint}, new_ckpt_path)
    print(f"Wrapped checkpoint saved to {new_ckpt_path}")
else:
    print("Checkpoint already wrapped, using as-is")
    import shutil
    shutil.copy(ckpt_path, os.path.join(os.path.dirname(ckpt_path), "wrapped_pytorch_model.bin"))
EOF

WRAPPED_CKPT="${TEMP_DIR}/${MODEL_SIZE}/wrapped_pytorch_model.bin"

# Step 3: Convert to NeMo format
echo ""
echo "[3/3] Converting to NeMo format..."
echo ""

OUTPUT_NEMO="${OUTPUT_DIR}/mamba2-${MODEL_SIZE}.nemo"

# Handle tokenizer for 8B model
TOKENIZER_ARG=""
if [[ "${MODEL_SIZE}" == "8b" ]]; then
    TOKENIZER_PATH="${TEMP_DIR}/${MODEL_SIZE}/mt_nlg_plus_multilingual_ja_zh_the_stack_frac_015_256k.model"
    if [[ -f "${TOKENIZER_PATH}" ]]; then
        TOKENIZER_ARG="--tokenizer_model_dir=${TOKENIZER_PATH}"
    fi
fi

# Run conversion
CUDA_VISIBLE_DEVICES="0" python /opt/NeMo/scripts/checkpoint_converters/convert_mamba2_pyt_to_nemo.py \
    --input_name_or_path ${WRAPPED_CKPT} \
    --output_path ${OUTPUT_NEMO} \
    --mamba_ssm_ngroups ${NGROUP} \
    --precision bf16 \
    ${TOKENIZER_ARG}

echo ""
echo "=============================================="
echo "CONVERSION COMPLETE!"
echo "=============================================="
echo "NeMo checkpoint: ${OUTPUT_NEMO}"
echo ""
echo "You can now use this checkpoint for fine-tuning:"
echo "  ./train_mamba2_nemo1.sh ${OUTPUT_NEMO} /data/train.jsonl /data/val.jsonl /outputs"
echo "=============================================="

# Cleanup
rm -rf ${TEMP_DIR}
