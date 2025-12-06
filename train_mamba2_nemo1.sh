#!/bin/bash
#
# NeMo 1.0 (24.07) Mamba2 Fine-Tuning Script
# Run this inside the NeMo 24.07 container
#
# Usage:
#   ./train_mamba2_nemo1.sh /path/to/checkpoint.nemo /data/train.jsonl /data/val.jsonl /outputs
#
# Requirements:
#   - NeMo container: nvcr.io/nvidia/nemo:24.07
#   - GPU: A100 40GB+ (80GB recommended for 2.7B)
#   - Checkpoint converted to .nemo format
#   - Data in NeMo SFT format (input/output JSONL)

set -e

# Configuration from command line or defaults
PATH_TO_NEMO_MODEL="${1:-/checkpoint/mamba2-2.7b.nemo}"
TRAIN_DATASET_PATH="${2:-/data/train.jsonl}"
VAL_DATASET_PATH="${3:-/data/val.jsonl}"
SAVE_DIR="${4:-/outputs/mamba2-finetuned}"

# Training hyperparameters optimized for A100 80GB with Mamba2 2.7B
MBS=4                    # Micro batch size per GPU
GBS=32                   # Global batch size (with gradient accumulation)
SEQ_LEN=4096             # Sequence length (adjust based on your data)
MAX_STEPS=1000           # Training steps
LR=5e-6                  # Learning rate
MIN_LR=1e-7              # Minimum learning rate
NUM_DEVICES=1            # Number of GPUs
TP=1                     # Tensor parallelism (1 for 2.7B model)
SP=False                 # Sequence parallelism (False when TP=1)

# Paths inside NeMo container
CONFIG_PATH="/opt/NeMo/examples/nlp/language_modeling/tuning/conf/"
CONFIG_NAME="megatron_mamba_finetuning_config"

# Environment variables for memory optimization
export NVTE_FUSED_ATTN=1
export NVTE_FLASH_ATTN=0
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Create output directory
mkdir -p ${SAVE_DIR}

echo "=============================================="
echo "MAMBA2 2.7B FINE-TUNING (NeMo 1.0)"
echo "=============================================="
echo "Checkpoint: ${PATH_TO_NEMO_MODEL}"
echo "Train data: ${TRAIN_DATASET_PATH}"
echo "Val data: ${VAL_DATASET_PATH}"
echo "Output: ${SAVE_DIR}"
echo "Batch size: ${MBS} (micro), ${GBS} (global)"
echo "Seq length: ${SEQ_LEN}"
echo "Steps: ${MAX_STEPS}"
echo "Learning rate: ${LR}"
echo "Tensor Parallelism: ${TP}"
echo "=============================================="

# Run fine-tuning
torchrun --nproc_per_node=${NUM_DEVICES} \
    /opt/NeMo/examples/nlp/language_modeling/tuning/megatron_mamba_finetuning.py \
    --config-path=${CONFIG_PATH} \
    --config-name=${CONFIG_NAME} \
    trainer.devices=${NUM_DEVICES} \
    trainer.precision=bf16 \
    trainer.accelerator=gpu \
    trainer.log_every_n_steps=1 \
    trainer.val_check_interval=100 \
    trainer.limit_val_batches=50 \
    +trainer.num_sanity_val_steps=0 \
    +trainer.accumulate_grad_batches=1 \
    trainer.max_steps=${MAX_STEPS} \
    trainer.gradient_clip_val=1.0 \
    exp_manager.exp_dir=${SAVE_DIR} \
    exp_manager.resume_if_exists=True \
    exp_manager.create_checkpoint_callback=True \
    exp_manager.create_wandb_logger=False \
    model.tensor_model_parallel_size=${TP} \
    model.sequence_parallel=${SP} \
    model.peft.peft_scheme='none' \
    model.megatron_amp_O2=True \
    model.encoder_seq_length=${SEQ_LEN} \
    model.answer_only_loss=True \
    model.data.train_ds.file_names=[${TRAIN_DATASET_PATH}] \
    model.data.train_ds.max_seq_length=${SEQ_LEN} \
    model.data.train_ds.pad_to_max_length=True \
    model.data.validation_ds.file_names=[${VAL_DATASET_PATH}] \
    model.data.validation_ds.max_seq_length=${SEQ_LEN} \
    model.data.validation_ds.pad_to_max_length=True \
    model.micro_batch_size=${MBS} \
    model.global_batch_size=${GBS} \
    model.restore_from_path=${PATH_TO_NEMO_MODEL} \
    model.optim.name="distributed_fused_adam" \
    model.optim.lr=${LR} \
    model.optim.sched.min_lr=${MIN_LR}

echo "=============================================="
echo "TRAINING COMPLETE!"
echo "Output saved to: ${SAVE_DIR}"
echo "=============================================="
