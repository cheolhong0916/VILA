#!/bin/bash

# =================================================================
# VILA Single-Job SFT Script (for 1 Node, 8 GPUs)
# =================================================================
# This script runs a single fine-tuning job on one 20k dataset
# for debugging purposes. It uses all 8 GPUs on the current node.
# =================================================================

# --- 1. Configuration for this Debug Run ---

# Set the dataset name from default.yaml
DATASET_NAME="SINGLE_PRISM_20K"

# Set the base model path (Hugging Face or local)
BASE_MODEL_PATH="Efficient-Large-Model/NVILA-Lite-8B"

# Define a unique run name for logging and output
RUN_NAME="debug_sft_${DATASET_NAME}_${TIMESTAMP}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Set the output directory (using your Qwen-style path)
OUTPUT_BASE_DIR="/data/shared/Qwen/mydisk"
OUTPUT_DIR="${OUTPUT_BASE_DIR}/output/${RUN_NAME}"

# --- 2. Hyperparameters for 1-Node 8-GPU (A100 80GB) ---
# We set the desired GLOBAL batch size.
# train.sh will calculate the per_device_batch_size.
# Example: 4 (per_device) * 4 (accum) * 8 (gpus) = 128
export DEFAULT_GLOBAL_TRAIN_BATCH_SIZE=128
export DEFAULT_GRADIENT_ACCUMULATION_STEPS=4

# --- 3. Setup and Execution ---

# Create the output directory
mkdir -p ${OUTPUT_DIR}
echo "Starting debug run: ${RUN_NAME}"
echo "Output will be saved to: ${OUTPUT_DIR}"

# Source the VILA training setup script
# This script reads the DEFAULT_... env vars and sets
# $PER_DEVICE_TRAIN_BATCH_SIZE, $GRADIENT_ACCUMULATION_STEPS,
# $NNODES, $GPUS_PER_NODE, $NODE_RANK, $MASTER_ADDR, $MASTER_PORT
source scripts/setups/train.sh

# --- 4. Launch Torchrun ---
# This is the command from your original sft.sh,
# but with variables hardcoded from Step 1.

torchrun \
    --nnodes=$NNODES --nproc_per_node=$GPUS_PER_NODE --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    llava/train/train_mem.py \
        --deepspeed scripts/zero3.json \
        --model_name_or_path $BASE_MODEL_PATH \
        --data_mixture $DATASET_NAME \
        --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
        --mm_vision_select_feature cls_patch \
        --mm_projector mlp_downsample_3x3_fix \
        --tune_vision_tower True \
        --tune_mm_projector True \
        --tune_language_model True \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio dynamic \
        --bf16 True \
        --output_dir $OUTPUT_DIR/model \
        --num_train_epochs 1 \
        --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
        --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
        --evaluation_strategy no \
        --save_strategy steps \
        --save_steps 100 \
        --save_total_limit 1 \
        --learning_rate 2e-5 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --model_max_length 4096 \
        --gradient_checkpointing True \
        --dataloader_num_workers 16 \
        --vflan_no_system_prompt True \
        --run_name ${RUN_NAME} \
        --report_to wandb

echo "Debug run ${RUN_NAME} finished."