#!/bin/bash

# =================================================================
# VILA Serial Finetuning Script (1 Node, 4 GPUs)
# =================================================================
# This script fine-tunes VILA on multiple datasets serially
# using ONLY GPUs 4, 5, 6, 7.
#
# GPU Allocation:
# - Model 1: Uses GPUs 4, 5, 6, 7 (GPUs 0,1,2,3 are unused)
# =================================================================

# --- Common Configuration ---

# Distributed training config
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
NNODES=${WORLD_SIZE:-1}
TOTAL_GPUS=$(nvidia-smi --list-gpus | wc -l)
NPROC_PER_NODE=4 # 4 GPUs per model

# DeepSpeed configuration (relative to VILA project root)
DEEPSPEED_CONFIG=scripts/zero3.json

# VILA base model to fine-tune
# BASE_MODEL_PATH="Efficient-Large-Model/NVILA-Lite-2B"
BASE_MODEL_PATH="Efficient-Large-Model/NVILA-8B"
# Example: BASE_MODEL_PATH="/path/to/shared/storage/nvila-8b-pretrain/model"

# VILA training entrypoint
ENTRY_FILE=llava/train/train_mem.py

# --- Hyperparameters for A100 80GB ---
PER_DEVICE_BATCH_SIZE=2
GRADIENT_ACCUMULATION_STEPS=8
LR=2e-5

# --- Output Configuration ---
# Use a shared directory
OUTPUT_BASE_DIR="/data/shared/Qwen/mydisk"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Create base output directory
echo "Creating VILA output base directory: ${OUTPUT_BASE_DIR}"
mkdir -p ${OUTPUT_BASE_DIR}/output

echo "================================================================"
echo "GPU Configuration:"
echo "Total GPUs: ${TOTAL_GPUS}"
echo "GPUs per model: ${NPROC_PER_NODE}"
echo "Running 1 model serially on GPUs 4,5,6,7"
echo "================================================================"

# --- Function to run training ---

run_training() {
    local dataset_name=$1
    local model_id=1
    
    # CUDA_VISIBLE_DEVICES는 설정하지 않고, --include로 GPU 지정
    local port_base=29000
    MASTER_PORT=$((port_base + RANDOM % 1000))
    export NCCL_DEBUG=WARN
    export NCCL_IB_DISABLE=1
    export NCCL_P2P_LEVEL=NVL
    export NCCL_SOCKET_IFNAME=^docker,lo
    echo "[Model ${model_id}] Starting training for dataset: ${dataset_name}"
    echo "[Model ${model_id}] Using GPUs: 4,5,6,7"
    echo "[Model ${model_id}] Using port: ${MASTER_PORT}"

    local sub_folder=$(echo ${dataset_name} | cut -d'_' -f1)
    local model_name_simple=$(basename ${BASE_MODEL_PATH})
    local run_name="${model_name_simple}-${dataset_name}-${TIMESTAMP}"
    local output_dir=${OUTPUT_BASE_DIR}/output/${sub_folder}/${run_name}
    
    echo "[Model ${model_id}] Creating output directory: ${output_dir}"
    mkdir -p ${output_dir}

    # VILA SFT arguments
    args="
        --deepspeed ${DEEPSPEED_CONFIG} \
        --model_name_or_path ${BASE_MODEL_PATH} \
        --data_mixture ${dataset_name} \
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
        --output_dir ${output_dir} \
        --num_train_epochs 1 \
        --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
        --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
        --evaluation_strategy no \
        --save_strategy steps \
        --save_steps 300 \
        --save_total_limit 1 \
        --learning_rate ${LR} \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --model_max_length 4096 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --vflan_no_system_prompt True \
        --run_name ${run_name} \
        --report_to wandb"

    # Launch training with deepspeed - specify GPUs with --include
    echo "[Model ${model_id}] Starting deepspeed for ${dataset_name}..."
    deepspeed --include localhost:4,5,6,7 \
              --master_port=${MASTER_PORT} \
              ${ENTRY_FILE} ${args}

    local exit_code=$?
    
    if [ $exit_code -ne 0 ]; then
        echo "[Model ${model_id}] ❌ Training for dataset ${dataset_name} failed with exit code ${exit_code}"
        return $exit_code
    else
        echo "[Model ${model_id}] ✅ Training for dataset ${dataset_name} completed successfully"
        echo "[Model ${model_id}] Output saved to: ${output_dir}"
        return 0
    fi
}

# --- MODIFICATION: Simplified function, hardcoded to GPUs 4,5,6,7 ---
# run_training() {
#     local dataset_name=$1
#     local model_id=1 # Always model 1
    
#     # Set GPU visibility based on group
#     export CUDA_VISIBLE_DEVICES="4,5,6,7"
#     local port_base=25000 # Use port range for group 1
    
#     # Set a unique port for each process
#     MASTER_PORT=$((port_base + RANDOM % 1000))

#     echo "[Model ${model_id}] Starting training for dataset: ${dataset_name}"
#     echo "[Model ${model_id}] Using GPUs: ${CUDA_VISIBLE_DEVICES}"
#     echo "[Model ${model_id}] Using port: ${MASTER_PORT}"

#     # Get the prefix (e.g., "SINGLE" or "TOP3") from the dataset name
#     local sub_folder=$(echo ${dataset_name} | cut -d'_' -f1)

#     # Output configuration
#     local model_name_simple=$(basename ${BASE_MODEL_PATH})
#     local run_name="${model_name_simple}-${dataset_name}-${TIMESTAMP}"
#     # Create the full path including the new sub-folder
#     local output_dir=${OUTPUT_BASE_DIR}/output/${sub_folder}/${run_name}
    
#     echo "[Model ${model_id}] Creating output directory: ${output_dir}"
#     mkdir -p ${output_dir}

#     # VILA SFT arguments
#     args="
#         --deepspeed ${DEEPSPEED_CONFIG} \
#         --model_name_or_path ${BASE_MODEL_PATH} \
#         --data_mixture ${dataset_name} \
#         --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
#         --mm_vision_select_feature cls_patch \
#         --mm_projector mlp_downsample_3x3_fix \
#         --tune_vision_tower True \
#         --tune_mm_projector True \
#         --tune_language_model True \
#         --mm_vision_select_layer -2 \
#         --mm_use_im_start_end False \
#         --mm_use_im_patch_token False \
#         --image_aspect_ratio dynamic \
#         --bf16 True \
#         --output_dir ${output_dir} \
#         --num_train_epochs 1 \
#         --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
#         --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
#         --evaluation_strategy no \
#         --save_strategy steps \
#         --save_steps 300 \
#         --save_total_limit 1 \
#         --learning_rate ${LR} \
#         --weight_decay 0. \
#         --warmup_ratio 0.03 \
#         --lr_scheduler_type cosine \
#         --logging_steps 1 \
#         --model_max_length 4096 \
#         --gradient_checkpointing True \
#         --dataloader_num_workers 16 \
#         --vflan_no_system_prompt True \
#         --run_name ${run_name} \
#         --report_to wandb"

#     # Launch training
#     echo "[Model ${model_id}] Starting torchrun for ${dataset_name}..."
#     torchrun --nnodes=$NNODES --nproc_per_node=${NPROC_PER_NODE} \
#              --master_addr=${MASTER_ADDR} \
#              --master_port=${MASTER_PORT} \
#              ${ENTRY_FILE} ${args}

#     local exit_code=$?
    
#     if [ $exit_code -ne 0 ]; then
#         echo "[Model ${model_id}] ❌ Training for dataset ${dataset_name} failed with exit code ${exit_code}"
#         return $exit_code
#     else
#         echo "[Model ${model_id}] ✅ Training for dataset ${dataset_name} completed successfully"
#         echo "[Model ${model_id}] Output saved to: ${output_dir}"
#         return 0
#     fi
# }
# --- END of Function ---


# --- Dataset List ---
# DATASET_LIST=(
#     "TOP3_ACTION_REASONING_80K"
#     "TOP3_MULTIVIEW_REASONING_80K"
#     "TOP3_OTHER_80K"
#     "TOP3_POINTING_80K"
#     "TOP3_SPATIAL_REASONING_80K"
#     "TOP3_STATE_ESTIMATION_80K"
#     "TOP3_TASK_REASONING_80K"
#     "TOP3_TRAJECTORY_REASONING_80K"
#     "SINGLE_PRISM_80K"
#     "SINGLE_REFSPATIAL_80K"
#     "SINGLE_ROBOSPATIAL_80K"
#     "SINGLE_SPATIAL457_23K"
#     "SINGLE_SAT_80K"
#     "SINGLE_SPAR7M_80K"
# )
DATASET_LIST=(
    "DATA_SCALE_EXP_80K"
    "DATA_SCALE_EXP_400K"
    "DATA_SCALE_EXP_800K"
    # "SINGLE_PRISM_80K"
    # "SINGLE_REFSPATIAL_80K"
    # "SINGLE_ROBOSPATIAL_80K"
    # "SINGLE_SPATIAL457_23K"
    # "SINGLE_SAT_80K"
    # "SINGLE_SPAR7M_80K"
)


# --- MODIFICATION: Removed DATASET_PAIRS generation loop ---


echo "================================================================"
echo "VILA Training Plan (Serial on GPUs 4,5,6,7):"
for ((i=0; i<${#DATASET_LIST[@]}; i++)); do
    echo "  Task $((i+1)): ${DATASET_LIST[i]}"
done
echo "================================================================"

# --- MODIFICATION: Replaced parallel loop with a simple serial loop ---
# Execute training serially (one by one)
for ((i=0; i<${#DATASET_LIST[@]}; i++)); do
    dataset_name="${DATASET_LIST[i]}"
    
    echo ""
    echo "================================================================"
    echo "===== Running Task $((i+1))/${#DATASET_LIST[@]}: ${dataset_name} ====="
    echo "================================================================"
    
    # Call run_training. It's now hardcoded to use GPUs 4,5,6,7
    run_training "${dataset_name}"
    
    exit_code=$?
    if [ $exit_code -ne 0 ]; then
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        echo "!!!!! Training for dataset ${dataset_name} failed. Halting script. !!!!!"
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        exit 1
    fi
    
    echo "✅ Task $((i+1)) (${dataset_name}) completed successfully!"
    echo ""
done

echo "================================================================"
echo "===== All VILA training runs completed successfully! ====="
echo "================================================================"
echo "All outputs have been saved to: ${OUTPUT_BASE_DIR}/output/"
echo ""
echo "Final output directories:"
# This final summary loop is still correct
for dataset_name in "${DATASET_LIST[@]}"; do
    local sub_folder=$(echo ${dataset_name} | cut -d'_' -f1)
    model_name_simple=$(basename ${BASE_MODEL_PATH})
    run_name="${model_name_simple}-${dataset_name}-${TIMESTAMP}"
    echo "  - ${dataset_name}: ${OUTPUT_BASE_DIR}/output/${sub_folder}/${run_name}"
done

echo ""
echo "Training Summary:"
echo "  Total datasets: ${#DATASET_LIST[@]}"
echo "  Timestamp: ${TIMESTAMP}"
echo "  GPU allocation: 4 GPUs per model (4,5,6,7)"