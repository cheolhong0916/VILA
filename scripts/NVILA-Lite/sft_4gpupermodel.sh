#!/bin/bash

# =================================================================
# VILA Parallel Finetuning Script (1 Node, 8 GPUs)
# =================================================================
# This script fine-tunes VILA on multiple datasets
# with 2 models running in parallel on a single 8-GPU node.
#
# GPU Allocation:
# - Model 1: Uses GPUs 0, 1, 2, 3
# - Model 2: Uses GPUs 4, 5, 6, 7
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
BASE_MODEL_PATH="Efficient-Large-Model/NVILA-Lite-2B"
# Example: BASE_MODEL_PATH="/path/to/shared/storage/nvila-8b-pretrain/model"

# VILA training entrypoint
ENTRY_FILE=llava/train/train_mem.py

# --- Hyperparameters for A100 80GB ---
# (Using values from your Qwen script. You can increase
# PER_DEVICE_BATCH_SIZE given 80GB VRAM if needed.)
PER_DEVICE_BATCH_SIZE=4
GRADIENT_ACCUMULATION_STEPS=4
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
echo "Running 2 models in parallel"
echo "================================================================"

# --- Function to run training ---
run_training() {
    local dataset_name=$1
    local gpu_group=$2  # 0 (GPUs 0-3), 1 (GPUs 4-7)
    local model_id=$3   # 1 or 2
    
    # Set GPU visibility based on group
    if [ $gpu_group -eq 0 ]; then
        export CUDA_VISIBLE_DEVICES="0,1,2,3"
        local port_base=20000
    else
        export CUDA_VISIBLE_DEVICES="4,5,6,7"
        local port_base=25000
    fi
    
    # Set a unique port for each process
    MASTER_PORT=$((port_base + RANDOM % 1000))

    echo "[Model ${model_id}] Starting training for dataset: ${dataset_name}"
    echo "[Model ${model_id}] Using GPUs: ${CUDA_VISIBLE_DEVICES}"
    echo "[Model ${model_id}] Using port: ${MASTER_PORT}"

    # --- MODIFICATION START ---
    # Get the prefix (e.g., "SINGLE" or "TOP3") from the dataset name
    # It takes the part before the first underscore '_'
    local sub_folder=$(echo ${dataset_name} | cut -d'_' -f1)

    # Output configuration
    local model_name_simple=$(basename ${BASE_MODEL_PATH})
    local run_name="${model_name_simple}-${dataset_name}-${TIMESTAMP}"
    # Create the full path including the new sub-folder
    local output_dir=${OUTPUT_BASE_DIR}/output/${sub_folder}/${run_name}
    
    echo "[Model ${model_id}] Creating output directory: ${output_dir}"
    # mkdir -p handles creation of $sub_folder automatically
    mkdir -p ${output_dir}
    # --- MODIFICATION END ---

    # VILA SFT arguments
    # (Adapted from sft.sh)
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
        --dataloader_num_workers 16 \
        --vflan_no_system_prompt True \
        --run_name ${run_name} \
        --report_to wandb"

    # Launch training
    echo "[Model ${model_id}] Starting torchrun for ${dataset_name}..."
    torchrun --nnodes=$NNODES --nproc_per_node=${NPROC_PER_NODE} \
             --master_addr=${MASTER_ADDR} \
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

# --- Parallel Training Loop ---

# List of datasets to train on (from default.yaml)
# DATASET_LIST=(
#     "TOP3_ACTION_REASONING_80K"
#     "TOP3_MULTIVIEW_REASONING_80K"
#     "TOP3_OTHER_80K"
#     "TOP3_POINTING_80K"
#     "TOP3_SPATIAL_REASONING_80K"
#     "TOP3_STATE_ESTIMATION_80K"
#     "TOP3_TASK_REASONING_80K"
#     "TOP3_TRAJECTORY_REASONING_80K"
# )
# DATASET_LIST=(
    # "SINGLE_PRISM_20K"
    # "SINGLE_REFSPATIAL_20K"
    # "SINGLE_ROBOSPATIAL_20K"
    # "SINGLE_SPATIAL457_20K"
# )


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
    "ALL_RESOURCES_400K"
)

# Group datasets into pairs for parallel execution
DATASET_PAIRS=()
for ((i=0; i<${#DATASET_LIST[@]}; i+=2)); do
    if [ $((i+1)) -lt ${#DATASET_LIST[@]} ]; then
        # Pair of datasets
        DATASET_PAIRS+=("${DATASET_LIST[i]},${DATASET_LIST[i+1]}")
    else
        # Single dataset (if odd number)
        DATASET_PAIRS+=("${DATASET_LIST[i]}")
    fi
done

echo "================================================================"
echo "VILA Training Plan:"
for ((i=0; i<${#DATASET_PAIRS[@]}; i++)); do
    IFS=',' read -ra PAIR <<< "${DATASET_PAIRS[i]}"
    if [ ${#PAIR[@]} -eq 2 ]; then
        echo "  Batch $((i+1)): ${PAIR[0]} + ${PAIR[1]} (parallel)"
    else
        echo "  Batch $((i+1)): ${PAIR[0]} (single)"
    fi
done
echo "================================================================"

# Execute training in parallel batches
for ((batch=0; batch<${#DATASET_PAIRS[@]}; batch++)); do
    IFS=',' read -ra CURRENT_PAIR <<< "${DATASET_PAIRS[batch]}"
    
    echo ""
    echo "================================================================"
    echo "===== BATCH $((batch+1))/${#DATASET_PAIRS[@]} ====="
    
    if [ ${#CURRENT_PAIR[@]} -eq 2 ]; then
        echo "===== Running ${CURRENT_PAIR[0]} (GPUs 0-3) and ${CURRENT_PAIR[1]} (GPUs 4-7) in parallel ====="
        
        # Start both trainings in background
        (run_training "${CURRENT_PAIR[0]}" 0 1) &
        PID1=$!
        
        (run_training "${CURRENT_PAIR[1]}" 1 2) &
        PID2=$!
        
        # Wait for both to complete
        echo "Waiting for parallel training to complete..."
        echo "  Model 1 (${CURRENT_PAIR[0]}) PID: $PID1"
        echo "  Model 2 (${CURRENT_PAIR[1]}) PID: $PID2"
        
        wait $PID1
        EXIT1=$?
        wait $PID2
        EXIT2=$?
        
        # Check results
        if [ $EXIT1 -ne 0 ]; then
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!!!! Model 1 training (${CURRENT_PAIR[0]}) failed. Halting script. !!!!!"
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            # Kill the other process if still running
            kill $PID2 2>/dev/null
            exit 1
        fi
        
        if [ $EXIT2 -ne 0 ]; then
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!!!! Model 2 training (${CURRENT_PAIR[1]}) failed. Halting script. !!!!!"
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit 1
        fi
        
        echo "✅ Batch $((batch+1)) completed successfully!"
        
    else
        # Single dataset (odd number case)
        echo "===== Running ${CURRENT_PAIR[0]} (single model on GPUs 0-3) ====="
        
        run_training "${CURRENT_PAIR[0]}" 0 1
        
        if [ $? -ne 0 ]; then
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!!!! Training for dataset ${CURRENT_PAIR[0]} failed. Halting script. !!!!!"
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit 1
        fi
        
        echo "✅ ${CURRENT_PAIR[0]} training completed successfully"
    fi
    
    echo ""
done

echo "================================================================"
echo "===== All VILA training runs completed successfully! ====="
echo "================================================================"
echo "All outputs have been saved to: ${OUTPUT_BASE_DIR}/output/"
echo ""
echo "Final output directories:"
# --- MODIFICATION START ---
# Update the final summary loop to reflect the new directory structure
for dataset_name in "${DATASET_LIST[@]}"; do
    # Repeat the logic to find the sub_folder
    local sub_folder=$(echo ${dataset_name} | cut -d'_' -f1)
    model_name_simple=$(basename ${BASE_MODEL_PATH})
    run_name="${model_name_simple}-${dataset_name}-${TIMESTAMP}"
    # Print the correct, new path
    echo "  - ${dataset_name}: ${OUTPUT_BASE_DIR}/output/${sub_folder}/${run_name}"
done
# --- MODIFICATION END ---

echo ""
echo "Training Summary:"
echo "  Total datasets: ${#DATASET_LIST[@]}"
echo "  Parallel batches: ${#DATASET_PAIRS[@]}"
echo "  Timestamp: ${TIMESTAMP}"
echo "  GPU allocation: 4 GPUs per model (0-3, 4-7)"