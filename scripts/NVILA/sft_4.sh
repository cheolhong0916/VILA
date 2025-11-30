#!/bin/bash

# =================================================================
# VILA Serial Finetuning Script (1 Node, 1 GPU)
# =================================================================
# Single GPU training on GPU 4
# =================================================================

# --- Common Configuration ---

# Distributed training config
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
NNODES=${WORLD_SIZE:-1}
TOTAL_GPUS=$(nvidia-smi --list-gpus | wc -l)
NPROC_PER_NODE=1 # 1 GPU only

# DeepSpeed configuration (relative to VILA project root)
DEEPSPEED_CONFIG=scripts/zero2.json  # zero2 for single GPU (zero3도 가능하지만 zero2가 더 효율적)

# VILA base model to fine-tune
# BASE_MODEL_PATH="Efficient-Large-Model/NVILA-Lite-2B"
BASE_MODEL_PATH="Efficient-Large-Model/NVILA-8B"

# VILA training entrypoint
ENTRY_FILE=llava/train/train_mem.py

# --- Hyperparameters for A100 80GB (Single GPU) ---
PER_DEVICE_BATCH_SIZE=1  # 단일 GPU라서 배치 사이즈 늘림
GRADIENT_ACCUMULATION_STEPS=16  # 총 effective batch size 유지
LR=2e-5

# --- Output Configuration ---
OUTPUT_BASE_DIR="/data/shared/Qwen/mydisk"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Create base output directory
echo "Creating VILA output base directory: ${OUTPUT_BASE_DIR}"
mkdir -p ${OUTPUT_BASE_DIR}/output

echo "================================================================"
echo "GPU Configuration:"
echo "Total GPUs: ${TOTAL_GPUS}"
echo "Using single GPU: 4"
echo "================================================================"

# --- Function to run training ---
run_training() {
    local dataset_name=$1
    local model_id=1
    
    local port_base=25000
    MASTER_PORT=$((port_base + RANDOM % 1000))

    # NCCL 설정
    export NCCL_DEBUG=WARN
    export NCCL_IB_DISABLE=1
    
    echo "[Model ${model_id}] Starting training for dataset: ${dataset_name}"
    echo "[Model ${model_id}] Using GPU: 4"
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

    # Launch training with deepspeed - single GPU
    echo "[Model ${model_id}] Starting deepspeed for ${dataset_name}..."
    deepspeed --include localhost:4 \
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

# --- Dataset List ---
DATASET_LIST=(
    "DATA_SCALE_EXP_80K"
    # "DATA_SCALE_EXP_400K"
    # "DATA_SCALE_EXP_800K"
)

echo "================================================================"
echo "VILA Training Plan (Serial on GPU 4):"
for ((i=0; i<${#DATASET_LIST[@]}; i++)); do
    echo "  Task $((i+1)): ${DATASET_LIST[i]}"
done
echo "================================================================"

# Execute training serially
for ((i=0; i<${#DATASET_LIST[@]}; i++)); do
    dataset_name="${DATASET_LIST[i]}"
    
    echo ""
    echo "================================================================"
    echo "===== Running Task $((i+1))/${#DATASET_LIST[@]}: ${dataset_name} ====="
    echo "================================================================"
    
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