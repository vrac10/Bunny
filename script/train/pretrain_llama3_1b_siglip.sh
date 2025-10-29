#!/bin/bash

# ==============================================================================
# Training Script: Llama 3.2 1B with SigLIP Vision Encoder
# ==============================================================================
# This script trains the projector adapter to connect SigLIP vision features
# to Llama 3.2 1B language embeddings.
#
# Stage: PRETRAIN (trains only the projector, freezes vision + language models)
# ==============================================================================

# Model configuration
MODEL_TYPE=llama3_1b
MODEL_BASE=meta-llama/Llama-3.2-1B  # HuggingFace model ID
OUTPUT_DIR=bunny-llama3_1b-siglip-pretrain

# Create output directory
mkdir -p ./checkpoints-pretrain/$OUTPUT_DIR

# ==============================================================================
# IMPORTANT: You need to set these paths before running!
# ==============================================================================

# 1. Vision Tower - Choose ONE of these SigLIP models from HuggingFace:
#    - google/siglip-so400m-patch14-384  (recommended, 400M params, 384x384)
#    - google/siglip-base-patch16-224     (smaller, 86M params, 224x224)
#    - google/siglip-large-patch16-384    (larger, 428M params, 384x384)
VISION_TOWER=google/siglip-so400m-patch14-384

# 2. Training Data - You need to prepare this (see DATA PREPARATION section below)
DATA_PATH=./data/pretrain/bunny_pretrain_laion_2m.json
IMAGE_FOLDER=./data/pretrain/images

# ==============================================================================
# Training Configuration
# ==============================================================================

deepspeed bunny/train/train.py \
    --deepspeed ./script/deepspeed/zero2.json \
    --model_name_or_path $MODEL_BASE \
    --model_type $MODEL_TYPE \
    --version plain \
    --data_path $DATA_PATH \
    --image_folder $IMAGE_FOLDER \
    --vision_tower $VISION_TOWER \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --image_aspect_ratio square \
    --bf16 True \
    --output_dir ./checkpoints-pretrain/$OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 24000 \
    --save_total_limit 1 \
    --learning_rate 5e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none | tee 2>&1 ./checkpoints-pretrain/$OUTPUT_DIR/log.txt

# ==============================================================================
# After training completes, the trained projector will be saved at:
#   ./checkpoints-pretrain/$OUTPUT_DIR/mm_projector.bin
#
# Copy this file to your config directory:
#   cp ./checkpoints-pretrain/$OUTPUT_DIR/mm_projector.bin configs/bunny-llama3-1b/
# ==============================================================================
