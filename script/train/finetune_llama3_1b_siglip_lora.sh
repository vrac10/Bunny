#!/bin/bash

# ==============================================================================
# Fine-tuning Script: Llama 3.2 1B with SigLIP (LoRA)
# ==============================================================================
# This script fine-tunes the FULL model using LoRA (Low-Rank Adaptation):
#   - Vision encoder: frozen
#   - Projector: trainable
#   - Language model: LoRA adapters only
#
# Stage: FINETUNE (requires pretrained projector from pretrain stage)
# ==============================================================================

MODEL_TYPE=llama3_1b
MODEL_BASE=meta-llama/Llama-3.2-1B
PRETRAIN_DIR=bunny-llama3_1b-siglip-pretrain
OUTPUT_DIR=bunny-lora-llama3_1b-siglip

mkdir -p ./checkpoints-$MODEL_TYPE/$OUTPUT_DIR

# ==============================================================================
# IMPORTANT: Configure these paths!
# ==============================================================================

# Vision tower (same as pretrain)
VISION_TOWER=google/siglip-so400m-patch14-384

# Pretrained projector from previous stage
PRETRAIN_MM_ADAPTER=./checkpoints-pretrain/$PRETRAIN_DIR/mm_projector.bin

# Fine-tuning data (instruction-following dataset)
DATA_PATH=./data/finetune/bunny_695k.json
IMAGE_FOLDER=./data/finetune/images

# ==============================================================================
# Training with LoRA
# ==============================================================================

deepspeed bunny/train/train.py \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --mm_projector_lr 2e-5 \
    --deepspeed ./script/deepspeed/zero3.json \
    --model_name_or_path $MODEL_BASE \
    --model_type $MODEL_TYPE \
    --version bunny \
    --data_path $DATA_PATH \
    --image_folder $IMAGE_FOLDER \
    --vision_tower $VISION_TOWER \
    --pretrain_mm_mlp_adapter $PRETRAIN_MM_ADAPTER \
    --mm_projector_type mlp2x_gelu \
    --image_aspect_ratio pad \
    --group_by_modality_length False \
    --bf16 True \
    --output_dir ./checkpoints-$MODEL_TYPE/$OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none | tee 2>&1 ./checkpoints-$MODEL_TYPE/$OUTPUT_DIR/log.txt

# ==============================================================================
# After training, merge LoRA weights and save complete model:
#   python script/merge_lora_weights.py \
#     --model-path ./checkpoints-$MODEL_TYPE/$OUTPUT_DIR \
#     --model-base $MODEL_BASE \
#     --model-type $MODEL_TYPE \
#     --save-model-path ./final_model/bunny-llama3_1b-siglip
# ==============================================================================
