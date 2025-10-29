#!/bin/bash

# ==============================================================================
# Training Script: Llama 3.2 1B for LaTeX OCR with SigLIP
# ==============================================================================
# This script trains the projector adapter for LaTeX OCR task
# Input: Image of mathematical expression
# Output: LaTeX code
# Dataset: lukbl/LaTeX-OCR-dataset (165K samples)
# ==============================================================================
#
# HOW TO RUN:
#   bash script/train/train_latex_ocr_llama3_1b_siglip.sh
#
# MONITORING PROGRESS:
#   1. Progress bars will show in terminal (epochs, steps, speed)
#   2. TensorBoard for visual metrics:
#      tensorboard --logdir=./checkpoints/bunny-llama3_1b-latex-ocr-siglip
#      Then open: http://localhost:6006
#   3. Check log file:
#      tail -f ./checkpoints/bunny-llama3_1b-latex-ocr-siglip/log.txt
#
# ==============================================================================

# Model configuration
MODEL_TYPE=llama3_1b
MODEL_BASE=meta-llama/Llama-3.2-1B
OUTPUT_DIR=bunny-llama3_1b-latex-ocr-siglip

# Create output directory
mkdir -p ./checkpoints/$OUTPUT_DIR

# ==============================================================================
# Data Configuration
# ==============================================================================

# These paths are set after running prepare_latex_ocr_data.py
DATA_PATH=/Cognitivelab/data/latex_ocr/latex_ocr_train.json
IMAGE_FOLDER=/Cognitivelab/data/latex_ocr/images

# Vision encoder - SigLIP (better than CLIP!)
VISION_TOWER=google/siglip-so400m-patch14-384

# ==============================================================================
# Training Configuration for LaTeX OCR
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
    --image_aspect_ratio pad \
    --bf16 True \
    --output_dir ./checkpoints/$OUTPUT_DIR \
    --num_train_epochs 5 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "epoch" \
    --eval_steps 500 \
    --save_strategy "epoch" \
    --save_steps 2000 \
    --save_total_limit 3 \
    --learning_rate 1e-3 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --logging_first_step True \
    --tf32 True \
    --model_max_length 512 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard \
    --disable_tqdm False | tee 2>&1 ./checkpoints/$OUTPUT_DIR/log.txt

# ==============================================================================
# After training completes:
# ==============================================================================

echo ""
echo "========================================================================"
echo "Training complete!"
echo "========================================================================"
echo "Trained projector saved to: ./checkpoints/$OUTPUT_DIR/mm_projector.bin"
echo ""
echo "To use the trained model:"
echo "  1. Update config to use SigLIP: python update_config_to_siglip.py"
echo "  2. Copy trained projector: cp ./checkpoints/$OUTPUT_DIR/mm_projector.bin configs/bunny-llama3-1b/"
echo "  3. Test: python script/llama3_1b_inference_fixed.py"
echo "========================================================================"
