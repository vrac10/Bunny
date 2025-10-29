# ==============================================================================
# Training Script: Llama 3.2 1B for LaTeX OCR with SigLIP (PowerShell)
# ==============================================================================
# This script trains the projector adapter for LaTeX OCR task
# Input: Image of mathematical expression
# Output: LaTeX code
# Dataset: lukbl/LaTeX-OCR-dataset (165K samples)
# ==============================================================================
#
# HOW TO RUN:
#   cd C:\Users\rachit\Desktop\Projects\Cognitivelab\Bunny
#   .\script\train\train_latex_ocr_llama3_1b_siglip.ps1
#
# MONITORING PROGRESS:
#   1. Progress bars will show in terminal (epochs, steps, speed)
#   2. TensorBoard for visual metrics:
#      tensorboard --logdir=.\checkpoints\bunny-llama3_1b-latex-ocr-siglip
#      Then open: http://localhost:6006
#   3. Check log file:
#      Get-Content .\checkpoints\bunny-llama3_1b-latex-ocr-siglip\log.txt -Wait
#
# ==============================================================================

# Change to Bunny directory
Set-Location "C:\Users\rachit\Desktop\Projects\Cognitivelab\Bunny"

# Set PYTHONPATH so Python can find the bunny module
$env:PYTHONPATH = "C:\Users\rachit\Desktop\Projects\Cognitivelab\Bunny;$env:PYTHONPATH"

# Model configuration
$MODEL_TYPE = "llama3_1b"
$MODEL_BASE = "meta-llama/Llama-3.2-1B"
$OUTPUT_DIR = "bunny-llama3_1b-latex-ocr-siglip"

# Create output directory
New-Item -ItemType Directory -Force -Path ".\checkpoints\$OUTPUT_DIR" | Out-Null

# ==============================================================================
# Data Configuration
# ==============================================================================

# These paths are set after running prepare_latex_ocr_data.py
$DATA_PATH = "C:\Users\rachit\Desktop\Projects\Cognitivelab\data\latex_ocr\latex_ocr_train.json"
$IMAGE_FOLDER = "C:\Users\rachit\Desktop\Projects\Cognitivelab\data\latex_ocr\images"

# Vision encoder - SigLIP (better than CLIP!)
$VISION_TOWER = "google/siglip-so400m-patch14-384"

# ==============================================================================
# Training Configuration for LaTeX OCR
# ==============================================================================

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Starting LaTeX OCR Training" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Output: .\checkpoints\$OUTPUT_DIR" -ForegroundColor Green
Write-Host ""

python bunny/train/train.py `
    --model_name_or_path "$MODEL_BASE" `
    --model_type "$MODEL_TYPE" `
    --version "plain" `
    --data_path "$DATA_PATH" `
    --image_folder "$IMAGE_FOLDER" `
    --vision_tower "$VISION_TOWER" `
    --mm_projector_type "mlp2x_gelu" `
    --tune_mm_mlp_adapter "True" `
    --image_aspect_ratio "pad" `
    --bf16 "True" `
    --output_dir ".\checkpoints\$OUTPUT_DIR" `
    --num_train_epochs "5" `
    --per_device_train_batch_size "4" `
    --gradient_accumulation_steps "8" `
    --save_steps "2000" `
    --save_total_limit "3" `
    --learning_rate "1e-3" `
    --weight_decay "0.01" `
    --warmup_ratio "0.05" `
    --lr_scheduler_type "cosine" `
    --logging_steps "10" `
    --tf32 "True" `
    --model_max_length "512" `
    --gradient_checkpointing "True" `
    --dataloader_num_workers "4" `
    --lazy_preprocess "True" `
    --report_to "tensorboard" | Tee-Object -FilePath ".\checkpoints\$OUTPUT_DIR\log.txt"

# ==============================================================================
# After training completes:
# ==============================================================================

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "Training complete!" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "Trained projector saved to: .\checkpoints\$OUTPUT_DIR\mm_projector.bin"
Write-Host ""
Write-Host "To use the trained model:"
Write-Host "  1. Update config to use SigLIP: python update_config_to_siglip.py"
Write-Host "  2. Copy trained projector: copy .\checkpoints\$OUTPUT_DIR\mm_projector.bin configs\bunny-llama3-1b\"
Write-Host "  3. Test: python script\llama3_1b_inference_fixed.py"
Write-Host "======================================================================"
