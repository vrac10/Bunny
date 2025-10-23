# Bunny Modal Training Pipeline

This directory contains Modal functions for training and running inference with the Bunny multimodal model (phi-1.5 + SigLIP) for OCR tasks.

## Setup

1. Install Modal:
```bash
pip install modal
```

2. Set up Modal authentication:
```bash
modal setup
```

3. Create secrets in Modal dashboard:
   - `huggingface-secret`: Your HuggingFace token
   - `wandb-secret`: Your Weights & Biases API key (optional)

## Pipeline Overview

The pipeline consists of several Modal functions that can be run independently:

### 1. Download Models (`download_models`)
Downloads required models to persistent storage:
- microsoft/phi-1_5 (base language model)
- google/siglip-so400m-patch14-384 (vision tower)
- BoyaWu10/bunny-pretrain-phi-1.5-siglip (pretrained projector)

### 2. Data Preparation (`data_prep_bunny`)
Prepares training data in the correct format. Currently a placeholder - implement your specific data loading logic.

### 3. Training (`train_bunny`)
Fine-tunes Bunny model with LoRA using DeepSpeed. Based on the original Colab training script.

### 4. Inference (`inference_bunny`)
Runs OCR inference on images using the trained model.

### 5. Evaluation (`eval_bunny`)
Evaluates model performance (placeholder - implement your evaluation metrics).

### 6. Pretraining (`pretrain_bunny`)
Pretrains the multimodal projector (placeholder for custom pretraining).

## Usage

### Deploy the app:
```bash
modal deploy modal_bunny4b_phi.py
```

### Run functions:

1. **Download models first** (required):
```bash
modal run modal_bunny4b_phi.py::download_models
```

2. **Prepare your training data**:
```bash
modal run modal_bunny4b_phi.py::data_prep_bunny
```

3. **Train the model**:
```bash
modal run modal_bunny4b_phi.py::train_bunny
```

4. **Run inference**:
```bash
modal run modal_bunny4b_phi.py::inference_bunny --image-data "/path/to/image.jpg"
```

5. **Evaluate the model**:
```bash
modal run modal_bunny4b_phi.py::eval_bunny
```

### Environment Configuration

Set these environment variables for custom GPU configurations:
- `SINGLE_GPU_CONFIG`: Default "a100-80gb:1"
- `A10_GPU_CONFIG`: Default "A10G:1"
- `L4_GPU_CONFIG`: Default "L4:1"

## File Structure

After running the pipeline, your persistent volume (`/data`) will contain:

```
/data/
├── models/
│   ├── phi-1_5/                    # Base language model
│   └── siglip-so400m-patch14-384/  # Vision tower
├── checkpoints-pretrain/
│   └── bunny-phi-1_5-pretrain/     # Pretrained projector
├── finetune/
│   └── latex_ocr.json             # Training data
├── checkpoints-phi-1.5/
│   └── bunny-lora-phi-1_5/        # Trained model
└── eval_results/
    └── eval_results.json          # Evaluation results
```

## Key Features

- **Persistent Storage**: All models and checkpoints are stored in Modal volumes
- **GPU/CPU Optimization**: CPU tasks (downloads, data prep) run on CPU instances, GPU tasks on GPU instances
- **DeepSpeed Integration**: Uses DeepSpeed for efficient training
- **LoRA Fine-tuning**: Memory-efficient fine-tuning with LoRA
- **Error Handling**: Comprehensive error handling and logging
- **Torch 2.6 Compatibility**: Patches for newer PyTorch versions

## Customization

To adapt this for your specific use case:

1. **Modify `data_prep_bunny`**: Implement your data loading and preprocessing logic
2. **Update training parameters**: Modify training arguments in `train_bunny`
3. **Implement evaluation**: Add your evaluation metrics in `eval_bunny`
4. **Custom pretraining**: Implement pretraining logic in `pretrain_bunny`

## Notes

- The pipeline is based on the Bunny framework (BAAI-DCAI/Bunny)
- Training uses LoRA for efficient fine-tuning
- Inference supports both file paths and base64-encoded images
- All functions use the same persistent volume for consistency
- GPU functions automatically handle model loading and device placement

## Troubleshooting

- Ensure all secrets are properly configured
- Check that models are downloaded before training
- Verify training data exists before running training
- Monitor logs in the Modal dashboard for detailed error messages