# Training Guide: Llama 3.2 1B with SigLIP

Complete guide to train your llama3_1b model with SigLIP vision encoder.

---

## Table of Contents
1. [Overview](#overview)
2. [Why SigLIP?](#why-siglip)
3. [Training Stages](#training-stages)
4. [Requirements](#requirements)
5. [Data Preparation](#data-preparation)
6. [Configuration](#configuration)
7. [Step-by-Step Training](#step-by-step-training)
8. [Inference with Trained Model](#inference)

---

## Overview

**Training Pipeline:**
```
Stage 1: PRETRAIN     Stage 2: FINETUNE
┌─────────────────┐   ┌──────────────────┐
│ Train Projector │ → │ LoRA Fine-tuning │
│   (Adapter)     │   │  (Full Model)    │
└─────────────────┘   └──────────────────┘
     Required            Optional
    (~12 hours)         (~24 hours)
```

**What gets trained:**
- Stage 1 (Pretrain): Only the projector (8.4M params)
- Stage 2 (Finetune): Projector + LoRA adapters in LLM (~50M params)

**What stays frozen:**
- SigLIP vision encoder (always frozen)
- Llama 3.2 1B base weights (frozen in stage 1, LoRA in stage 2)

---

## Why SigLIP?

**SigLIP vs CLIP:**

| Feature | CLIP | SigLIP |
|---------|------|--------|
| Training | Contrastive loss | Sigmoid loss |
| Performance | Good | **Better** |
| Efficiency | Standard | **More efficient** |
| Zero-shot | Excellent | **Excellent++** |

**SigLIP Models Available:**

| Model | HuggingFace ID | Params | Resolution | Recommended |
|-------|---------------|---------|------------|-------------|
| Base | `google/siglip-base-patch16-224` | 86M | 224x224 | Fast training |
| SO-400M | `google/siglip-so400m-patch14-384` | 400M | 384x384 | **Best quality** ✅ |
| Large | `google/siglip-large-patch16-384` | 428M | 384x384 | Highest quality |

**Recommendation:** Use `google/siglip-so400m-patch14-384` for best balance.

---

## Training Stages

### Stage 1: Pretrain (REQUIRED)

**Goal:** Train the projector to translate SigLIP features → Llama embeddings

**What trains:**
- ✅ Projector (8.4M params)

**What's frozen:**
- ❌ SigLIP encoder
- ❌ Llama 3.2 1B

**Dataset:** Image-caption pairs (e.g., LAION, CC3M, COCO)

**Output:** `mm_projector.bin` (32 MB)

**Time:** ~12 hours on single A100

### Stage 2: Finetune with LoRA (OPTIONAL)

**Goal:** Instruction-tune the full model for better conversational ability

**What trains:**
- ✅ Projector (continued training)
- ✅ LoRA adapters in Llama (~42M params)

**What's frozen:**
- ❌ SigLIP encoder
- ❌ Llama 3.2 1B base weights

**Dataset:** Instruction-following (e.g., LLaVA-Instruct, ShareGPT-4V)

**Output:** Full model checkpoint with LoRA weights

**Time:** ~24 hours on single A100

---

## Requirements

### Hardware

**Minimum (with optimizations):**
- GPU: 1x NVIDIA A100 40GB or equivalent
- RAM: 64GB
- Storage: 500GB SSD

**Recommended:**
- GPU: 1x NVIDIA A100 80GB or 2x A100 40GB
- RAM: 128GB
- Storage: 1TB NVMe SSD

**Memory Optimization Options:**
```bash
# For limited GPU memory:
--load_4bit True                    # Use 4-bit quantization
--per_device_train_batch_size 4     # Reduce batch size
--gradient_accumulation_steps 8     # Increase accumulation
```

### Software

```bash
# CUDA 11.8+ or 12.1+
nvidia-smi

# Python packages
pip install torch torchvision transformers accelerate deepspeed
pip install peft sentencepiece tokenizers pillow
pip install bitsandbytes  # For 4-bit training
```

### Disk Space

- Base model downloads: ~3 GB
- SigLIP model: ~1.5 GB
- Training data: 50-200 GB (depends on dataset)
- Checkpoints: ~10 GB per checkpoint

---

## Data Preparation

### Stage 1: Pretrain Data Format

Your data should be in JSON format:

**File: `data/pretrain/bunny_pretrain_laion_2m.json`**

```json
[
  {
    "id": "0001",
    "image": "image_0001.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nProvide a brief description of the given image."
      },
      {
        "from": "gpt",
        "value": "A red car parked on a street next to a building."
      }
    ]
  },
  {
    "id": "0002",
    "image": "image_0002.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nDescribe this image."
      },
      {
        "from": "gpt",
        "value": "A cat sitting on a windowsill looking outside."
      }
    ]
  }
]
```

**Image folder structure:**
```
data/pretrain/
├── bunny_pretrain_laion_2m.json
└── images/
    ├── image_0001.jpg
    ├── image_0002.jpg
    └── ...
```

### Popular Datasets for Pretrain

1. **LAION-2B Subset** (Recommended)
   - Size: 2M image-caption pairs
   - Download: https://laion.ai/blog/laion-5b/
   - Pre-filtered for quality

2. **CC3M (Conceptual Captions)**
   - Size: 3.3M image-caption pairs
   - Download: https://github.com/google-research-datasets/conceptual-captions

3. **COCO Captions**
   - Size: 500K images with 5 captions each
   - Download: https://cocodataset.org/

### Stage 2: Finetune Data Format

**File: `data/finetune/bunny_695k.json`**

```json
[
  {
    "id": "0001",
    "image": "train2017/000000000001.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nWhat is happening in this image?"
      },
      {
        "from": "gpt",
        "value": "The image shows a busy street with people crossing at a crosswalk. There are cars waiting at the traffic light, and buildings line both sides of the street."
      },
      {
        "from": "human",
        "value": "How many people can you see?"
      },
      {
        "from": "gpt",
        "value": "I can see approximately 8-10 people crossing the street."
      }
    ]
  }
]
```

### Popular Datasets for Finetune

1. **LLaVA-Instruct-150K**
   - Size: 150K instruction-image pairs
   - Download: https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K

2. **ShareGPT-4V**
   - Size: 100K high-quality conversations
   - Download: https://sharegpt4v.github.io/

3. **A-OKVQA**
   - Size: 24K question-answer pairs
   - Download: https://allenai.org/project/a-okvqa/

---

## Configuration

### Update Config for SigLIP

**File: `configs/bunny-llama3-1b/config.json`**

Change the `mm_vision_tower` field:

**OLD (CLIP):**
```json
{
  "mm_vision_tower": "openai/clip-vit-large-patch14-336",
  "mm_hidden_size": 1024,
  ...
}
```

**NEW (SigLIP):**
```json
{
  "mm_vision_tower": "google/siglip-so400m-patch14-384",
  "mm_hidden_size": 1152,
  "mm_projector_type": "mlp2x_gelu",
  "hidden_size": 2048,
  "model_type": "bunny_llama3_1b",
  "use_mm_proj": true,
  ...
}
```

**Key changes:**
- `mm_vision_tower`: Changed to SigLIP model
- `mm_hidden_size`: Changed to 1152 (SigLIP-SO-400M output dimension)

**Important:** The `mm_hidden_size` depends on which SigLIP model you choose:
- `siglip-base-patch16-224`: 768
- `siglip-so400m-patch14-384`: **1152** ✅
- `siglip-large-patch16-384`: 1024

---

## Step-by-Step Training

### Step 1: Update Config

```bash
cd C:\Users\rachit\Desktop\Projects\Cognitivelab\Bunny

# Edit config file
notepad configs/bunny-llama3-1b/config.json

# Change mm_vision_tower to: google/siglip-so400m-patch14-384
# Change mm_hidden_size to: 1152
```

### Step 2: Prepare Data

```bash
# Create data directories
mkdir -p data/pretrain/images
mkdir -p data/finetune/images

# Download and prepare your dataset (LAION, CC3M, COCO, etc.)
# Convert to the JSON format shown above
```

### Step 3: Run Pretrain (Stage 1)

```bash
# Make script executable
chmod +x script/train/pretrain_llama3_1b_siglip.sh

# Edit the script to set your data paths
nano script/train/pretrain_llama3_1b_siglip.sh

# Run training
bash script/train/pretrain_llama3_1b_siglip.sh
```

**Training will:**
1. Download Llama 3.2 1B from HuggingFace (~2.5 GB)
2. Download SigLIP-SO-400M from HuggingFace (~1.5 GB)
3. Initialize random projector
4. Train projector on image-caption pairs
5. Save checkpoints to `./checkpoints-pretrain/bunny-llama3_1b-siglip-pretrain/`

**Monitor training:**
```bash
# Watch the log
tail -f ./checkpoints-pretrain/bunny-llama3_1b-siglip-pretrain/log.txt

# Check GPU usage
watch -n 1 nvidia-smi
```

**Expected output:**
```
Step 1000: loss=2.345
Step 2000: loss=1.892
Step 3000: loss=1.654
...
Step 24000: loss=0.987  # Saving checkpoint
```

### Step 4: Copy Trained Projector

```bash
# After pretrain completes, copy the trained projector
cp ./checkpoints-pretrain/bunny-llama3_1b-siglip-pretrain/mm_projector.bin \
   configs/bunny-llama3-1b/mm_projector.bin

# Now you can run inference with the trained projector!
```

### Step 5: (Optional) Fine-tune with LoRA

```bash
# Edit finetune script
nano script/train/finetune_llama3_1b_siglip_lora.sh

# Make sure PRETRAIN_MM_ADAPTER points to your trained projector
# Set your finetune data path

# Run finetuning
bash script/train/finetune_llama3_1b_siglip_lora.sh
```

### Step 6: Merge LoRA Weights (if you did Step 5)

```bash
python script/merge_lora_weights.py \
  --model-path ./checkpoints-llama3_1b/bunny-lora-llama3_1b-siglip \
  --model-base meta-llama/Llama-3.2-1B \
  --model-type llama3_1b \
  --save-model-path ./final_model/bunny-llama3_1b-siglip
```

---

## Inference with Trained Model

### Update Inference Script

After training, your model structure:
```
configs/bunny-llama3-1b/
├── config.json              # Updated with SigLIP config
└── mm_projector.bin         # Trained projector (not dummy!)
```

### Run Inference

```python
# The inference script stays the same!
python script/llama3_1b_inference.py
```

**What happens:**
1. Loads Llama 3.2 1B from HuggingFace
2. Loads SigLIP from HuggingFace (uses config.json)
3. Loads **trained** projector from `mm_projector.bin`
4. Processes your image and generates **meaningful** output!

**Example output NOW:**
```
Input Image: [cat sitting on couch]
Prompt: "What do you see?"
Output: "A gray cat sitting on a brown leather couch in a living room."
```

Compare to BEFORE training (random projector):
```
Output: "sdkjfh the asdf qwerty cat zxcv..."  # Gibberish
```

---

## Training Tips

### 1. Start Small
- Use a subset of data (10K-100K samples) for initial testing
- Verify loss decreases before scaling up
- Check generated outputs during training

### 2. Monitor Training
```bash
# Loss should decrease:
# Pretrain: Start ~3.0, End ~1.0
# Finetune: Start ~2.0, End ~0.5
```

### 3. Hyperparameter Tuning

**If loss is not decreasing:**
- Increase learning rate: `5e-4` → `1e-3`
- Check data format is correct
- Verify images load properly

**If loss plateaus early:**
- Decrease learning rate: `5e-4` → `2e-4`
- Increase training epochs
- Add more diverse data

**If running out of memory:**
- Reduce batch size: `8` → `4`
- Increase gradient accumulation: `4` → `8`
- Use 4-bit quantization: `--load_4bit True`

### 4. Validation

Test your model during training:
```bash
# Every few thousand steps, run inference
python script/llama3_1b_inference.py

# Check if outputs are improving:
# Early: gibberish or generic descriptions
# Middle: basic object recognition
# Late: detailed, accurate descriptions
```

---

## Troubleshooting

### CUDA Out of Memory
```bash
# Solution 1: Reduce batch size
--per_device_train_batch_size 4
--gradient_accumulation_steps 8

# Solution 2: Use quantization
--load_4bit True

# Solution 3: Enable CPU offloading
--deepspeed ./script/deepspeed/zero3_offload.json
```

### Data Loading Errors
```bash
# Check JSON format
python -m json.tool data/pretrain/bunny_pretrain_laion_2m.json

# Verify images exist
python -c "from PIL import Image; Image.open('data/pretrain/images/image_0001.jpg')"
```

### Slow Training
```bash
# Increase dataloader workers
--dataloader_num_workers 8

# Use faster storage (NVMe SSD)
# Enable mixed precision
--bf16 True --tf32 True
```

---

## Summary

**Training Llama 3.2 1B with SigLIP:**

1. ✅ Update `config.json` to use SigLIP
2. ✅ Prepare image-caption dataset
3. ✅ Run pretrain script (~12 hours)
4. ✅ Copy trained `mm_projector.bin` to config dir
5. ✅ Test with inference script
6. ✅ (Optional) Fine-tune with LoRA (~24 hours)
7. ✅ Enjoy your trained multimodal model!

**Result:** A working vision-language model that can understand images and answer questions about them!

---

## Next Steps

After successful training:
- Evaluate on benchmarks (MMBench, VQA, GQA)
- Try different SigLIP variants
- Experiment with projector architectures
- Share your model on HuggingFace!

Good luck with your training! 🚀
