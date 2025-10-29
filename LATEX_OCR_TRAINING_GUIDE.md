# Training Guide: LaTeX OCR with Llama 3.2 1B + SigLIP

Complete guide to train your model for LaTeX OCR using the lukbl/LaTeX-OCR-dataset.

---

## 📋 **Overview**

**Task**: Image of math equation → LaTeX code
**Dataset**: 165,244 samples (158K train, 6.7K val)
**Model**: Llama 3.2 1B + SigLIP-SO-400M
**Training time**: ~4-6 hours on A100 GPU

**Example:**
```
Input Image: [x² + y² = z²]
Output: "x^{2} + y^{2} = z^{2}"
```

---

## 🚀 **Quick Start (5 Steps)**

### **Step 1: Prepare Data**

```bash
cd C:\Users\rachit\Desktop\Projects\Cognitivelab\Bunny

# Convert HuggingFace dataset to Bunny format
# This downloads dataset and converts it
python prepare_latex_ocr_data.py
```

**What this does:**
- Downloads `lukbl/LaTeX-OCR-dataset` from HuggingFace
- Converts to Bunny JSON format
- Saves 165K images as PNG files
- Creates `data/latex_ocr/latex_ocr_train.json`
- Takes ~10-15 minutes

**Output structure:**
```
data/latex_ocr/
├── latex_ocr_train.json       # Training data (158K samples)
├── latex_ocr_val.json          # Validation data (6.7K samples)
└── images/
    ├── train/
    │   ├── latex_000000.png
    │   ├── latex_000001.png
    │   └── ... (158K images)
    └── val/
        ├── latex_000000.png
        └── ... (6.7K images)
```

**Optional - Test with smaller dataset:**
```bash
# Use only 10K samples for quick testing
python prepare_latex_ocr_data.py --num_samples 10000
```

---

### **Step 2: Update Config to Use SigLIP**

```bash
# Switch from CLIP to SigLIP
python update_config_to_siglip.py
```

**What changes:**
```json
// Before (CLIP):
{
  "mm_vision_tower": "openai/clip-vit-large-patch14-336",
  "mm_hidden_size": 1024
}

// After (SigLIP):
{
  "mm_vision_tower": "google/siglip-so400m-patch14-384",
  "mm_hidden_size": 1152
}
```

**Why SigLIP?**
- Better performance on OCR tasks
- More efficient training
- Higher accuracy

---

### **Step 3: Check GPU and Dependencies**

```bash
# Check GPU
nvidia-smi

# Install required packages
pip install torch torchvision transformers accelerate deepspeed
pip install datasets sentencepiece tokenizers pillow
pip install bitsandbytes  # Optional: for 4-bit training
```

**GPU Requirements:**
- Minimum: 1x A100 40GB or V100 32GB
- Recommended: 1x A100 80GB

**If limited GPU memory:**
- Use smaller batch size: `--per_device_train_batch_size 8`
- Use 4-bit quantization: add `--load_4bit True`

---

### **Step 4: Run Training**

```bash
# Make script executable (if on Linux/Mac)
chmod +x script/train/train_latex_ocr_llama3_1b_siglip.sh

# Start training
bash script/train/train_latex_ocr_llama3_1b_siglip.sh
```

**Training will:**
1. Download Llama 3.2 1B from HuggingFace (~2.5 GB)
2. Download SigLIP-SO-400M (~1.5 GB)
3. Initialize random projector
4. Train for 5 epochs (~4-6 hours)
5. Save checkpoints every 2000 steps
6. Save final model to `./checkpoints/bunny-llama3_1b-latex-ocr-siglip/`

**Monitor training:**
```bash
# Watch training log
tail -f ./checkpoints/bunny-llama3_1b-latex-ocr-siglip/log.txt

# Check GPU usage
watch -n 1 nvidia-smi
```

**Expected progress:**
```
Step 0:    loss=5.234    (random projector)
Step 1000: loss=2.145    (learning)
Step 5000: loss=0.892    (getting good)
Step 10000: loss=0.234   (converged!)
```

---

### **Step 5: Use Trained Model**

```bash
# Copy trained projector to config directory
cp ./checkpoints/bunny-llama3_1b-latex-ocr-siglip/mm_projector.bin \
   configs/bunny-llama3-1b/

# Test with inference script
python script/llama3_1b_inference_fixed.py
```

**Expected output:**
```
Input: [Image of: x² + y² = z²]
Output: "x^{2} + y^{2} = z^{2}"  ✅
```

---

## 📊 **Dataset Details**

### **Format**

Each sample in JSON:
```json
{
  "id": "latex_ocr_train_0",
  "image": "images/train/latex_000000.png",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nConvert this mathematical expression to LaTeX code."
    },
    {
      "from": "gpt",
      "value": "x^{2} + y^{2} = z^{2}"
    }
  ]
}
```

### **Statistics**

| Metric | Value |
|--------|-------|
| Total samples | 165,244 |
| Training samples | 158,479 |
| Validation samples | 6,765 |
| Image size | Varies (grayscale, converted to RGB) |
| Typical resolution | 192×64 to 400×200 pixels |
| LaTeX length | 10-200 characters |

### **Sample Types**

The dataset includes diverse mathematical expressions:
- Simple equations: `x + y = z`
- Powers and roots: `x^{2}`, `\sqrt{x}`
- Fractions: `\frac{a}{b}`
- Integrals: `\int_{0}^{\infty} f(x) dx`
- Matrices: `\begin{pmatrix} a & b \\ c & d \end{pmatrix}`
- Greek letters: `\alpha`, `\beta`, `\gamma`
- Summations: `\sum_{i=1}^{n} i`

---

## ⚙️ **Training Configuration**

### **Key Hyperparameters**

```bash
--num_train_epochs 5              # 5 full passes through data
--per_device_train_batch_size 16  # 16 samples per GPU
--gradient_accumulation_steps 2   # Effective batch = 32
--learning_rate 1e-3              # Higher LR for faster convergence
--warmup_ratio 0.05               # 5% warmup
--save_steps 2000                 # Save every 2000 steps
--model_max_length 512            # Max LaTeX code length
```

### **What Gets Trained**

```
FROZEN (Not trained):
  ❄️ SigLIP vision encoder (~400M params)
  ❄️ Llama 3.2 1B base model (~1B params)

TRAINED (Updated):
  🔥 Projector adapter (~6.3M params)
```

### **Memory Usage**

| Configuration | GPU Memory | Speed |
|---------------|------------|-------|
| Full precision (FP32) | ~45 GB | Slow |
| Mixed precision (BF16) | ~22 GB | **Recommended** |
| 4-bit quantized | ~12 GB | Slower |

**Recommended for A100 40GB:**
```bash
--bf16 True
--per_device_train_batch_size 16
--gradient_accumulation_steps 2
```

**If out of memory:**
```bash
--per_device_train_batch_size 8   # Reduce batch size
--gradient_accumulation_steps 4   # Increase accumulation
--gradient_checkpointing True     # Save memory (already enabled)
```

---

## 🔧 **Customization**

### **Adjust Training Length**

```bash
# Quick test (1 epoch)
--num_train_epochs 1

# Standard training (5 epochs)  ← Recommended
--num_train_epochs 5

# Extended training (10 epochs)
--num_train_epochs 10
```

### **Change Vision Encoder**

```bash
# SigLIP SO-400M (recommended)
--vision_tower google/siglip-so400m-patch14-384

# SigLIP Base (faster, less accurate)
--vision_tower google/siglip-base-patch16-224

# SigLIP Large (slower, more accurate)
--vision_tower google/siglip-large-patch16-384

# CLIP (if you prefer)
--vision_tower openai/clip-vit-large-patch14-336
```

### **Adjust Learning Rate**

```bash
# LaTeX OCR (structured output)
--learning_rate 1e-3   # ← Current, recommended

# General vision tasks
--learning_rate 5e-4   # Lower for natural images

# Fine-tuning pretrained projector
--learning_rate 1e-4   # Much lower
```

---

## 📈 **Monitoring Training**

### **Check Loss Convergence**

```bash
# View loss progression
grep "loss=" ./checkpoints/bunny-llama3_1b-latex-ocr-siglip/log.txt | tail -20
```

**Good training:**
```
Step 0:    loss=5.234
Step 1000: loss=2.145
Step 2000: loss=1.456
Step 3000: loss=0.892
Step 4000: loss=0.456
Step 5000: loss=0.234  ← Converged
```

**Problem signs:**
```
# Not converging (loss stays high)
Step 5000: loss=4.567  ← Too high, increase LR or train longer

# Overfitting (loss goes back up)
Step 5000: loss=0.123
Step 6000: loss=0.345  ← Stop training, reduce epochs
```

### **Validation During Training**

The script doesn't validate by default. To enable:

Edit the training script and add:
```bash
--evaluation_strategy "steps" \
--eval_steps 2000 \
--data_path_val ./data/latex_ocr/latex_ocr_val.json \
```

---

## 🧪 **Testing Your Model**

### **Quick Test Script**

Create `test_latex_ocr.py`:
```python
import torch
from PIL import Image
import sys, os
sys.path.append(os.path.dirname(__file__))

from bunny.model.builder import load_pretrained_model
from bunny.util.utils import disable_torch_init

disable_torch_init()

# Load model
tokenizer, model, image_processor, _ = load_pretrained_model(
    model_path='configs/bunny-llama3-1b',
    model_base='meta-llama/Llama-3.2-1B',
    model_name='llama3_1b',
    model_type='llama3_1b',
    device='cuda'
)

# Load test image
image = Image.open('test_equation.png').convert('RGB')
image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

# Prepare prompt
prompt = "Convert this mathematical expression to LaTeX code."
input_ids = tokenizer(f"<image>\n{prompt}", return_tensors='pt').input_ids.to('cuda')

# Generate
with torch.inference_mode():
    output_ids = model.generate(
        input_ids,
        images=image_tensor.unsqueeze(0).to(dtype=torch.float16, device='cuda'),
        max_new_tokens=200,
        use_cache=True
    )

output = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
print(f"LaTeX: {output}")
```

---

## ❓ **Troubleshooting**

### **CUDA Out of Memory**

```bash
# Solution 1: Reduce batch size
--per_device_train_batch_size 8

# Solution 2: Use gradient accumulation
--gradient_accumulation_steps 4

# Solution 3: Enable 4-bit training
--load_4bit True
```

### **Training Too Slow**

```bash
# Solution 1: Use smaller dataset
python prepare_latex_ocr_data.py --num_samples 50000

# Solution 2: Increase batch size (if GPU allows)
--per_device_train_batch_size 32

# Solution 3: Reduce epochs
--num_train_epochs 3
```

### **Loss Not Decreasing**

```bash
# Solution 1: Increase learning rate
--learning_rate 2e-3

# Solution 2: Check data
python prepare_latex_ocr_data.py  # Re-run conversion

# Solution 3: Train longer
--num_train_epochs 10
```

### **Model Produces Gibberish**

**Possible causes:**
1. Training not complete → Wait for training to finish
2. Wrong projector loaded → Check `mm_projector.bin` path
3. Config mismatch → Run `update_config_to_siglip.py` again

---

## 📊 **Expected Results**

### **After Training**

| Input | Expected Output | Quality |
|-------|-----------------|---------|
| `x² + y²` | `x^{2} + y^{2}` | ✅ Excellent |
| `∫f(x)dx` | `\int f(x) dx` | ✅ Good |
| `Σᵢ₌₁ⁿ i` | `\sum_{i=1}^{n} i` | ✅ Good |
| Complex matrices | Accurate LaTeX | ✅ Very Good |

### **Performance Metrics**

After 5 epochs on full dataset:
- **Character Accuracy**: ~95-98%
- **Exact Match**: ~85-90%
- **Inference Speed**: ~50-100 ms per image (A100)

---

## 🎯 **Next Steps After Training**

1. **Evaluate on test set**
   - Calculate exact match accuracy
   - Check for common errors

2. **Fine-tune further** (optional)
   - If accuracy not satisfactory, train 2-3 more epochs
   - Try lower learning rate: `1e-4`

3. **Deploy your model**
   - Package model for inference
   - Create API endpoint
   - Build web interface

4. **Expand to more tasks**
   - Add handwritten equations
   - Support other OCR tasks
   - Train on multi-modal documents

---

## 📝 **Summary**

```bash
# Complete training pipeline:

# 1. Prepare data
python prepare_latex_ocr_data.py

# 2. Update config
python update_config_to_siglip.py

# 3. Train model
bash script/train/train_latex_ocr_llama3_1b_siglip.sh

# 4. Copy trained projector
cp ./checkpoints/bunny-llama3_1b-latex-ocr-siglip/mm_projector.bin \
   configs/bunny-llama3-1b/

# 5. Test
python script/llama3_1b_inference_fixed.py
```

**Training time**: ~4-6 hours
**GPU required**: A100 40GB+
**Disk space**: ~10 GB (dataset + checkpoints)
**Final model**: ~2.5 GB (base model) + 24 MB (projector)

---

Good luck with your LaTeX OCR training! 🚀
