import torch
import transformers
from PIL import Image
import warnings
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from bunny.model.builder import load_pretrained_model
from bunny.util.utils import disable_torch_init

# disable some warnings
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
warnings.filterwarnings('ignore')

# set device
device = 'cuda'  # or cpu

print("Loading model...")
disable_torch_init()

# Load model
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path='configs/bunny-llama3-1b',
    model_base='meta-llama/Llama-3.2-1B',
    model_name='llama3_1b',
    model_type='llama3_1b',
    device=device
)

print("Model loaded!")

# Simple text test
text = "Hello, how are you?"
input_ids = tokenizer(text, return_tensors='pt').input_ids.to(device)

print(f"\nGenerating from: '{text}'")

with torch.inference_mode():
    output_ids = model.generate(
        input_ids,
        max_new_tokens=20,
        use_cache=True,
        repetition_penalty=1.0
    )

output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
try:
    print(f"Output: {output}")
except UnicodeEncodeError:
    print(f"Output: {output.encode('ascii', 'replace').decode('ascii')}")
print("\nSUCCESS!")
