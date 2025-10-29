import torch
import transformers
from PIL import Image
import warnings
import sys
import os

# Add the bunny module to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from bunny.model.builder import load_pretrained_model
from bunny.util.utils import disable_torch_init
from bunny.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from bunny.conversation import conv_templates, SeparatorStyle
from bunny.util.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria

# disable some warnings
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
warnings.filterwarnings('ignore')

def main():
    # Configuration for Llama 3.2 1B
    model_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'bunny-llama3-1b')
    model_base = "meta-llama/Llama-3.2-1B"  # Load weights from HuggingFace
    model_name = "llama3_1b"
    model_type = "llama3_1b"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Loading Bunny Llama 3.2 1B model...")
    print(f"Device: {device}")
    
    # Load model
    disable_torch_init()
    
    try:
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path=model_path,
            model_base=model_base,
            model_name=model_name,
            model_type=model_type,
            device=device
        )
        
        print(f"Model loaded successfully!")
        print(f"Context length: {context_len}")
        print(f"Model type: {type(model)}")
        
        # Set up conversation
        conv_mode = "llama"  # Using llama conversation format
        conv = conv_templates[conv_mode].copy()
        
        # Example inference
        image_path = "Bunny/script/a.png"  # Change to your image path
        prompt = "What do you see in this image?"
        
        # Check if image exists
        if os.path.exists(image_path):
            image = Image.open(image_path).convert('RGB')
            image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            
            # Prepare conversation
            conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + prompt)
            conv.append_message(conv.roles[1], None)
            raw_prompt = conv.get_prompt()
            
            # Tokenize
            input_ids = tokenizer_image_token(raw_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)
            
            # Generate response
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.unsqueeze(0).to(device),
                    do_sample=True,
                    temperature=0.2,
                    max_new_tokens=512,
                    use_cache=True
                )
            
            outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            print(f"\nPrompt: {prompt}")
            try:
                print(f"Response: {outputs}")
            except UnicodeEncodeError:
                print(f"Response: {outputs.encode('ascii', 'replace').decode('ascii')}")
            
        else:
            print(f"Image not found at {image_path}")
            print("Testing text-only generation...")
            
            # Text-only test
            test_prompt = "Hello! Please introduce yourself."
            conv.append_message(conv.roles[0], test_prompt)
            conv.append_message(conv.roles[1], None)
            raw_prompt = conv.get_prompt()
            
            input_ids = tokenizer(raw_prompt, return_tensors='pt').input_ids.to(device)
            
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    do_sample=True,
                    temperature=0.2,
                    max_new_tokens=256,
                    use_cache=True
                )
            
            outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            print(f"\nPrompt: {test_prompt}")
            try:
                print(f"Response: {outputs}")
            except UnicodeEncodeError:
                print(f"Response: {outputs.encode('ascii', 'replace').decode('ascii')}")
            
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\\nTroubleshooting tips:")
        print("1. Make sure the model path is correct")
        print("2. Ensure you have the required model files")
        print("3. Check if you have enough GPU memory")
        print("4. Try using CPU instead of GPU")
        
        # Show model configuration that would be used
        print(f"\\nModel configuration that would be used:")
        print(f"- Model path: {model_path}")
        print(f"- Model type: {model_type}")
        print(f"- Device: {device}")

if __name__ == "__main__":
    main()