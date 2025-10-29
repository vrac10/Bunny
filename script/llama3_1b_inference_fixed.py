import torch
import transformers
from PIL import Image
import warnings
import sys
import os

# Add bunny to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from bunny.model.builder import load_pretrained_model
from bunny.util.utils import disable_torch_init
from bunny.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from bunny.conversation import conv_templates, SeparatorStyle
from bunny.util.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria

# disable warnings
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
warnings.filterwarnings('ignore')

def main():
    # Configuration
    model_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'bunny-llama3-1b')
    model_base = "meta-llama/Llama-3.2-1B"
    model_name = "llama3_1b"
    model_type = "llama3_1b"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Loading Bunny Llama 3.2 1B model...")
    print(f"Device: {device}")

    # Load model
    disable_torch_init()

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
        model_name=model_name,
        model_type=model_type,
        device=device
    )

    print(f"Model loaded successfully!")
    print(f"Context length: {context_len}")

    # Set up conversation
    conv_mode = "llama"
    conv = conv_templates[conv_mode].copy()

    # Image path
    image_path = os.path.join(os.path.dirname(__file__), "a.png")
    prompt = "What do you see in this image?"

    # Check if image exists
    if os.path.exists(image_path):
        print(f"\nProcessing image: {image_path}")
        image = Image.open(image_path).convert('RGB')
        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

        # Prepare conversation
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + prompt)
        conv.append_message(conv.roles[1], None)
        raw_prompt = conv.get_prompt()

        # Tokenize
        input_ids = tokenizer_image_token(raw_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)

        # Generate
        print(f"Generating response...")
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.unsqueeze(0).to(dtype=torch.float16, device=device),
                do_sample=True,
                temperature=0.2,
                max_new_tokens=100,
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
        print("Testing text-only generation...\n")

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
                max_new_tokens=50,
                use_cache=True
            )

        outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Prompt: {test_prompt}")
        try:
            print(f"Response: {outputs}")
        except UnicodeEncodeError:
            print(f"Response: {outputs.encode('ascii', 'replace').decode('ascii')}")

    print("\n" + "="*70)
    print("NOTE: Output is gibberish because projector has random weights.")
    print("To get meaningful outputs, you need to train the projector.")
    print("See: TRAINING_GUIDE_LLAMA3_1B_SIGLIP.md")
    print("="*70)

if __name__ == "__main__":
    main()
