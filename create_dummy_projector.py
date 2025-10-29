"""
Create a dummy (randomly initialized) projector for testing the llama3_1b implementation.

This script creates a mm_projector.bin file with random weights that allows you to:
1. Test the full multimodal pipeline end-to-end
2. Verify image processing works
3. Ensure the model can generate output (even if it's gibberish)

Usage:
    python create_dummy_projector.py
"""

import torch
import json
import os
import sys
from pathlib import Path

# Add bunny to path
sys.path.insert(0, os.path.dirname(__file__))

from bunny.model.multimodal_projector.builder import build_vision_projector


class ProjectorConfig:
    """Simple config class to hold projector parameters"""
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)


def create_dummy_projector(config_path="configs/bunny-llama3-1b"):
    """
    Create a randomly initialized projector and save it to mm_projector.bin

    Args:
        config_path: Path to the model config directory
    """

    print("=" * 70)
    print("Creating Dummy Projector for Testing")
    print("=" * 70)

    # Load config
    config_file = os.path.join(config_path, "config.json")

    if not os.path.exists(config_file):
        print(f"[ERROR] Config file not found: {config_file}")
        print(f"Please make sure the path is correct.")
        return False

    print(f"\n[OK] Loading config from: {config_file}")

    with open(config_file, 'r') as f:
        config_dict = json.load(f)

    # Print config details
    print(f"\n[CONFIG] Configuration:")
    print(f"   - Vision Tower: {config_dict.get('mm_vision_tower', 'N/A')}")
    print(f"   - Projector Type: {config_dict.get('mm_projector_type', 'N/A')}")
    print(f"   - Vision Hidden Size: {config_dict.get('mm_hidden_size', 'N/A')} (CLIP output)")
    print(f"   - LLM Hidden Size: {config_dict.get('hidden_size', 'N/A')} (Llama input)")
    print(f"   - Model Type: {config_dict.get('model_type', 'N/A')}")

    # Create config object
    config = ProjectorConfig(config_dict)

    # Build projector with random weights
    print(f"\n[BUILD] Building projector: {config.mm_projector_type}")

    try:
        projector = build_vision_projector(config)
        print(f"[OK] Projector created successfully!")
        print(f"\n[ARCH] Projector Architecture:")
        print(projector)

        # Count parameters
        total_params = sum(p.numel() for p in projector.parameters())
        print(f"\n[STATS] Total Parameters: {total_params:,}")
        print(f"   Approximate Size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")

    except Exception as e:
        print(f"[ERROR] Error creating projector: {e}")
        return False

    # Save projector state dict
    output_file = os.path.join(config_path, "mm_projector.bin")

    print(f"\n[SAVE] Saving projector to: {output_file}")

    try:
        # Get state dict with proper naming (add 'model.mm_projector.' prefix)
        # Convert to float16 to match the model's dtype
        state_dict = {}
        for name, param in projector.named_parameters():
            # Add the prefix that the model expects
            key = f"model.mm_projector.{name}"
            state_dict[key] = param.data.to(torch.float16)

        # Save to file
        torch.save(state_dict, output_file)

        print(f"[OK] Projector saved successfully!")

        # Verify the file
        file_size = os.path.getsize(output_file)
        print(f"   File Size: {file_size / 1024 / 1024:.2f} MB")

    except Exception as e:
        print(f"[ERROR] Error saving projector: {e}")
        return False

    # Success message
    print("\n" + "=" * 70)
    print("[SUCCESS] Dummy projector created!")
    print("=" * 70)
    print("\n[NEXT STEPS]:")
    print("   1. Run the inference script: python script/llama3_1b_inference.py")
    print("   2. The model will now load successfully")
    print("   3. Expect gibberish output (projector has random weights)")
    print("   4. This confirms your implementation is working!")
    print("\n[NOTE] To get meaningful outputs, you'll need to either:")
    print("   - Train the projector on image-text pairs")
    print("   - Download pre-trained projector weights")
    print("=" * 70)

    return True


def main():
    """Main function"""

    # Default config path
    config_path = "configs/bunny-llama3-1b"

    # Check if custom path provided
    if len(sys.argv) > 1:
        config_path = sys.argv[1]

    print(f"\n[TARGET] Config Path: {config_path}")

    # Create the dummy projector
    success = create_dummy_projector(config_path)

    if not success:
        print("\n[ERROR] Failed to create dummy projector")
        sys.exit(1)

    print("\n[DONE] Script completed successfully!")


if __name__ == "__main__":
    main()
