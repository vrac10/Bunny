"""
Script to update config.json to use SigLIP vision encoder instead of CLIP.

Usage:
    python update_config_to_siglip.py
"""

import json
import os
import sys

def update_config_to_siglip(config_path="Bunny/configs/bunny-llama3-1b/config.json"):
    """Update config to use SigLIP"""

    print("=" * 70)
    print("Updating Config to Use SigLIP Vision Encoder")
    print("=" * 70)

    if not os.path.exists(config_path):
        print(f"\n[ERROR] Config file not found: {config_path}")
        return False

    # Backup original config
    backup_path = config_path + ".backup"
    print(f"\n[BACKUP] Creating backup: {backup_path}")

    with open(config_path, 'r') as f:
        config = json.load(f)

    with open(backup_path, 'w') as f:
        json.dump(config, f, indent=2)

    # Show current config
    print(f"\n[CURRENT] Vision Configuration:")
    print(f"  Vision Tower: {config.get('mm_vision_tower', 'N/A')}")
    print(f"  Vision Hidden Size: {config.get('mm_hidden_size', 'N/A')}")
    print(f"  Projector Type: {config.get('mm_projector_type', 'N/A')}")

    # Update to SigLIP
    print(f"\n[UPDATE] Changing to SigLIP...")

    # SigLIP SO-400M (recommended)
    config['mm_vision_tower'] = 'google/siglip-so400m-patch14-384'
    config['mm_hidden_size'] = 1152  # SigLIP-SO-400M output dim
    config['vision_hidden_size'] = 1152

    # Save updated config
    print(f"\n[SAVE] Writing updated config...")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    # Show new config
    print(f"\n[NEW] Vision Configuration:")
    print(f"  Vision Tower: {config['mm_vision_tower']}")
    print(f"  Vision Hidden Size: {config['mm_hidden_size']}")
    print(f"  Projector Type: {config['mm_projector_type']}")

    print("\n" + "=" * 70)
    print("[SUCCESS] Config updated to use SigLIP!")
    print("=" * 70)

    print("\n[IMPORTANT] You need to:")
    print("  1. Delete or regenerate mm_projector.bin (architecture changed!)")
    print("  2. Run: python create_dummy_projector.py")
    print("  3. Or train a new projector with SigLIP")

    # Ask to regenerate projector
    print("\n[PROMPT] Regenerate dummy projector now? (y/n): ", end="")
    response = input().lower()

    if response == 'y':
        print("\n[REGEN] Regenerating projector...")
        # Remove old projector
        projector_path = os.path.join(os.path.dirname(config_path), "mm_projector.bin")
        if os.path.exists(projector_path):
            os.remove(projector_path)
            print(f"[DELETE] Removed old projector: {projector_path}")

        # Call create_dummy_projector
        import subprocess
        result = subprocess.run([sys.executable, "create_dummy_projector.py"],
                              capture_output=False)
        if result.returncode == 0:
            print("\n[SUCCESS] New projector created!")
        else:
            print("\n[ERROR] Failed to create projector. Run manually:")
            print("  python create_dummy_projector.py")

    return True


def main():
    print("\n[INFO] This script updates your config to use SigLIP instead of CLIP")
    print("[INFO] A backup will be created automatically\n")

    config_path = "Bunny/configs/bunny-llama3-1b/config.json"

    # Allow custom path
    if len(sys.argv) > 1:
        config_path = sys.argv[1]

    success = update_config_to_siglip(config_path)

    if not success:
        print("\n[FAILED] Could not update config")
        sys.exit(1)

    print("\n[DONE] Config update complete!")
    print("\n[NEXT] To use SigLIP:")
    print("  1. Train projector: bash script/train/pretrain_llama3_1b_siglip.sh")
    print("  2. Or test with dummy: python script/llama3_1b_inference.py")


if __name__ == "__main__":
    main()
