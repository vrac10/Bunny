"""
Convert LaTeX-OCR HuggingFace dataset to Bunny training format

This script:
1. Downloads the LaTeX-OCR dataset from HuggingFace
2. Converts it to Bunny's JSON format
3. Saves images to disk
4. Creates train/val JSON files
"""

import json
import os
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image

def convert_latex_ocr_to_bunny_format(output_dir="data/latex_ocr", num_samples=None):
    """
    Convert LaTeX-OCR dataset to Bunny format

    Args:
        output_dir: Where to save converted data
        num_samples: Limit number of samples (None = use all)
    """

    print("="*70)
    print("Converting LaTeX-OCR Dataset to Bunny Format")
    print("="*70)

    # Create output directories
    output_path = Path(output_dir)
    train_img_dir = output_path / "images" / "train"
    val_img_dir = output_path / "images" / "val"

    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[SETUP] Output directory: {output_path}")
    print(f"[SETUP] Training images: {train_img_dir}")
    print(f"[SETUP] Validation images: {val_img_dir}")

    # Load dataset from HuggingFace
    print("\n[DOWNLOAD] Loading dataset from HuggingFace...")
    print("This may take a few minutes on first run...")

    train_dataset = load_dataset("lukbl/LaTeX-OCR-dataset", split="train")
    val_dataset = load_dataset("lukbl/LaTeX-OCR-dataset", split="validation")

    print(f"[OK] Loaded {len(train_dataset)} training samples")
    print(f"[OK] Loaded {len(val_dataset)} validation samples")

    # Limit samples if specified
    if num_samples:
        train_dataset = train_dataset.select(range(min(num_samples, len(train_dataset))))
        val_dataset = val_dataset.select(range(min(num_samples // 10, len(val_dataset))))
        print(f"[INFO] Limited to {len(train_dataset)} train, {len(val_dataset)} val samples")

    def process_split(dataset, split_name, img_dir):
        """Process one split of the dataset"""

        print(f"\n[PROCESS] Converting {split_name} split...")

        bunny_data = []
        skipped_count = 0

        # Disable automatic image decoding to handle corrupted images ourselves
        dataset = dataset.with_format(None)

        for idx in tqdm(range(len(dataset)), desc=f"Processing {split_name}"):
            try:
                # Get raw sample without automatic decoding
                sample = dataset[idx]

                # Some dataset versions store image as raw bytes → always decode safely
                image = sample["image"]

                # Try opening the image explicitly to catch corrupted entries
                try:
                    if not isinstance(image, Image.Image):
                        # If huggingface returns bytes-like object
                        from io import BytesIO
                        image = Image.open(BytesIO(image)).convert("RGB")
                    else:
                        # Convert if needed
                        if image.mode != "RGB":
                            image = image.convert("RGB")
                except Exception as img_err:
                    print(f"\n[WARNING] Skipping corrupted image at index {idx}: {img_err}")
                    skipped_count += 1
                    continue

                latex_code = sample.get("text", "").strip()
                if not latex_code:
                    continue

                # Save image
                image_filename = f"latex_{idx:06d}.png"
                image_path = img_dir / image_filename
                image.save(image_path)

                # Create Bunny format entry
                bunny_entry = {
                    "id": f"latex_ocr_{split_name}_{idx}",
                    "image": f"images/{split_name}/{image_filename}",
                    "conversations": [
                        {
                            "from": "human",
                            "value": "<image>\nConvert this mathematical expression to LaTeX code."
                        },
                        {
                            "from": "gpt",
                            "value": latex_code
                        }
                    ]
                }

                bunny_data.append(bunny_entry)

            except Exception as e:
                print(f"\n[WARNING] Failed to process sample {idx}: {e}")
                skipped_count += 1
                continue

        if skipped_count > 0:
            print(f"\n[INFO] Skipped {skipped_count} corrupted/invalid samples in {split_name} split")

        return bunny_data


    # Process train split
    train_data = process_split(train_dataset, "train", train_img_dir)

    # Process validation split
    val_data = process_split(val_dataset, "val", val_img_dir)

    # Save JSON files
    train_json_path = output_path / "latex_ocr_train.json"
    val_json_path = output_path / "latex_ocr_val.json"

    print(f"\n[SAVE] Saving training JSON to {train_json_path}")
    with open(train_json_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)

    print(f"[SAVE] Saving validation JSON to {val_json_path}")
    with open(val_json_path, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)

    # Print statistics
    print("\n" + "="*70)
    print("CONVERSION COMPLETE!")
    print("="*70)
    print(f"\n[STATS]")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")
    print(f"  Total samples: {len(train_data) + len(val_data)}")
    print(f"  Image format: RGB PNG")
    print(f"\n[FILES]")
    print(f"  Train JSON: {train_json_path}")
    print(f"  Val JSON: {val_json_path}")
    print(f"  Train images: {train_img_dir}")
    print(f"  Val images: {val_img_dir}")

    # Show sample
    print(f"\n[SAMPLE] Example training entry:")
    print(json.dumps(train_data[0], indent=2))

    print("\n" + "="*70)
    print("READY FOR TRAINING!")
    print(f"Use: --data_path {train_json_path}")
    print(f"Use: --image_folder {output_path / 'images'}")
    print("="*70)

    return train_json_path, val_json_path, output_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Convert LaTeX-OCR dataset to Bunny format")
    parser.add_argument("--output_dir", type=str, default="data/latex_ocr",
                        help="Output directory for converted data")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of samples (for testing)")

    args = parser.parse_args()

    # Convert dataset
    convert_latex_ocr_to_bunny_format(
        output_dir=args.output_dir,
        num_samples=args.num_samples
    )


if __name__ == "__main__":
    main()
