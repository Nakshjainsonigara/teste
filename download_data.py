"""
DOWNLOAD DATA FROM HUGGINGFACE

This script downloads the ReasonBridge-URT dataset from HuggingFace,
converts it to JSONL format, filters out code category, and saves locally.

INPUT:
  - HuggingFace dataset: Mercity/ReasonBridge-URT

OUTPUT:
  - ../all_unified.jsonl (filtered, ready for training)

USAGE:
  python download_data.py
  python download_data.py --output /custom/path/data.jsonl
  python download_data.py --no-filter-code  # Keep code examples
"""

import json
import argparse
from tqdm import tqdm


def download_and_convert(dataset_name: str, output_file: str, filter_code: bool = True, num_samples: int = 5000):
    """
    Download dataset from HuggingFace and convert to JSONL.

    Returns number of examples saved
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("✗ datasets library not installed")
        print("  Install with: pip install datasets")
        return 0

    print(f"\nDownloading dataset: {dataset_name}")
    print("This may take a few minutes...\n")

    try:
        streaming_mode = num_samples is not None

        if streaming_mode:
            dataset = load_dataset(
                dataset_name,
                data_files="data/train/data.jsonl",
                split="train",
                streaming=True,
            )
            print("✓ Streaming dataset (will stop after requested samples)\n")
        else:
            dataset = load_dataset(
                dataset_name,
                data_files="data/train/data.jsonl",
                split="train",
            )
            print(f"✓ Downloaded {len(dataset)} examples\n")

        print("Converting to JSONL format...")

        saved_count = 0
        filtered_count = 0

        with open(output_file, 'w', encoding='utf-8') as f:
            for i, example in enumerate(tqdm(dataset)):
                if num_samples and i >= num_samples:
                    break

                if filter_code and example.get('category') == 'code':
                    filtered_count += 1
                    continue

                record = {
                    "conversation": example["conversation"],
                    "source": example.get("source"),
                    "category": example.get("category"),
                    "think_len": example.get("think_len"),
                    "response_len": example.get("response_len"),
                    "user_msg_len": example.get("user_msg_len"),
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                saved_count += 1

        print(f"\n✓ Saved {saved_count} examples to {output_file}")
        if filter_code:
            print(f"  Filtered out {filtered_count} code examples")

        return saved_count

    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        return 0


def main():
    """
    Main download routine.

    Downloads and converts HuggingFace dataset to local JSONL
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Mercity/ReasonBridge-URT")
    parser.add_argument("--output", type=str, default="../all_unified.jsonl")
    parser.add_argument("--num-samples", type=int, default=0, help="Number of examples to save (set to 0 for all)")
    parser.add_argument("--no-filter-code", action="store_true", help="Keep code examples")
    args = parser.parse_args()

    filter_code = not args.no_filter_code
    num_samples = args.num_samples if args.num_samples and args.num_samples > 0 else None

    print("="*60)
    print("DOWNLOADING REASONBRIDGE-URT DATASET")
    print("="*60)

    count = download_and_convert(args.dataset, args.output, filter_code, num_samples)

    if count > 0:
        print("\n" + "="*60)
        print("✅ DOWNLOAD COMPLETE")
        print("="*60)
        print(f"\nData saved to: {args.output}")
        print(f"Total examples: {count}")

        print("\nNext steps:")
        print("  1. Verify data: python verify_data.py --source local")
        print("  2. Setup check: python verify_setup.py")
        print("  3. Start training: python train.py --config config_rtx4090.yaml")
    else:
        print("\n❌ Download failed")


if __name__ == "__main__":
    main()
