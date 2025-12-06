#!/usr/bin/env python3
"""
CONVERT REASONING TRACE DATA TO NEMO SFT FORMAT

This script converts your existing reasoning trace JSONL data to NeMo's
SFT format with proper input/output separation for answer-only training.

INPUT FORMAT (your current data):
{
  "system": "You are a helpful math tutor.",
  "user": "What is 6^6 + 6^6 + 6^6?",
  "thinking_trace": "All terms are 6^6...",
  "answer": "6^7",
  "category": "math"
}

OUTPUT FORMAT (NeMo SFT):
{
  "input": "System: ...\n\nUser: ...\n\nThinking: ...\n\nAnswer:",
  "output": "6^7"
}

USAGE:
    python convert_to_nemo_format.py \
        --input_file /path/to/all_unified.jsonl \
        --output_dir /path/to/nemo_data \
        --num_samples 1000 \
        --train_split 0.9

OUTPUT FILES:
    - train.jsonl: Training data
    - val.jsonl: Validation data
"""

import argparse
import json
import os
import random
from typing import Dict, List, Optional


def load_reasoning_traces(
    file_path: str,
    num_samples: Optional[int] = None,
    category_filter: Optional[str] = None,
    seed: int = 42
) -> List[Dict]:
    """Load reasoning trace data from JSONL file."""
    data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            raw = json.loads(line)
            
            # Skip filtered categories
            if category_filter and raw.get('category') == category_filter:
                continue
            
            # Parse conversation structure
            convo = json.loads(raw["conversation"])
            
            system_msgs = [t["content"] for t in convo if t["role"] == "system"]
            user_msgs = [t["content"] for t in convo if t["role"] == "user"]
            assistant = next(t for t in convo if t["role"] == "assistant")
            reasoning = next(
                (c["content"] for c in assistant["content"] if c.get("type") == "reasoning"),
                ""
            )
            answer = next(
                (c["content"] for c in assistant["content"] if c.get("type") == "answer"),
                ""
            )
            
            data.append({
                "system": "\n".join(system_msgs),
                "user": "\n".join(user_msgs),
                "thinking_trace": reasoning,
                "answer": answer,
                "category": raw.get("category", "unknown"),
            })
    
    # Sample if needed
    if num_samples and num_samples < len(data):
        random.seed(seed)
        data = random.sample(data, num_samples)
    
    return data


def convert_to_nemo_format(example: Dict, include_category_in_system: bool = False) -> Dict:
    """
    Convert a single example to NeMo SFT format.
    
    The 'input' field contains everything we DON'T want to train on:
    - System prompt
    - User question
    - Thinking/reasoning trace
    - Answer marker
    
    The 'output' field contains ONLY what we train on:
    - The actual answer
    
    With model.answer_only_loss=True, NeMo computes loss only on 'output'.
    """
    system = example['system'].strip()
    user = example['user'].strip()
    thinking = example['thinking_trace'].strip()
    answer = example['answer'].strip()
    
    # Build input (everything before the answer)
    # Using a clear format that works well with Mamba2
    input_parts = []
    
    if system:
        input_parts.append(f"System: {system}")
    
    input_parts.append(f"User: {user}")
    
    if thinking:
        input_parts.append(f"Thinking: {thinking}")
    
    input_parts.append("Answer:")
    
    input_text = "\n\n".join(input_parts)
    
    return {
        "input": input_text,
        "output": answer
    }


def convert_to_nemo_format_chatml(example: Dict) -> Dict:
    """
    Alternative format using ChatML-style tags (similar to your original format).
    
    This preserves your original <|im_start|>/<|im_end|> structure.
    """
    system = example['system'].strip()
    user = example['user'].strip()
    thinking = example['thinking_trace'].strip()
    answer = example['answer'].strip()
    
    # Build input with ChatML tags
    input_text = f"""<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>reasoning
{thinking}<|im_end|>
<|im_start|>assistant
"""
    
    # Output is just the answer with end token
    output_text = f"{answer}<|im_end|>"
    
    return {
        "input": input_text,
        "output": output_text
    }


def write_jsonl(data: List[Dict], output_path: str):
    """Write data to JSONL file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"  Written {len(data)} examples to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert reasoning trace data to NeMo SFT format"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to input JSONL file (all_unified.jsonl)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save converted files"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to use (default: all)"
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.9,
        help="Fraction for training (default: 0.9)"
    )
    parser.add_argument(
        "--category_filter",
        type=str,
        default=None,
        help="Category to exclude (optional)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["simple", "chatml"],
        default="simple",
        help="Output format: 'simple' or 'chatml' (default: simple)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print(f"\nLoading data from {args.input_file}...")
    raw_data = load_reasoning_traces(
        args.input_file,
        num_samples=args.num_samples,
        category_filter=args.category_filter,
        seed=args.seed
    )
    print(f"  Loaded {len(raw_data)} examples")
    
    # Convert to NeMo format
    print(f"\nConverting to NeMo format ({args.format})...")
    convert_fn = convert_to_nemo_format if args.format == "simple" else convert_to_nemo_format_chatml
    converted_data = [convert_fn(ex) for ex in raw_data]
    
    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(converted_data)
    
    split_idx = int(len(converted_data) * args.train_split)
    train_data = converted_data[:split_idx]
    val_data = converted_data[split_idx:]
    
    print(f"\nSplit: {len(train_data)} train, {len(val_data)} validation")
    
    # Write output files
    print("\nWriting output files...")
    write_jsonl(train_data, os.path.join(args.output_dir, "train.jsonl"))
    write_jsonl(val_data, os.path.join(args.output_dir, "val.jsonl"))
    
    # Print sample
    print("\n" + "="*60)
    print("SAMPLE CONVERTED EXAMPLE:")
    print("="*60)
    sample = converted_data[0]
    print(f"\nINPUT (not trained on):\n{sample['input'][:500]}...")
    print(f"\nOUTPUT (trained on):\n{sample['output'][:200]}")
    
    # Print statistics
    print("\n" + "="*60)
    print("STATISTICS:")
    print("="*60)
    
    input_lens = [len(ex['input']) for ex in converted_data]
    output_lens = [len(ex['output']) for ex in converted_data]
    
    print(f"Input length:  min={min(input_lens)}, max={max(input_lens)}, avg={sum(input_lens)/len(input_lens):.0f} chars")
    print(f"Output length: min={min(output_lens)}, max={max(output_lens)}, avg={sum(output_lens)/len(output_lens):.0f} chars")
    
    print("\n✅ Data conversion complete!")
    print(f"   Train file: {os.path.join(args.output_dir, 'train.jsonl')}")
    print(f"   Val file:   {os.path.join(args.output_dir, 'val.jsonl')}")


if __name__ == "__main__":
    main()
