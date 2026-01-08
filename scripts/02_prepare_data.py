#!/usr/bin/env python3
"""
Data Preparation for Fine-Tuning
=================================

This script prepares training data in the format MLX expects.

MLX-LM expects JSONL files with conversations in this format:
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Run: python scripts/02_prepare_data.py
"""

import json
from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).parent.parent / "data"


def create_sample_dataset():
    """
    Create a sample dataset for testing.
    This uses a small subset of a public dataset.
    """
    print("="*60)
    print("PREPARING TRAINING DATA")
    print("="*60)

    # We'll use a small coding instruction dataset
    # This is great for learning because:
    # 1. Clear input/output pairs
    # 2. Easy to evaluate (does the code work?)
    # 3. Small enough for quick experiments

    print("\nLoading dataset from HuggingFace...")
    print("Using: iamtarun/python_code_instructions_18k_alpaca")

    try:
        # Load a coding dataset - great for fine-tuning experiments
        dataset = load_dataset(
            "iamtarun/python_code_instructions_18k_alpaca",
            split="train"
        )
        print(f"Loaded {len(dataset)} examples")

        # Take a small subset for quick experimentation
        # You can increase this once you verify things work
        train_size = 500
        val_size = 50

        # Shuffle and split
        dataset = dataset.shuffle(seed=42)
        train_data = dataset.select(range(train_size))
        val_data = dataset.select(range(train_size, train_size + val_size))

        print(f"Using {train_size} training examples, {val_size} validation examples")

    except Exception as e:
        print(f"Could not load dataset: {e}")
        print("Creating synthetic examples instead...")
        train_data, val_data = create_synthetic_data()
        return

    # Convert to MLX format
    def convert_to_messages(example):
        """Convert dataset format to chat messages format."""
        # Combine instruction and input if both exist
        user_content = example["instruction"]
        if example.get("input") and example["input"].strip():
            user_content += f"\n\nInput: {example['input']}"

        return {
            "messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": example["output"]}
            ]
        }

    # Save training data
    train_path = DATA_DIR / "train.jsonl"
    print(f"\nWriting training data to {train_path}")
    with open(train_path, "w") as f:
        for example in train_data:
            converted = convert_to_messages(example)
            f.write(json.dumps(converted) + "\n")

    # Save validation data
    val_path = DATA_DIR / "valid.jsonl"
    print(f"Writing validation data to {val_path}")
    with open(val_path, "w") as f:
        for example in val_data:
            converted = convert_to_messages(example)
            f.write(json.dumps(converted) + "\n")

    # Show some examples
    print("\n" + "="*60)
    print("SAMPLE TRAINING EXAMPLES")
    print("="*60)

    for i, example in enumerate(train_data.select(range(3))):
        print(f"\n--- Example {i+1} ---")
        print(f"Instruction: {example['instruction'][:100]}...")
        print(f"Output: {example['output'][:100]}...")

    print("\n" + "="*60)
    print("DATA FORMAT EXPLANATION")
    print("="*60)
    print("""
MLX-LM expects JSONL (JSON Lines) format:
- One JSON object per line
- Each object has a "messages" key
- Messages is a list of {"role": ..., "content": ...}

Example line:
{"messages": [
    {"role": "user", "content": "Write a function to add two numbers"},
    {"role": "assistant", "content": "def add(a, b):\\n    return a + b"}
]}

Why this format?
1. Chat format matches how models are trained (instruction-following)
2. Easy to extend to multi-turn conversations
3. Standard across HuggingFace/OpenAI/etc.

The training process:
1. Tokenize the entire conversation
2. Only compute loss on ASSISTANT tokens (not user tokens)
3. This teaches the model to generate good responses, not to parrot inputs
    """)


def create_synthetic_data():
    """Fallback: create synthetic examples if dataset download fails."""
    examples = [
        {
            "instruction": "Write a Python function to calculate factorial",
            "input": "",
            "output": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)"
        },
        {
            "instruction": "Write a function to check if a string is palindrome",
            "input": "",
            "output": "def is_palindrome(s):\n    s = s.lower().replace(' ', '')\n    return s == s[::-1]"
        },
        {
            "instruction": "Write a function to find the maximum element in a list",
            "input": "",
            "output": "def find_max(lst):\n    if not lst:\n        return None\n    return max(lst)"
        },
    ]

    # Repeat to create more examples
    train_data = examples * 20  # 60 examples
    val_data = examples * 2     # 6 examples

    # Save
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "valid.jsonl"

    def convert(ex):
        return {
            "messages": [
                {"role": "user", "content": ex["instruction"]},
                {"role": "assistant", "content": ex["output"]}
            ]
        }

    with open(train_path, "w") as f:
        for ex in train_data:
            f.write(json.dumps(convert(ex)) + "\n")

    with open(val_path, "w") as f:
        for ex in val_data:
            f.write(json.dumps(convert(ex)) + "\n")

    return train_data, val_data


def inspect_data():
    """Utility to inspect existing data files."""
    print("\n" + "="*60)
    print("INSPECTING DATA FILES")
    print("="*60)

    for filename in ["train.jsonl", "valid.jsonl"]:
        filepath = DATA_DIR / filename
        if filepath.exists():
            with open(filepath) as f:
                lines = f.readlines()
            print(f"\n{filename}: {len(lines)} examples")

            # Show first example
            if lines:
                example = json.loads(lines[0])
                print(f"  First example preview:")
                print(f"    User: {example['messages'][0]['content'][:50]}...")
                print(f"    Assistant: {example['messages'][1]['content'][:50]}...")
        else:
            print(f"\n{filename}: NOT FOUND")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    create_sample_dataset()
    inspect_data()

    print("\n" + "="*60)
    print("NEXT STEP")
    print("="*60)
    print("Data prepared! Now run: python scripts/03_finetune.py")
