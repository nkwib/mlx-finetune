#!/usr/bin/env python3
"""
Fine-Tuning with LoRA on MLX
=============================

This script fine-tunes a language model using LoRA adapters.
It uses MLX-LM's built-in training loop but explains what's happening.

Run: python scripts/03_finetune.py

For custom training loop (more educational), see: scripts/03b_finetune_custom.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_DIR / "configs" / "lora_config.yaml"
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "lora_adapters"


def explain_training():
    """Explain what happens during training."""
    print("="*60)
    print("WHAT HAPPENS DURING FINE-TUNING")
    print("="*60)
    print("""
1. MODEL LOADING
   - Load pretrained weights (frozen, won't change)
   - Inject LoRA layers into specified targets
   - Only LoRA parameters (A, B matrices) are trainable

2. DATA PROCESSING
   - Load JSONL conversations
   - Tokenize using model's tokenizer
   - Create batches with padding/truncation

3. FORWARD PASS (for each batch)
   - Input tokens → Embedding layer
   - Through transformer blocks (with LoRA additions)
   - Output → Vocabulary logits

4. LOSS COMPUTATION
   - Cross-entropy loss on NEXT TOKEN prediction
   - Only on assistant tokens (masked loss)
   - Loss = -log(probability of correct next token)

5. BACKWARD PASS
   - Compute gradients via backpropagation
   - Gradients only flow to LoRA parameters (others frozen)
   - This is why LoRA is memory efficient!

6. OPTIMIZER STEP
   - Update LoRA weights: θ = θ - lr * gradient
   - Using AdamW optimizer (momentum + weight decay)

7. REPEAT
   - Continue for specified iterations
   - Evaluate on validation set periodically
   - Save checkpoints
    """)


def check_prerequisites():
    """Verify data exists before training."""
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "valid.jsonl"

    if not train_path.exists() or not val_path.exists():
        print("ERROR: Training data not found!")
        print("Run this first: python scripts/02_prepare_data.py")
        sys.exit(1)

    # Count examples
    with open(train_path) as f:
        train_count = sum(1 for _ in f)
    with open(val_path) as f:
        val_count = sum(1 for _ in f)

    print(f"Found {train_count} training examples, {val_count} validation examples")
    return train_count, val_count


def run_training():
    """Run the fine-tuning using mlx_lm.lora."""
    print("\n" + "="*60)
    print("STARTING FINE-TUNING")
    print("="*60)

    # Model selection
    # Using a small, efficient model for learning
    # Qwen2.5-0.5B is great because:
    # - Small enough to train quickly on M1
    # - Still capable enough to see real improvements
    # - 4-bit quantized = even less memory

    model = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

    print(f"\nModel: {model}")
    print(f"Config: {CONFIG_PATH}")
    print(f"Data: {DATA_DIR}")
    print(f"Output: {OUTPUT_DIR}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build the training command
    # mlx_lm.lora is the built-in training script
    # Note: LoRA parameters are configured via YAML config file (not CLI args)
    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", model,
        "--train",
        "--data", str(DATA_DIR),
        "--adapter-path", str(OUTPUT_DIR),
        "--config", str(CONFIG_PATH),  # Uses lora_config.yaml for LoRA settings
    ]

    print(f"\nCommand:")
    print(" ".join(cmd))

    print("\n" + "-"*60)
    print("Training output:")
    print("-"*60 + "\n")

    # Run training
    try:
        subprocess.run(cmd, check=True)
        print("\n" + "="*60)
        print("TRAINING COMPLETE!")
        print("="*60)
        print(f"\nAdapter saved to: {OUTPUT_DIR}")
        print("\nNext step: python scripts/04_inference.py")

    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with error: {e}")
        print("\nTroubleshooting:")
        print("- Reduce batch-size to 1")
        print("- Reduce max-seq-length to 256")
        print("- Ensure you have enough memory (close other apps)")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print(f"Partial results may be in: {OUTPUT_DIR}")


def main():
    explain_training()

    print("\n" + "="*60)
    print("PRE-FLIGHT CHECKS")
    print("="*60)

    check_prerequisites()

    print("\n" + "-"*60)
    response = input("Ready to start training? [Y/n]: ").strip().lower()
    if response and response != 'y':
        print("Aborted.")
        return

    run_training()


if __name__ == "__main__":
    main()
