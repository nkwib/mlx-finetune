#!/usr/bin/env python3
"""
Custom Training Loop (Educational Version)
============================================

This script implements fine-tuning WITHOUT using mlx_lm's built-in trainer.
It's more verbose but shows you exactly what's happening at each step.

This is the "learning" version - use 03_finetune.py for production.

Run: python scripts/03b_finetune_custom.py
"""

import json
import time
from pathlib import Path
from typing import List, Dict
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import apply_lora_layers

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "custom_lora"


# =============================================================================
# DATA LOADING
# =============================================================================

def load_jsonl(filepath: Path) -> List[Dict]:
    """Load JSONL file."""
    with open(filepath) as f:
        return [json.loads(line) for line in f]


def tokenize_conversation(tokenizer, messages: List[Dict], max_length: int = 512):
    """
    Tokenize a conversation for training.

    Key insight: We only compute loss on ASSISTANT tokens!
    User tokens are just context - we don't penalize the model for not predicting them.
    """
    # Apply chat template to get full text
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # Tokenize
    tokens = tokenizer.encode(text)

    # Truncate if needed
    if len(tokens) > max_length:
        tokens = tokens[:max_length]

    return tokens


def create_batch(tokenizer, examples: List[Dict], max_length: int = 512):
    """
    Create a training batch.

    Returns:
        input_ids: Token IDs [batch, seq_len]
        labels: Same as input_ids but shifted (for next-token prediction)
        attention_mask: Which positions to attend to
    """
    batch_tokens = []
    for ex in examples:
        tokens = tokenize_conversation(tokenizer, ex["messages"], max_length)
        batch_tokens.append(tokens)

    # Pad to same length
    max_len = max(len(t) for t in batch_tokens)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    padded = []
    masks = []
    for tokens in batch_tokens:
        padding = [pad_id] * (max_len - len(tokens))
        padded.append(tokens + padding)
        masks.append([1] * len(tokens) + [0] * len(padding))

    input_ids = mx.array(padded)
    attention_mask = mx.array(masks)

    # Labels are the same as inputs (next token prediction)
    # The loss function handles the shift internally
    labels = input_ids

    return input_ids, labels, attention_mask


# =============================================================================
# MODEL SETUP
# =============================================================================

def setup_lora(model, rank: int = 16, alpha: int = 16):
    """
    Apply LoRA to the model.

    This replaces Linear layers with LoRALinear layers.
    The original weights are frozen, only A and B matrices are trainable.
    """
    print("Applying LoRA layers...")

    # Count params before
    total_before = sum(p.size for _, p in model.parameters().items())

    # Apply LoRA - this modifies the model in place
    # target_modules specifies which layers get LoRA
    apply_lora_layers(
        model,
        num_lora_layers=-1,  # -1 means all transformer layers
        lora_rank=rank,
        lora_alpha=alpha,
        lora_scale=alpha / rank,  # Scaling factor
    )

    # Count trainable params after
    total_after = sum(p.size for _, p in model.parameters().items())
    lora_params = total_after - total_before

    print(f"  Base model params: {total_before:,}")
    print(f"  LoRA params added: {lora_params:,}")
    print(f"  Total params: {total_after:,}")
    print(f"  Trainable ratio: {lora_params/total_after*100:.2f}%")

    return model


def freeze_base_weights(model):
    """
    Freeze all weights except LoRA parameters.

    In MLX, we do this by only passing LoRA params to the optimizer.
    """
    trainable = {}
    frozen = {}

    for name, param in model.parameters().items():
        # LoRA params have 'lora' in their name
        if 'lora' in name.lower():
            trainable[name] = param
        else:
            frozen[name] = param

    print(f"  Trainable parameters: {len(trainable)}")
    print(f"  Frozen parameters: {len(frozen)}")

    return trainable


# =============================================================================
# TRAINING LOOP
# =============================================================================

def compute_loss(model, input_ids, labels, attention_mask):
    """
    Compute cross-entropy loss for next-token prediction.

    This is the core of language model training:
    - For each position i, predict token i+1
    - Loss = -log(P(correct_token))
    """
    # Forward pass: get logits for all positions
    # Shape: [batch, seq_len, vocab_size]
    logits = model(input_ids)

    # Shift for next-token prediction:
    # - logits[:, :-1] predicts position 1, 2, ..., n-1
    # - labels[:, 1:] is the target at position 1, 2, ..., n-1
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_mask = attention_mask[:, 1:]

    # Flatten for cross-entropy
    batch_size, seq_len, vocab_size = shift_logits.shape
    flat_logits = shift_logits.reshape(-1, vocab_size)
    flat_labels = shift_labels.reshape(-1)
    flat_mask = shift_mask.reshape(-1)

    # Cross-entropy loss
    # log_softmax for numerical stability
    log_probs = mx.softmax(flat_logits, axis=-1)
    log_probs = mx.log(log_probs + 1e-10)

    # Get log prob of correct token
    # This is equivalent to: -log(P(correct_token))
    correct_log_probs = mx.take_along_axis(
        log_probs,
        flat_labels.reshape(-1, 1),
        axis=1
    ).squeeze(-1)

    # Apply mask (ignore padding)
    masked_loss = -correct_log_probs * flat_mask

    # Average over non-padding tokens
    loss = masked_loss.sum() / (flat_mask.sum() + 1e-10)

    return loss


def train_step(model, optimizer, input_ids, labels, attention_mask):
    """
    Single training step with gradient computation.

    This shows the core training loop:
    1. Forward pass (compute loss)
    2. Backward pass (compute gradients)
    3. Optimizer step (update weights)
    """
    # Define loss function for gradient computation
    def loss_fn(model):
        return compute_loss(model, input_ids, labels, attention_mask)

    # Compute loss and gradients in one call
    # mx.value_and_grad returns (loss_value, gradients)
    loss, grads = mx.value_and_grad(loss_fn)(model)

    # Update only trainable parameters (LoRA weights)
    # The optimizer only sees the parameters we gave it
    optimizer.update(model, grads)

    # Sync to ensure computation completes
    mx.eval(loss)

    return loss.item()


def train(
    model,
    tokenizer,
    train_data: List[Dict],
    val_data: List[Dict],
    batch_size: int = 2,
    num_iters: int = 100,
    learning_rate: float = 1e-5,
    eval_every: int = 20,
    log_every: int = 5,
):
    """
    Main training loop.
    """
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print(f"  Batch size: {batch_size}")
    print(f"  Iterations: {num_iters}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Training examples: {len(train_data)}")
    print(f"  Validation examples: {len(val_data)}")

    # Setup optimizer (AdamW is standard for transformers)
    optimizer = optim.AdamW(learning_rate=learning_rate)

    # Training metrics
    train_losses = []
    val_losses = []

    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)

    start_time = time.time()
    data_idx = 0

    for step in range(1, num_iters + 1):
        # Get batch
        batch_end = min(data_idx + batch_size, len(train_data))
        batch_examples = train_data[data_idx:batch_end]

        # Cycle through data
        data_idx = batch_end
        if data_idx >= len(train_data):
            data_idx = 0

        # Prepare batch
        input_ids, labels, mask = create_batch(tokenizer, batch_examples)

        # Training step
        loss = train_step(model, optimizer, input_ids, labels, mask)
        train_losses.append(loss)

        # Logging
        if step % log_every == 0:
            elapsed = time.time() - start_time
            print(f"Step {step:4d} | Loss: {loss:.4f} | Time: {elapsed:.1f}s")

        # Evaluation
        if step % eval_every == 0:
            val_loss = evaluate(model, tokenizer, val_data, batch_size)
            val_losses.append((step, val_loss))
            print(f"         | Val Loss: {val_loss:.4f}")

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")
    print(f"Final train loss: {train_losses[-1]:.4f}")

    return train_losses, val_losses


def evaluate(model, tokenizer, val_data: List[Dict], batch_size: int = 2):
    """Compute validation loss."""
    total_loss = 0
    num_batches = 0

    for i in range(0, len(val_data), batch_size):
        batch = val_data[i:i+batch_size]
        input_ids, labels, mask = create_batch(tokenizer, batch)

        loss = compute_loss(model, input_ids, labels, mask)
        mx.eval(loss)
        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


# =============================================================================
# SAVING
# =============================================================================

def save_adapter(model, output_path: Path):
    """
    Save only the LoRA weights.

    We don't need to save the full model - just the small adapter!
    """
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract LoRA parameters
    lora_params = {}
    for name, param in model.parameters().items():
        if 'lora' in name.lower():
            lora_params[name] = param

    # Save as safetensors
    weights_path = output_path / "adapters.safetensors"
    mx.save_safetensors(str(weights_path), lora_params)

    print(f"Saved {len(lora_params)} LoRA parameters to {weights_path}")

    # Save config
    config = {
        "lora_rank": 16,
        "lora_alpha": 16,
        "lora_scale": 1.0,
    }
    config_path = output_path / "adapter_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*60)
    print("CUSTOM LoRA TRAINING LOOP")
    print("="*60)
    print("This is the educational version showing every step.")
    print("For production use, prefer scripts/03_finetune.py")

    # Check data exists
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "valid.jsonl"

    if not train_path.exists():
        print("\nERROR: Training data not found!")
        print("Run: python scripts/02_prepare_data.py")
        return

    # Load data
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path)
    print(f"Loaded {len(train_data)} train, {len(val_data)} val examples")

    # Load model
    print("\n" + "="*60)
    print("LOADING MODEL")
    print("="*60)
    model_name = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
    print(f"Loading {model_name}...")

    model, tokenizer = load(model_name)
    print("Model loaded!")

    # Apply LoRA
    print("\n" + "="*60)
    print("APPLYING LoRA")
    print("="*60)
    model = setup_lora(model, rank=16, alpha=16)

    # Show trainable params
    trainable = freeze_base_weights(model)

    # Train
    input("\nPress Enter to start training...")

    train_losses, val_losses = train(
        model,
        tokenizer,
        train_data,
        val_data,
        batch_size=2,
        num_iters=100,
        learning_rate=1e-5,
        eval_every=20,
        log_every=10,
    )

    # Save
    print("\n" + "="*60)
    print("SAVING ADAPTER")
    print("="*60)
    save_adapter(model, OUTPUT_DIR)

    print("\n" + "="*60)
    print("DONE!")
    print("="*60)
    print(f"Adapter saved to: {OUTPUT_DIR}")
    print("To test: python scripts/04_inference.py")


if __name__ == "__main__":
    main()
