#!/usr/bin/env python3
"""
Explore LoRA: Understanding What's Happening Under the Hood
============================================================

This script helps you understand how LoRA works by:
1. Loading a model and inspecting its structure
2. Showing which layers get LoRA adapters
3. Demonstrating the math behind LoRA

Run: python scripts/01_explore_lora.py
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear
import numpy as np

def count_parameters(params, prefix=""):
    """Count total parameters recursively (MLX uses nested dicts)."""
    total = 0
    if isinstance(params, dict):
        for k, v in params.items():
            total += count_parameters(v, f"{prefix}.{k}")
    elif isinstance(params, mx.array):
        total = params.size
    return total

def explore_model_structure(model, prefix=""):
    """Recursively explore model structure."""
    layers_info = []

    for name, child in model.children().items():
        full_name = f"{prefix}.{name}" if prefix else name

        if isinstance(child, nn.Linear):
            weight_shape = child.weight.shape
            layers_info.append({
                "name": full_name,
                "type": "Linear",
                "shape": weight_shape,
                "params": weight_shape[0] * weight_shape[1]
            })
        elif isinstance(child, LoRALinear):
            layers_info.append({
                "name": full_name,
                "type": "LoRALinear",
                "shape": child.weight.shape,
                "lora_rank": child.lora_a.shape[0],
                "params": child.weight.shape[0] * child.weight.shape[1],
                "lora_params": (child.lora_a.size + child.lora_b.size)
            })
        elif hasattr(child, 'children'):
            layers_info.extend(explore_model_structure(child, full_name))

    return layers_info


def explain_lora_math():
    """Visual explanation of LoRA mathematics."""
    print("\n" + "="*60)
    print("LoRA MATHEMATICS EXPLAINED")
    print("="*60)

    print("""
    ORIGINAL LINEAR LAYER:
    ----------------------
    y = W @ x + b

    Where W is a (d_out × d_in) matrix
    For a typical attention layer: W might be (4096 × 4096) = 16M params!


    LoRA MODIFICATION:
    ------------------
    Instead of updating W directly, we add a low-rank decomposition:

    y = W @ x + (ΔW) @ x
    y = W @ x + (B @ A) @ x

    Where:
    - A is (r × d_in)   <- "down projection" to rank r
    - B is (d_out × r)  <- "up projection" back to output dim
    - r << d_in, d_out  <- typically 8, 16, 32, 64


    PARAMETER SAVINGS:
    ------------------
    Original W:     d_out × d_in = 4096 × 4096 = 16,777,216 params
    LoRA (r=16):    (r × d_in) + (d_out × r) = 16×4096 + 4096×16 = 131,072 params

    Reduction: 99.2% fewer trainable parameters!


    INITIALIZATION:
    ---------------
    - A is initialized with small random values (Kaiming/He init)
    - B is initialized to ZEROS

    This means: at initialization, ΔW = B @ A = 0
    So the model starts exactly where the pretrained model was!


    SCALING (alpha):
    ----------------
    The actual formula includes a scaling factor:

    y = W @ x + (alpha / r) * B @ A @ x

    - alpha controls the "strength" of the adaptation
    - Common choice: alpha = r (so scaling = 1)
    - Higher alpha = adapter has more influence
    """)


def demonstrate_lora_forward():
    """Show actual computation with numbers."""
    print("\n" + "="*60)
    print("LoRA FORWARD PASS DEMONSTRATION")
    print("="*60)

    # Simulate a small example
    d_in, d_out = 8, 8  # Small dims for visualization
    r = 2  # Rank 2
    alpha = 2

    # Create "pretrained" weights (frozen)
    np.random.seed(42)
    W = mx.array(np.random.randn(d_out, d_in).astype(np.float32) * 0.1)

    # LoRA matrices
    A = mx.array(np.random.randn(r, d_in).astype(np.float32) * 0.01)  # Small init
    B = mx.zeros((d_out, r))  # Zero init!

    # Input
    x = mx.array(np.random.randn(1, d_in).astype(np.float32))

    print(f"\nDimensions:")
    print(f"  Input x:     {x.shape}")
    print(f"  Weight W:    {W.shape} (frozen, {W.size} params)")
    print(f"  LoRA A:      {A.shape} (trainable, {A.size} params)")
    print(f"  LoRA B:      {B.shape} (trainable, {B.size} params)")
    print(f"  Rank r:      {r}")
    print(f"  Alpha:       {alpha}")

    # Forward pass
    base_output = x @ W.T  # (1, d_out)
    lora_output = (alpha / r) * (x @ A.T @ B.T)  # (1, d_out)
    total_output = base_output + lora_output

    print(f"\nForward pass:")
    print(f"  Base output (W @ x):           {base_output[0, :4].tolist()[:4]}...")
    print(f"  LoRA output (B @ A @ x):       {lora_output[0, :4].tolist()[:4]}...")
    print(f"  Total (base + lora):           {total_output[0, :4].tolist()[:4]}...")

    print(f"\nNote: LoRA output is ~0 because B is initialized to zeros!")
    print(f"During training, B learns non-zero values, and the adapter contributes.")

    # Simulate trained adapter
    print(f"\n--- After training (simulated): ---")
    B_trained = mx.array(np.random.randn(d_out, r).astype(np.float32) * 0.1)
    lora_output_trained = (alpha / r) * (x @ A.T @ B_trained.T)
    total_trained = base_output + lora_output_trained

    print(f"  LoRA output (trained):         {lora_output_trained[0, :4].tolist()[:4]}...")
    print(f"  Total (base + trained lora):   {total_trained[0, :4].tolist()[:4]}...")


def main():
    print("="*60)
    print("MLX LoRA EXPLORATION")
    print("="*60)

    # First, explain the math
    explain_lora_math()

    # Then demonstrate with actual numbers
    demonstrate_lora_forward()

    print("\n" + "="*60)
    print("LOADING A REAL MODEL")
    print("="*60)

    # Try to load a small model to inspect
    # Using a tiny model for quick loading
    model_name = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

    print(f"\nLoading {model_name}...")
    print("(This downloads ~300MB on first run)")

    try:
        model, tokenizer = load(model_name)

        total_params = count_parameters(model.parameters())
        print(f"\nModel loaded!")
        print(f"Total parameters: {total_params:,}")

        # Show model structure
        print(f"\nModel structure (first few layers):")
        print("-" * 40)

        # Get layer info
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            first_layer = model.model.layers[0]
            print(f"Transformer layer structure:")
            for name, child in first_layer.children().items():
                if hasattr(child, 'children'):
                    print(f"  {name}:")
                    for subname, subchild in child.children().items():
                        if isinstance(subchild, nn.Linear):
                            print(f"    {subname}: Linear{subchild.weight.shape}")
                elif isinstance(child, nn.Linear):
                    print(f"  {name}: Linear{child.weight.shape}")

        print("\n" + "="*60)
        print("WHICH LAYERS GET LoRA?")
        print("="*60)
        print("""
When you set lora_targets: "all-linear", these get adapters:

ATTENTION:
  - q_proj: Query projection     (learns WHAT to attend to)
  - k_proj: Key projection       (learns WHAT is available)
  - v_proj: Value projection     (learns WHAT to extract)
  - o_proj: Output projection    (learns HOW to combine)

MLP (Feed-Forward):
  - gate_proj: Gating mechanism  (learns WHICH features to activate)
  - up_proj: Expansion           (projects to larger hidden dim)
  - down_proj: Compression       (projects back to model dim)

Common strategies:
  - QV-only: Just q_proj + v_proj (fewer params, often works well)
  - All-linear: Everything above (more capacity, better for complex tasks)
        """)

    except Exception as e:
        print(f"Could not load model: {e}")
        print("Run this script again after ensuring you have internet access.")

    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("""
Now that you understand LoRA:

1. Run 02_prepare_data.py to create a training dataset
2. Run 03_finetune.py to train your own LoRA adapter
3. Run 04_inference.py to test your fine-tuned model

Key things to experiment with:
- Rank (r): Start with 16, try 8 vs 32 vs 64
- Which layers: Try QV-only vs all-linear
- Learning rate: LoRA often needs lower LR (1e-5 to 1e-4)
    """)


if __name__ == "__main__":
    main()
