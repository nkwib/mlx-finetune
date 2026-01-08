#!/usr/bin/env python3
"""
Inference with Fine-Tuned Model
================================

This script loads your fine-tuned LoRA adapter and generates responses.

Run: python scripts/04_inference.py
"""

from pathlib import Path
from mlx_lm import load, generate

PROJECT_DIR = Path(__file__).parent.parent
ADAPTER_PATH = PROJECT_DIR / "outputs" / "lora_adapters"


def explain_inference():
    """Explain how inference with LoRA works."""
    print("="*60)
    print("HOW LoRA INFERENCE WORKS")
    print("="*60)
    print("""
Two approaches to use a LoRA-tuned model:

1. DYNAMIC LOADING (what we do here)
   - Load base model
   - Load LoRA adapter separately
   - At runtime: output = base(x) + lora(x)
   - Pros: Can swap adapters, smaller files
   - Cons: Slightly slower (two computations)

2. MERGED WEIGHTS
   - Merge LoRA into base: W_new = W + B @ A
   - Save as single model
   - Pros: Faster inference, simpler deployment
   - Cons: Larger file, can't swap adapters

MLX supports both! We'll use dynamic loading for flexibility.
    """)


def run_inference():
    """Load model with adapter and generate."""
    print("\n" + "="*60)
    print("LOADING MODEL WITH ADAPTER")
    print("="*60)

    base_model = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

    # Check if adapter exists
    if not ADAPTER_PATH.exists():
        print(f"ERROR: Adapter not found at {ADAPTER_PATH}")
        print("Run training first: python scripts/03_finetune.py")
        return

    print(f"Base model: {base_model}")
    print(f"Adapter: {ADAPTER_PATH}")

    # Load model with adapter
    model, tokenizer = load(
        base_model,
        adapter_path=str(ADAPTER_PATH)
    )

    print("Model loaded successfully!")

    # Test prompts - these should relate to your training data
    test_prompts = [
        "Write a Python function to reverse a string",
        "Write a function to check if a number is prime",
        "Write a Python function to merge two sorted lists",
    ]

    print("\n" + "="*60)
    print("GENERATING RESPONSES")
    print("="*60)

    for prompt in test_prompts:
        print(f"\n{'─'*60}")
        print(f"PROMPT: {prompt}")
        print(f"{'─'*60}")

        # Format as chat message
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Generate
        response = generate(
            model,
            tokenizer,
            prompt=formatted,
            max_tokens=256,
            temp=0.7,
            verbose=False
        )

        print(f"RESPONSE:\n{response}")

    # Interactive mode
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("Type your prompts (or 'quit' to exit):\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            if not user_input:
                continue

            messages = [{"role": "user", "content": user_input}]
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            response = generate(
                model,
                tokenizer,
                prompt=formatted,
                max_tokens=512,
                temp=0.7,
                verbose=False
            )

            print(f"Assistant: {response}\n")

        except KeyboardInterrupt:
            print("\n\nExiting...")
            break


def compare_with_base():
    """Compare fine-tuned model with base model."""
    print("\n" + "="*60)
    print("COMPARING: BASE vs FINE-TUNED")
    print("="*60)

    base_model = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
    test_prompt = "Write a Python function to calculate the nth Fibonacci number"

    # Load base model (no adapter)
    print("\nLoading base model...")
    base, tokenizer = load(base_model)

    # Load fine-tuned model
    print("Loading fine-tuned model...")
    finetuned, _ = load(base_model, adapter_path=str(ADAPTER_PATH))

    messages = [{"role": "user", "content": test_prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    print(f"\nPrompt: {test_prompt}")

    print("\n--- BASE MODEL ---")
    base_response = generate(base, tokenizer, prompt=formatted, max_tokens=200, verbose=False)
    print(base_response)

    print("\n--- FINE-TUNED MODEL ---")
    ft_response = generate(finetuned, tokenizer, prompt=formatted, max_tokens=200, verbose=False)
    print(ft_response)


def main():
    explain_inference()

    print("\nOptions:")
    print("1. Run inference with fine-tuned model")
    print("2. Compare base vs fine-tuned")
    print("3. Both")

    choice = input("\nChoice [1/2/3]: ").strip()

    if choice == "1":
        run_inference()
    elif choice == "2":
        compare_with_base()
    else:
        compare_with_base()
        run_inference()


if __name__ == "__main__":
    main()
