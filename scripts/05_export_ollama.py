#!/usr/bin/env python3
"""
Export Fine-Tuned Model to Ollama
==================================

This script:
1. Fuses LoRA weights into the base model
2. Converts to HuggingFace format
3. Guides you through GGUF conversion for Ollama

Run: python scripts/05_export_ollama.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
ADAPTER_PATH = PROJECT_DIR / "outputs" / "lora_adapters"
FUSED_PATH = PROJECT_DIR / "outputs" / "fused_model"


def step1_fuse_model():
    """Fuse LoRA adapters into the base model."""
    print("="*60)
    print("STEP 1: FUSING LoRA INTO BASE MODEL")
    print("="*60)
    print("""
What this does:
- Takes the frozen base model weights (W)
- Takes your trained LoRA weights (A, B)
- Computes: W_new = W + scale * (B @ A)
- Saves as a single model with no adapter
    """)

    model = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

    # mlx_lm.fuse merges adapter into base model
    # --de-quantize converts from 4-bit back to fp16 (needed for GGUF conversion)
    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model,
        "--adapter-path", str(ADAPTER_PATH),
        "--save-path", str(FUSED_PATH),
        "--dequantize",  # Important: GGUF needs fp16, not 4-bit MLX format
    ]

    print(f"Running: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True)
        print(f"\n✓ Fused model saved to: {FUSED_PATH}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Fusion failed: {e}")
        return False


def step2_convert_to_gguf():
    """Instructions for GGUF conversion."""
    print("\n" + "="*60)
    print("STEP 2: CONVERT TO GGUF FORMAT")
    print("="*60)
    print("""
GGUF is the format Ollama uses (from llama.cpp).

IMPORTANT: Conversion is a 2-step process:
1. Convert HuggingFace model to GGUF (f16)
2. Quantize to smaller format (q4_k_m)

SETUP: Clone llama.cpp
----------------------
git clone https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
pip install -r /tmp/llama.cpp/requirements.txt

STEP 2a: Convert to GGUF (f16)
------------------------------
python /tmp/llama.cpp/convert_hf_to_gguf.py outputs/fused_model \\
    --outtype f16 \\
    --outfile outputs/my-python-coder-f16.gguf

STEP 2b: Quantize to Q4_K_M
---------------------------
# Install llama.cpp tools via Homebrew (for llama-quantize)
brew install llama.cpp

llama-quantize outputs/my-python-coder-f16.gguf \\
    outputs/my-python-coder-q4.gguf Q4_K_M

Quantization options:
- f16:    Full precision, largest (~1GB for 0.5B model)
- q8_0:   8-bit, good quality (~500MB)
- Q4_K_M: 4-bit, balanced quality/size (~380MB) ← Recommended
- Q4_0:   4-bit, smallest, lower quality

Note: convert_hf_to_gguf.py only supports f16/bf16/f32/q8_0.
      Use llama-quantize for other quantization types.
    """)


def step3_import_to_ollama():
    """Instructions for Ollama import."""
    print("\n" + "="*60)
    print("STEP 3: IMPORT INTO OLLAMA")
    print("="*60)
    print("""
Once you have the GGUF file, create a Modelfile in the outputs directory:

cat > outputs/Modelfile << 'EOF'
FROM ./my-python-coder-q4.gguf

# Parameters
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"

# System prompt
SYSTEM "You are a helpful Python coding assistant. Write clean, concise code."

# Qwen2 chat template
TEMPLATE \"\"\"{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
\"\"\"
EOF

Then import (from outputs directory):
cd outputs
ollama create my-python-coder -f Modelfile

Test it:
ollama run my-python-coder "Write a function to sort a list"


FOR CURSOR:
-----------
Once the model is in Ollama, Cursor can use it:

1. Open Cursor Settings → Models
2. Add a new model with:
   - Provider: Ollama
   - Model name: my-python-coder
   - Endpoint: http://localhost:11434

Or in .cursor/settings.json:
{
  "models": [{
    "name": "my-python-coder",
    "provider": "ollama",
    "endpoint": "http://localhost:11434"
  }]
}
    """)


def main():
    print("="*60)
    print("EXPORT TO OLLAMA / CURSOR")
    print("="*60)
    print("""
This will convert your fine-tuned model for use in:
- Ollama (local LLM runner)
- Cursor (via Ollama integration)
- Any llama.cpp compatible tool
    """)

    # Check adapter exists
    if not (ADAPTER_PATH / "adapters.safetensors").exists():
        print("ERROR: No adapter found. Run training first.")
        return

    input("Press Enter to start fusion...")

    if step1_fuse_model():
        step2_convert_to_gguf()
        step3_import_to_ollama()

        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print(f"""
1. ✓ Fused model saved to: {FUSED_PATH}

2. Convert to GGUF (2-step process):
   # Setup
   git clone https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
   pip install -r /tmp/llama.cpp/requirements.txt
   brew install llama.cpp

   # Convert to f16 GGUF
   python /tmp/llama.cpp/convert_hf_to_gguf.py {FUSED_PATH} \\
       --outtype f16 --outfile outputs/my-python-coder-f16.gguf

   # Quantize to Q4_K_M
   llama-quantize outputs/my-python-coder-f16.gguf \\
       outputs/my-python-coder-q4.gguf Q4_K_M

3. Import to Ollama:
   cd outputs
   ollama create my-python-coder -f Modelfile

4. Use in Cursor via Ollama provider
        """)


if __name__ == "__main__":
    main()
