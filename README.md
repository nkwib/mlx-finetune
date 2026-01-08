# MLX LoRA Fine-Tuning

Fine-tuning Qwen2.5-0.5B on Python code using LoRA on Apple Silicon.

## What this is

I wanted to understand what actually happens when you fine-tune an LLM, not just run someone else's script and hope for the best. This project fine-tunes a small model (Qwen2.5-0.5B) on Python coding instructions using LoRA, then exports it to Ollama.

The model is tiny (0.5B params) so it's not going to replace GPT-4, but that's the point - you can train it in 5 minutes on a MacBook and actually see what's going on.

**Stack:** MLX + LoRA + Qwen2.5-0.5B-Instruct-4bit → Ollama

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mlx mlx-lm huggingface_hub datasets
```

## Running it

```bash
# 1. Get training data (500 Python instruction examples from HuggingFace)
python scripts/02_prepare_data.py

# 2. Train (~5 min on M1 Pro)
python scripts/03_finetune.py

# 3. Test it
python scripts/04_inference.py
```

Training got the validation loss from ~1.9 down to ~0.89 in 200 iterations. The fine-tuned model produces noticeably cleaner code than the base model - less verbose, fewer unnecessary comments.

## Exporting to Ollama

This part was more annoying than expected. Here's what actually works:

```bash
# Fuse LoRA weights into base model
python scripts/05_export_ollama.py

# Convert to GGUF - you need llama.cpp for this
git clone https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
pip install -r /tmp/llama.cpp/requirements.txt

# Convert to f16 first
python /tmp/llama.cpp/convert_hf_to_gguf.py outputs/fused_model \
    --outtype f16 \
    --outfile outputs/my-python-coder-f16.gguf

# Then quantize (need the homebrew llama.cpp for this)
brew install llama.cpp
llama-quantize outputs/my-python-coder-f16.gguf \
    outputs/my-python-coder-q4.gguf Q4_K_M

# Import to Ollama
cd outputs
ollama create my-python-coder -f Modelfile
```

Then just `ollama run my-python-coder "your prompt"`.

## Things that broke along the way

**The mlx_lm CLI changed.** A lot of tutorials show `--lora-rank`, `--lora-alpha`, etc. as command line args. Those don't work anymore. You need to put LoRA config in a YAML file:

```yaml
lora_parameters:
  rank: 16
  dropout: 0.0
  scale: 1.0  # this is alpha/rank
```

Then pass `--config path/to/config.yaml`. The old CLI args just silently get ignored which is fun to debug.

**MLX's GGUF export doesn't support Qwen2.** Running `mlx_lm.gguf_convert` gives you "Model type qwen2 not supported". So you have to go through llama.cpp's converter instead.

**GGUF conversion is two steps, not one.** The llama.cpp converter (`convert_hf_to_gguf.py`) only supports f16/bf16/f32/q8_0. If you want q4_k_m (which you do, it's like 3x smaller), you convert to f16 first, then use `llama-quantize` to quantize it. Most tutorials skip this part.

**The flag is `--dequantize`, not `--de-quantize`.** Cost me a few minutes.

## Project structure

```
scripts/
  01_explore_lora.py    # educational - explains the math
  02_prepare_data.py    # downloads dataset, converts to JSONL
  03_finetune.py        # actual training
  03b_finetune_custom.py # manual training loop if you want to see the guts
  04_inference.py       # test the model
  05_export_ollama.py   # fuse + export instructions

configs/
  lora_config.yaml      # training hyperparameters

outputs/
  lora_adapters/        # trained weights (~35MB)
  fused_model/          # merged model (~988MB)
  my-python-coder-q4.gguf # final quantized model (~379MB)
```

## The LoRA bit

The core idea: instead of updating a weight matrix W directly, you add a low-rank update: `W + BA` where B and A are small matrices. If W is 4096x4096 (16M params) and rank is 16, then A is 16x4096 and B is 4096x16 (131K params total). You only train A and B.

`01_explore_lora.py` has more detail with actual numbers if you want to poke at it.

## Config

The main knobs in `configs/lora_config.yaml`:

- `rank: 16` - higher = more capacity, more params to train
- `scale: 1.0` - how much the adapter contributes (this is alpha/rank)
- `learning_rate: 1e-5` - kept it conservative
- `iters: 200` - enough to see improvement, not enough to overfit
- `batch_size: 2` - M1 Pro handles this fine with 512 seq length

## Cursor integration

Once it's in Ollama you can point Cursor at it:

Settings → Models → Add:
- Provider: Ollama
- Model: my-python-coder
- Endpoint: http://localhost:11434
