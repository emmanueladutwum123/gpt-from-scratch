# GPT from Scratch — PyTorch

A complete GPT-2-style transformer language model built from first principles in PyTorch. Trains a character-level model on Shakespeare's complete works and generates coherent text.

## Architecture

```
Embedding + Positional Encoding
→ N × [LayerNorm → Multi-Head Causal Self-Attention → LayerNorm → Feed-Forward (GELU)]
→ LayerNorm → LM Head (weight-tied to embedding)
```

| Hyperparameter | Value |
|---|---|
| Parameters | ~10M (default config) |
| Layers | 6 transformer blocks |
| d_model | 384 |
| Attention heads | 6 |
| Context length | 256 tokens |
| Optimizer | AdamW (β₁=0.9, β₂=0.95) |
| LR schedule | Cosine annealing with warmup |
| Val loss (Shakespeare) | ~1.4 |

## Features

- **Multi-head causal self-attention** with causal mask extended lazily, no memory waste
- **Top-k and nucleus (top-p) sampling** for text generation
- **Weight tying** between token embedding and LM head
- **Separate weight decay** — no decay for biases and LayerNorm params
- **Gradient clipping** and cosine LR schedule with linear warmup
- **GPU/MPS/CPU** auto-selection

## Quick Start

```bash
pip install torch pytest

# Download Shakespeare (1MB)
python -c "
import urllib.request
urllib.request.urlretrieve(
  'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
  'data/shakespeare.txt'
)
print('Downloaded.')
"

# Train (~5000 steps, ~20 min GPU / ~2 hr CPU)
python train.py --max_steps 5000

# Generate text
python generate.py --checkpoint checkpoints/best.pt --prompt "ROMEO:" --max_tokens 300
```

## Run Tests

```bash
pytest tests/ -v
```

## Implementation Details

- `model/attention.py` — `MultiHeadSelfAttention` with lazily extended causal mask, `FeedForward` (GELU), `TransformerBlock`
- `model/gpt.py` — `GPT` class, `GPTConfig` dataclass, `generate()` with top-k/p/temperature
- `model/tokenizer.py` — `CharTokenizer` with save/load (JSON)
- `train.py` — cosine LR schedule with warmup, AdamW with separate weight decay groups, periodic evaluation
- `generate.py` — loads checkpoint + tokenizer, interactive generation

## Tech Stack

Python 3.11 · PyTorch 2.1 · pytest · GitHub Actions CI
