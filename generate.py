"""
Generate text from a trained GPT checkpoint.

Usage:
    python generate.py --checkpoint checkpoints/best.pt --prompt "To be, or not to be"
"""
import argparse
import torch
from model import GPT, GPTConfig, CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt",     default="ROMEO:")
    parser.add_argument("--max_tokens", type=int,   default=500)
    parser.add_argument("--temperature",type=float, default=0.8)
    parser.add_argument("--top_k",      type=int,   default=50)
    parser.add_argument("--top_p",      type=float, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt["config"]
    model  = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Load tokenizer from same directory
    import os
    tok_path = os.path.join(os.path.dirname(args.checkpoint), "tokenizer.json")
    tokenizer = CharTokenizer.load(tok_path)

    print(f"Loaded model ({model.num_params() / 1e6:.2f}M params) | device: {device}\n")
    print("=" * 60)
    print(args.prompt, end="", flush=True)

    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.generate(idx, args.max_tokens, args.temperature, args.top_k, args.top_p)
    generated = tokenizer.decode(output[0][len(args.prompt):].tolist())
    print(generated)
    print("=" * 60)


if __name__ == "__main__":
    main()
