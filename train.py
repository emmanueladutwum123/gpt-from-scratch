"""
GPT training script — trains a character-level language model on Shakespeare.
Achieves ~1.4 validation loss in ~20 min on a modern GPU (or ~90 min on CPU).
"""
import os
import math
import time
import argparse
from pathlib import Path

import torch
from model import GPT, GPTConfig, CharTokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x  = torch.stack([data[i:i + block_size] for i in ix])
    y  = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def cosine_lr(step: int, warmup: int, total: int, lr_max: float, lr_min: float) -> float:
    if step < warmup:
        return lr_max * step / warmup
    if step > total:
        return lr_min
    ratio = (step - warmup) / (total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * ratio))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data/shakespeare.txt")
    parser.add_argument("--out",        default="checkpoints")
    parser.add_argument("--block_size", type=int,   default=256)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--d_model",    type=int,   default=384)
    parser.add_argument("--n_heads",    type=int,   default=6)
    parser.add_argument("--n_layers",   type=int,   default=6)
    parser.add_argument("--dropout",    type=float, default=0.1)
    parser.add_argument("--max_steps",  type=int,   default=5000)
    parser.add_argument("--warmup",     type=int,   default=100)
    parser.add_argument("--lr_max",     type=float, default=6e-4)
    parser.add_argument("--lr_min",     type=float, default=6e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip",  type=float, default=1.0)
    parser.add_argument("--eval_every", type=int,   default=500)
    parser.add_argument("--eval_iters", type=int,   default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    text = Path(args.data).read_text()
    tokenizer = CharTokenizer(text)
    print(f"Vocab size: {tokenizer.vocab_size} | Dataset: {len(text):,} chars")

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    config = GPTConfig(
        vocab_size  = tokenizer.vocab_size,
        block_size  = args.block_size,
        d_model     = args.d_model,
        n_heads     = args.n_heads,
        n_layers    = args.n_layers,
        dropout     = args.dropout,
    )
    model = GPT(config).to(device)
    print(f"Parameters: {model.num_params() / 1e6:.2f}M")

    # Separate weight decay: no decay for biases and LayerNorm params
    decay_params  = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay_params,   "weight_decay": args.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ], lr=args.lr_max, betas=(0.9, 0.95))

    os.makedirs(args.out, exist_ok=True)
    tokenizer.save(f"{args.out}/tokenizer.json")

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        losses = {}
        for split_name, split_data in [("train", train_data), ("val", val_data)]:
            ls = []
            for _ in range(args.eval_iters):
                x, y = get_batch(split_data, args.block_size, args.batch_size, device)
                _, loss = model(x, y)
                ls.append(loss.item())
            losses[split_name] = sum(ls) / len(ls)
        model.train()
        return losses

    model.train()
    best_val = float("inf")
    t0 = time.time()

    for step in range(args.max_steps + 1):
        lr = cosine_lr(step, args.warmup, args.max_steps, args.lr_max, args.lr_min)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % args.eval_every == 0:
            losses = estimate_loss()
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                  f"lr {lr:.2e} | {elapsed:.0f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"step": step, "model": model.state_dict(), "config": config}, f"{args.out}/best.pt")

        if step == args.max_steps:
            break

        x, y  = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    print(f"\nBest validation loss: {best_val:.4f}")
    print(f"Checkpoint saved to {args.out}/best.pt")


if __name__ == "__main__":
    main()
