"""Trains the Papagaio from scratch: python -m papagaio.train"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch

from . import __version__
from .corpus import build_text
from .model import GPT, GPTConfig, CharTokenizer, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "checkpoints" / "papagaio.pt"


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(model, data, cfg, batch_size, device, iters=40):
    model.eval()
    losses = torch.zeros(iters)
    for k in range(iters):
        x, y = get_batch(data, cfg.block_size, batch_size, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def lr_at(step, max_steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    ap = argparse.ArgumentParser(description="Treina o Papagaio do zero.")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--chars", type=int, default=4_000_000, help="tamanho do texto de treino")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", type=Path, default=CHECKPOINT)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    print("Montando o texto de treino...")
    train_text = build_text(args.chars, seed=args.seed)
    val_text = build_text(args.chars // 10, seed=args.seed + 1)
    tok = CharTokenizer.from_text(train_text + val_text)
    train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)
    print(f"  {len(train_text):,} caracteres de treino, {tok.vocab_size} símbolos diferentes")

    cfg = GPTConfig(vocab_size=tok.vocab_size)
    model = GPT(cfg).to(device)
    print(f"Modelo: {model.num_params() / 1e6:.1f} milhões de parâmetros, rodando em {device}")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=device == "cuda",
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    start = time.time()
    for step in range(args.steps + 1):
        if step % 500 == 0 or step == args.steps:
            val = estimate_loss(model, val_data, cfg, args.batch, device)
            mark = ""
            if val < best_val:
                best_val = val
                save_checkpoint(args.out, model, tok, {
                    "version": __version__, "step": step, "val_loss": round(val, 4),
                    "params": model.num_params(),
                })
                mark = "  (salvo)"
            print(f"passo {step:5d} | perda de validação {val:.4f} | {time.time() - start:5.0f}s{mark}")
        if step == args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, warmup=200)
        x, y = get_batch(train_data, cfg.block_size, args.batch, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    print(f"Pronto em {time.time() - start:.0f}s. Melhor perda: {best_val:.4f}. Pesos em {args.out}")


if __name__ == "__main__":
    main()
