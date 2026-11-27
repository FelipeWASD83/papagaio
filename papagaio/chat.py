"""Talk to the Papagaio: python -m papagaio.chat"""

import argparse
import sys
from pathlib import Path

import torch

from .corpus import USER_TAG, BOT_TAG, DIALOGUE_SEP
from .model import load_checkpoint
from .train import CHECKPOINT

REPLY_ROOM = 120  # characters kept free in the context window for the answer


class Parrot:
    def __init__(self, path: Path, temperature: float, top_k: int, device: str):
        self.model, self.tok, self.meta = load_checkpoint(path, device)
        self.device = device
        self.temperature = temperature
        self.top_k = top_k
        self.history = []

    def reset(self):
        self.history = []

    def _prompt(self, message: str) -> str:
        turns = list(self.history)
        limit = self.model.cfg.block_size - REPLY_ROOM
        while True:
            lines = [f"{USER_TAG}{u}\n{BOT_TAG}{b}" for u, b in turns]
            lines.append(f"{USER_TAG}{message}\n{BOT_TAG}")
            text = DIALOGUE_SEP + "\n".join(lines)
            if len(text) <= limit or not turns:
                return text[-limit:]
            turns.pop(0)

    def reply(self, message: str) -> str:
        message = " ".join(message.split())
        prompt = self._prompt(message)
        idx = torch.tensor([self.tok.encode(prompt)], device=self.device)
        out = self.model.generate(
            idx, max_new_tokens=REPLY_ROOM, temperature=self.temperature,
            top_k=self.top_k, stop_id=self.tok.stoi["\n"],
        )
        answer = self.tok.decode(out[0, idx.shape[1]:].tolist()).strip()
        answer = answer or "..."
        self.history.append((message, answer))
        return answer


def main():
    ap = argparse.ArgumentParser(description="Conversa com o Papagaio.")
    ap.add_argument("--pesos", type=Path, default=CHECKPOINT)
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--diga", action="append", help="fala sem abrir o modo interativo (pode repetir)")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdin.reconfigure(encoding="utf-8")
    if not args.pesos.exists():
        print(f"Não achei os pesos em {args.pesos}. Rode o treino primeiro (treinar.bat).")
        return 1
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bot = Parrot(args.pesos, args.temperatura, args.top_k, device)

    if args.diga:
        for msg in args.diga:
            print(f"Você: {msg}")
            print(f"Papagaio: {bot.reply(msg)}")
        return 0

    meta = bot.meta
    print(f"Papagaio {meta.get('version', '?')} ({meta.get('params', 0) / 1e6:.1f} mi de parâmetros, {device})")
    print("Digite e aperte Enter. /limpar esquece a conversa, /sair fecha.\n")
    while True:
        try:
            msg = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg.lower() in ("/sair", "/exit", "/quit"):
            break
        if msg.lower() == "/limpar":
            bot.reset()
            print("(conversa esquecida)\n")
            continue
        print(f"Papagaio: {bot.reply(msg)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
