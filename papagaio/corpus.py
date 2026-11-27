"""Builds the training text from data/topics.txt and data/dialogues.txt.

Topics are expanded into thousands of random multi-turn conversations, with the
user side lightly "dirtied" (no accents, no punctuation, caps) so the model
copes with how people actually type.
"""

import random
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

USER_TAG = "Você: "
BOT_TAG = "Papagaio: "
DIALOGUE_SEP = "\n\n"

# Bot replies containing one of these keys steer which topic the user picks next.
FOLLOW_UPS = {
    "E você": ["estou_bem", "estou_bem", "estou_mal", "cansado", "feliz"],
    "como você tá": ["estou_bem", "estou_bem", "estou_mal", "cansado"],
    "Quer outra?": ["piada"],
    "Quer falar sobre isso?": ["sim", "nao", "estou_mal", "obrigado"],
    "Como ele se chama?": ["animal_nome"],
    "como se chama?": ["nome_usuario", "nome_usuario_outro"],
    "Bora conversar": ["me_pergunta", "piada", "quem_e_voce", "tedio"],
}

GREETINGS = ["saudacao", "saudacao", "saudacao", "bom_dia", "boa_tarde", "boa_noite_chegada", "volta"]
FAREWELLS = ["tchau", "tchau", "boa_noite_despedida", "obrigado"]


@dataclass
class Topic:
    name: str
    user: list = field(default_factory=list)
    bot: list = field(default_factory=list)


def with_local(path: Path) -> list:
    """The public file plus its optional personal sibling (name.local.txt, kept out of git)."""
    local = path.with_name(path.stem + ".local" + path.suffix)
    return [path, local] if local.exists() else [path]


def load_topics(path: Path = DATA_DIR / "topics.txt") -> dict:
    topics = {}
    current = None
    lines = []
    for p in with_local(path):
        lines += p.read_text(encoding="utf-8").splitlines()
    for raw in lines:
        line = raw.strip()
        if line.startswith("## "):
            name = line[3:].strip()
            current = topics.setdefault(name, Topic(name))
        elif current and line.startswith(">"):
            current.user.append(line[1:].strip())
        elif current and line.startswith("<"):
            current.bot.append(line[1:].strip())
    broken = [t.name for t in topics.values() if not t.user or not t.bot]
    if broken:
        raise ValueError(f"topics without user lines or replies: {broken}")
    return topics


def load_dialogues(path: Path = DATA_DIR / "dialogues.txt") -> list:
    blocks = []
    for p in with_local(path):
        text = p.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        blocks += [b.strip() for b in text.split("\n\n") if b.strip()]
    return blocks


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def dirty(text: str, rng: random.Random) -> str:
    """Mimics casual typing on the user side."""
    if rng.random() < 0.35:
        text = strip_accents(text)
    if rng.random() < 0.3:
        text = text.rstrip("?!.,")
    if rng.random() < 0.25:
        text = text[:1].upper() + text[1:]
    if rng.random() < 0.04:
        text = text.upper()
    if rng.random() < 0.05 and text and text[-1].isalpha():
        text += text[-1] * rng.randint(1, 3)
    return text


def random_dialogue(topics: dict, rng: random.Random) -> str:
    names = list(topics)
    turns = rng.choices([1, 2, 3, 4, 5, 6], weights=[2, 4, 5, 4, 3, 2])[0]
    lines = []
    reply = ""
    for i in range(turns):
        pick = None
        for key, options in FOLLOW_UPS.items():
            options = [o for o in options if o in topics]
            if key in reply and options and rng.random() < 0.7:
                pick = rng.choice(options)
                break
        if pick is None:
            greetings = [g for g in GREETINGS if g in topics]
            farewells = [f for f in FAREWELLS if f in topics]
            if i == 0 and greetings and rng.random() < 0.45:
                pick = rng.choice(greetings)
            elif i == turns - 1 and turns > 1 and farewells and rng.random() < 0.3:
                pick = rng.choice(farewells)
            else:
                pick = rng.choice(names)
        topic = topics[pick]
        reply = rng.choice(topic.bot)
        lines.append(USER_TAG + dirty(rng.choice(topic.user), rng))
        lines.append(BOT_TAG + reply)
    return "\n".join(lines)


def build_text(target_chars: int, seed: int, dialogue_share: float = 0.12) -> str:
    rng = random.Random(seed)
    topics = load_topics()
    handwritten = load_dialogues()
    parts = []
    size = 0
    while size < target_chars:
        if rng.random() < dialogue_share:
            block = rng.choice(handwritten)
        else:
            block = random_dialogue(topics, rng)
        parts.append(block)
        size += len(block) + len(DIALOGUE_SEP)
    return DIALOGUE_SEP + DIALOGUE_SEP.join(parts) + DIALOGUE_SEP


if __name__ == "__main__":
    print(build_text(3000, seed=1))
