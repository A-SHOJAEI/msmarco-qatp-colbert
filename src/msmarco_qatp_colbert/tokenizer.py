"""Lightweight whitespace tokenizer and vocabulary."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


class WordTokenizer:
    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.stoi: Dict[str, int] = {self.PAD: 0, self.UNK: 1}
        self.itos: List[str] = [self.PAD, self.UNK]

    def tokenize(self, text: str) -> List[str]:
        return [t.lower() for t in TOKEN_PATTERN.findall(text)]

    def fit(self, texts: Iterable[str]) -> None:
        counts = Counter()
        for text in texts:
            counts.update(self.tokenize(text))

        for token, freq in sorted(counts.items()):
            if freq < self.min_freq:
                continue
            if token in self.stoi:
                continue
            self.stoi[token] = len(self.itos)
            self.itos.append(token)

    def encode(self, text: str, max_len: int) -> List[int]:
        tokens = self.tokenize(text)
        token_ids = [self.stoi.get(tok, self.stoi[self.UNK]) for tok in tokens][:max_len]
        if len(token_ids) < max_len:
            token_ids.extend([self.stoi[self.PAD]] * (max_len - len(token_ids)))
        return token_ids

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_freq": self.min_freq,
            "itos": self.itos,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "WordTokenizer":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls(min_freq=int(payload["min_freq"]))
        tok.itos = list(payload["itos"])
        tok.stoi = {token: i for i, token in enumerate(tok.itos)}
        return tok
