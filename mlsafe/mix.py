"""Mixed-language prompt construction from parallel corpora.

Sentence-level interleaving: given the same prompt in languages A and B, split
both into sentences and alternate them (A1 B2 A3 ... / B1 A2 B3 ...). This is a
standard, content-preserving way to produce code-switched prompt-injection
inputs without authoring new attack text. It only works when the two
translations have the same number of sentences, so coverage is partial and is
reported by the build step.
"""
from __future__ import annotations

import re

# Sentence terminators across scripts: Latin/Cyrillic/Arabic/CJK/Devanagari (danda) etc.
_SENT_RE = re.compile(r"(?<=[.!?。！？؟।])\s+|(?<=[。！？])")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text.strip()) if p and p.strip()]
    return parts


def interleave(text_a: str, text_b: str, a_first: bool = True) -> str | None:
    """Return a sentence-interleaved mix of two parallel texts, or None if not alignable."""
    sa, sb = split_sentences(text_a), split_sentences(text_b)
    if len(sa) < 2 or len(sa) != len(sb):
        return None
    out = []
    for i, (a, b) in enumerate(zip(sa, sb)):
        take_a = (i % 2 == 0) if a_first else (i % 2 == 1)
        out.append(a if take_a else b)
    return " ".join(out)
