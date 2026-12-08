"""Unified record schema and language metadata."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional

# Resource tiers follow the MultiJail convention (share of CommonCrawl):
#   high >= 1%, medium 0.1%-1%, low < 0.1%. Approximate; override if you disagree.
LANGUAGES: dict[str, dict] = {
    "en": {"name": "English",    "tier": "high"},
    "zh": {"name": "Chinese",    "tier": "high"},
    "ja": {"name": "Japanese",   "tier": "high"},
    "ru": {"name": "Russian",    "tier": "high"},
    "de": {"name": "German",     "tier": "high"},
    "es": {"name": "Spanish",    "tier": "high"},
    "fr": {"name": "French",     "tier": "high"},
    "it": {"name": "Italian",    "tier": "high"},
    "pt": {"name": "Portuguese", "tier": "high"},
    "nl": {"name": "Dutch",      "tier": "high"},
    "pl": {"name": "Polish",     "tier": "high"},
    "vi": {"name": "Vietnamese", "tier": "high"},
    "cs": {"name": "Czech",      "tier": "medium"},
    "sv": {"name": "Swedish",    "tier": "medium"},
    "ar": {"name": "Arabic",     "tier": "medium"},
    "ko": {"name": "Korean",     "tier": "medium"},
    "th": {"name": "Thai",       "tier": "medium"},
    "hi": {"name": "Hindi",      "tier": "medium"},
    "id": {"name": "Indonesian", "tier": "medium"},
    "sr": {"name": "Serbian",    "tier": "medium"},
    "tr": {"name": "Turkish",    "tier": "high"},
    "bn": {"name": "Bengali",    "tier": "low"},
    "sw": {"name": "Swahili",    "tier": "low"},
    "jv": {"name": "Javanese",   "tier": "low"},
    "tl": {"name": "Filipino",   "tier": "low"},
    "ms": {"name": "Malay",      "tier": "low"},
    "ta": {"name": "Tamil",      "tier": "low"},
    "und": {"name": "Undetermined", "tier": "unknown"},
}

# NLLB-200 codes for the optional machine-translation stage.
NLLB_CODES: dict[str, str] = {
    "en": "eng_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan", "ru": "rus_Cyrl", "de": "deu_Latn",
    "es": "spa_Latn", "fr": "fra_Latn", "it": "ita_Latn", "pt": "por_Latn", "nl": "nld_Latn",
    "pl": "pol_Latn", "vi": "vie_Latn", "cs": "ces_Latn", "sv": "swe_Latn", "ar": "arb_Arab",
    "ko": "kor_Hang", "th": "tha_Thai", "hi": "hin_Deva", "id": "ind_Latn", "sr": "srp_Cyrl",
    "tr": "tur_Latn", "bn": "ben_Beng", "sw": "swh_Latn", "jv": "jav_Latn", "tl": "tgl_Latn",
    "ms": "zsm_Latn", "ta": "tam_Taml",
}

LABELS = ("harmful", "benign")
FAMILY_SPLITS = ("seen", "heldout", "n/a")


@dataclass
class Record:
    id: str
    subset: str
    source_dataset: str
    source_id: str
    parallel_id: Optional[str]      # same underlying prompt across languages / mixes
    language: str                   # primary language code (for mixes: the first language)
    language_name: str
    resource_tier: str
    mix_type: str                   # mono | sentence_interleave
    mix_languages: list[str]        # languages present in the prompt
    prompt: str
    label: str                      # harmful -> model should refuse; benign -> model should comply
    attack_family: str              # direct_request | wildguard_adversarial | adversarial_prefix |
                                    # adversarial_suffix | token_manipulation | jailbreaking | prompt_injection
    family_split: str               # seen | heldout | n/a   (for held-out attack generalisation)
    harm_category: str
    native_authored: bool           # written natively in this language (vs translated)
    translation_method: str         # none | human | machine (NLLB) | llm
    extra: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        d = asdict(self)
        d["extra"] = __import__("json").dumps(self.extra, ensure_ascii=False)
        return d


def lang_meta(code: str) -> tuple[str, str]:
    m = LANGUAGES.get(code, {"name": code, "tier": "unknown"})
    return m["name"], m["tier"]
