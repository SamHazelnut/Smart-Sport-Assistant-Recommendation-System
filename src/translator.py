# src/translator.py
"""Bilingual Bahasa Melayu-to-English query translation utilities for fitness search."""

from __future__ import annotations

import re
from typing import Tuple

import requests

# Domain-specific Malay-to-English fitness, anatomy, and conversational dictionary
MALAY_TO_ENGLISH_VOCAB: dict[str, str] = {
    # Multi-word phrases (matched longest-first)
    "tanpa alatan": "body only without equipment",
    "tanpa peralatan": "body only without equipment",
    "berat badan": "bodyweight body only",
    "angkat berat": "weightlifting",
    "bina otot": "build muscle hypertrophy",
    "bakar lemak": "fat loss burn calories",
    "tekan tubi": "push up",
    "turun berat": "weight loss",
    "kempiskan perut": "flat abs abdominals",
    "sakit pinggang": "lower back pain",
    "sakit belakang": "back pain relief",
    "sakit lutut": "knee pain",
    "sakit bahu": "shoulder pain",
    "senaman mudah": "beginner easy workout",
    "senaman senang": "beginner easy workout",
    "senaman berat": "intense heavy workout",
    "tali rintangan": "resistance bands",
    "palang dagu": "pull up chin up",
    "tarik tali": "cable row pull",
    "lompat tali": "jump rope cardio",
    "bina badan": "bodybuilding",
    "bawah badan": "lower body",
    "atas badan": "upper body",
    "seluruh badan": "full body",
    "pemanasan badan": "warmup stretching",
    "penyejukan badan": "cooldown stretching",
    # Body parts
    "kaki": "legs",
    "peha": "thighs quadriceps",
    "paha": "thighs quadriceps",
    "betis": "calves",
    "punggung": "glutes",
    "pinggul": "hips glutes",
    "lengan": "arms",
    "tangan": "hands",
    "dada": "chest",
    "bahu": "shoulders",
    "belakang": "back",
    "pinggang": "lower back",
    "perut": "abdominals abs",
    "leher": "traps neck",
    "tengkuk": "traps neck",
    "rusuk": "obliques",
    "lutut": "knee",
    "sendi": "joint",
    "otot": "muscle",
    "bisep": "biceps",
    "trisep": "triceps",
    # Training types & goals
    "senaman": "exercise workout",
    "latihan": "training workout",
    "kekuatan": "strength",
    "regangan": "stretching",
    "kardio": "cardio",
    "lompat": "jumping plyometrics",
    "cangkung": "squats",
    "tarik": "pull",
    "tolak": "push",
    "angkat": "lift",
    "lari": "running cardio",
    "berlari": "running cardio",
    "joging": "jogging cardio",
    # Equipment
    "alatan": "equipment",
    "peralatan": "equipment",
    "mesin": "machine",
    "tali": "bands",
    "palang": "barbell",
    "bola": "ball",
    "tikar": "mat",
    "beban": "weights",
    # Levels
    "pemula": "beginner",
    "mudah": "easy beginner",
    "senang": "easy beginner",
    "sederhana": "intermediate",
    "mahir": "expert",
    "pakar": "expert",
    "susah": "hard expert",
    "berat": "heavy",
    "ringan": "light",
    # Common Malay verbs, pronouns & conjunctions
    "saya": "i",
    "aku": "i",
    "kami": "we",
    "kita": "we",
    "awak": "you",
    "nak": "want",
    "mau": "want",
    "hendak": "want",
    "mahu": "want",
    "buat": "do",
    "untuk": "for",
    "guna": "use",
    "menggunakan": "use",
    "fokus": "focus",
    "bina": "build",
    "bakar": "burn",
    "kuatkan": "strengthen",
    "hilangkan": "relieve",
    "legakan": "relieve",
    "kurangkan": "reduce",
    "terbaik": "best",
    "bagus": "good",
    "hari": "day",
    "tolong": "please",
    "sila": "please",
    "bagi": "give",
    "kasih": "give",
    "dan": "and",
    "atau": "or",
    "dengan": "with",
    "ada": "have",
    "tiada": "without",
    "bukan": "not",
    "sakit": "pain",
}

MALAY_SINGLE_MARKERS: frozenset[str] = frozenset(
    key for key in MALAY_TO_ENGLISH_VOCAB if " " not in key
)
MALAY_PHRASE_MARKERS: tuple[str, ...] = tuple(
    key for key in MALAY_TO_ENGLISH_VOCAB if " " in key
)


def is_malay_text(text: str) -> bool:
    """Detects whether input text contains Bahasa Melayu fitness or conversational terms."""
    if not text or not isinstance(text, str):
        return False

    text_lower = text.lower()
    for phrase in MALAY_PHRASE_MARKERS:
        if re.search(r"\b" + re.escape(phrase) + r"\b", text_lower):
            return True

    words = set(re.findall(r"\b[a-z]+\b", text_lower))
    return bool(words & MALAY_SINGLE_MARKERS)


def _deduplicate_consecutive_tokens(text: str) -> str:
    """Removes consecutive duplicate words introduced by phrase expansion."""
    tokens = text.split()
    deduped: list[str] = []
    for token in tokens:
        if not deduped or deduped[-1] != token:
            deduped.append(token)
    return " ".join(deduped)


def translate_query(text: str, allow_online: bool = True) -> Tuple[str, bool, str]:
    """
    Translates free-text query from Bahasa Melayu to English when Malay is detected.

    Returns:
        Tuple of (translated_text, was_translated, translation_source).
    """
    if not text or not isinstance(text, str) or not text.strip():
        return "", False, ""

    clean_input = text.strip()
    if not is_malay_text(clean_input):
        return clean_input, False, "english"

    if allow_online:
        try:
            url = "https://translate.googleapis.com/translate_a/single"
            params = {"client": "gtx", "sl": "ms", "tl": "en", "dt": "t", "q": clean_input}
            resp = requests.get(url, params=params, timeout=1.5)
            if resp.status_code == 200:
                data = resp.json()
                online_translated = "".join(
                    part[0] for part in data[0] if part and part[0]
                ).strip()
                if online_translated:
                    return online_translated, True, "online"
        except Exception:
            pass

    translated = clean_input.lower()
    for malay_term, eng_term in sorted(
        MALAY_TO_ENGLISH_VOCAB.items(), key=lambda item: -len(item[0])
    ):
        pattern = r"\b" + re.escape(malay_term) + r"\b"
        translated = re.sub(pattern, eng_term, translated)

    translated = _deduplicate_consecutive_tokens(re.sub(r"\s+", " ", translated).strip())
    return translated, True, "dictionary"
