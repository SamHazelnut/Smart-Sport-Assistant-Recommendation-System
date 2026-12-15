# src/data_cleaning.py
"""Shared text preprocessing and dataset cleaning utilities for training and inference."""

from __future__ import annotations

import os
import re
from typing import Iterable, Optional, Tuple

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

CATEGORICAL_COLUMNS: Tuple[str, ...] = ("Type", "BodyPart", "Equipment", "Level")
TEXT_COLUMNS: Tuple[str, ...] = ("Title", "Desc")

DEFAULT_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
        "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
        "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
        "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "no",
        "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
        "t", "can", "will", "just", "don", "should", "now",
    }
)


class FallbackLemmatizer:
    """Simple suffix-stripping lemmatizer used when NLTK WordNet is unavailable."""

    def lemmatize(self, word: str, pos: Optional[str] = None) -> str:
        if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            return word[:-1]
        return word


def get_project_root() -> str:
    """Returns the repository root directory."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def resolve_project_path(path: str) -> str:
    """Resolves a relative path against CWD first, then against the project root."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    candidate = os.path.join(get_project_root(), path)
    return candidate if os.path.exists(candidate) else path


def configure_nltk(project_root: Optional[str] = None) -> None:
    """Registers the project's local nltk_data directory ahead of global paths."""
    root = project_root or get_project_root()
    local_nltk = os.path.join(root, "nltk_data")
    if os.path.exists(local_nltk) and local_nltk not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk)


def get_text_processors(
    extra_stopwords: Optional[Iterable[str]] = None,
) -> Tuple[object, set[str]]:
    """Initializes lemmatizer and stopword set with safe offline fallbacks."""
    configure_nltk()

    try:
        lemmatizer: object = WordNetLemmatizer()
        lemmatizer.lemmatize("test")
    except Exception:
        lemmatizer = FallbackLemmatizer()

    try:
        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = set(DEFAULT_ENGLISH_STOPWORDS)

    if extra_stopwords:
        stop_words.update(extra_stopwords)

    return lemmatizer, stop_words


_DEFAULT_LEMMATIZER, _DEFAULT_STOP_WORDS = get_text_processors()


def clean_text(
    text: str,
    lemmatizer: Optional[object] = None,
    stop_words: Optional[set[str]] = None,
) -> str:
    """Normalizes text to lowercase alphanumeric tokens, removes stopwords, and lemmatizes."""
    if not isinstance(text, str):
        return ""
    active_lemmatizer = lemmatizer or _DEFAULT_LEMMATIZER
    active_stop_words = stop_words if stop_words is not None else _DEFAULT_STOP_WORDS

    normalized = re.sub(r"[^a-z0-9\s]", "", text.lower())
    tokens = normalized.split()
    cleaned = [
        active_lemmatizer.lemmatize(word)
        for word in tokens
        if word not in active_stop_words
    ]
    return " ".join(cleaned)


def load_and_clean_data(file_path: str) -> pd.DataFrame:
    """Loads the workout CSV dataset, drops incomplete records, and strips whitespace."""
    resolved_path = resolve_project_path(file_path)
    df = pd.read_csv(resolved_path)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df.dropna(subset=list(TEXT_COLUMNS)).reset_index(drop=True)

    for col in TEXT_COLUMNS + CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    return df


def build_exercise_text(
    df: pd.DataFrame,
    lemmatizer: Optional[object] = None,
    stop_words: Optional[set[str]] = None,
) -> pd.DataFrame:
    """Builds `exercise_text` from Title and Desc while keeping categorical columns separate."""
    processed = df.copy()
    processed["clean_title"] = processed["Title"].apply(
        lambda x: clean_text(x, lemmatizer=lemmatizer, stop_words=stop_words)
    )
    processed["clean_desc"] = processed["Desc"].apply(
        lambda x: clean_text(x, lemmatizer=lemmatizer, stop_words=stop_words)
    )
    processed["exercise_text"] = (
        processed["clean_title"] + " " + processed["clean_desc"]
    ).str.strip()
    return processed


if __name__ == "__main__":
    cleaned_df = build_exercise_text(load_and_clean_data("data/workout_dataset.csv"))
    print("=== Preprocessed Data Sample ===")
    print(cleaned_df[["Title", "Type", "BodyPart", "Equipment", "Level", "exercise_text"]].head(2))
    print(f"\nSuccessfully cleaned and prepared {len(cleaned_df)} workout entries.")
