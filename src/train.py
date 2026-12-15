# src/train.py
"""Training script for Feature Fusion (TF-IDF + OneHotEncoder) item profile artifacts."""

from __future__ import annotations

import os
import sys

import joblib
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_cleaning import (
    CATEGORICAL_COLUMNS,
    build_exercise_text,
    get_project_root,
    get_text_processors,
    load_and_clean_data,
)

EXPECTED_ARTIFACTS = (
    "tfidf_vectorizer.pkl",
    "ohe_encoder.pkl",
    "item_profile_matrix.pkl",
    "preprocessed_df.pkl",
)
DEPRECATED_ARTIFACTS = ("tfidf_matrix.pkl",)


def train_and_save(
    dataset_path: str = "data/workout_dataset.csv",
    output_dir: str = "models",
) -> dict[str, object]:
    """Builds and persists the TF-IDF + One-Hot fused Item Profile Matrix and metadata."""
    resolved_output_dir = (
        output_dir
        if os.path.isabs(output_dir)
        else os.path.join(get_project_root(), output_dir)
    )
    os.makedirs(resolved_output_dir, exist_ok=True)

    print("Loading and preprocessing dataset...")
    lemmatizer, stop_words = get_text_processors()
    raw_df = load_and_clean_data(dataset_path)
    df = build_exercise_text(raw_df, lemmatizer=lemmatizer, stop_words=stop_words)

    print("Building TF-IDF Vector Space for exercise_text...")
    tfidf_vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf_vectorizer.fit_transform(df["exercise_text"])

    print("Building One-Hot Encoding for categorical attributes...")
    ohe_encoder = OneHotEncoder(handle_unknown="ignore")
    ohe_matrix = ohe_encoder.fit_transform(df[list(CATEGORICAL_COLUMNS)])

    print("Fusing TF-IDF and One-Hot matrices into Item Profile Matrix...")
    item_profile_matrix = hstack([tfidf_matrix, ohe_matrix]).tocsr()
    print(
        f"Item Profile Matrix shape: {item_profile_matrix.shape} "
        f"(TF-IDF: {tfidf_matrix.shape[1]}, OHE: {ohe_matrix.shape[1]})"
    )

    print(f"Saving artifacts to '{resolved_output_dir}'...")
    joblib.dump(tfidf_vectorizer, os.path.join(resolved_output_dir, "tfidf_vectorizer.pkl"))
    joblib.dump(ohe_encoder, os.path.join(resolved_output_dir, "ohe_encoder.pkl"))
    joblib.dump(item_profile_matrix, os.path.join(resolved_output_dir, "item_profile_matrix.pkl"))
    joblib.dump(df, os.path.join(resolved_output_dir, "preprocessed_df.pkl"))

    for stale_name in DEPRECATED_ARTIFACTS:
        stale_path = os.path.join(resolved_output_dir, stale_name)
        if os.path.exists(stale_path):
            os.remove(stale_path)
            print(f"Removed unused legacy artifact: {stale_name}")

    print("Training complete! All active artifacts saved successfully.")
    return {
        "rows": len(df),
        "tfidf_features": tfidf_matrix.shape[1],
        "ohe_features": ohe_matrix.shape[1],
        "fused_shape": item_profile_matrix.shape,
        "output_dir": resolved_output_dir,
        "artifacts": list(EXPECTED_ARTIFACTS),
    }


if __name__ == "__main__":
    train_and_save()
