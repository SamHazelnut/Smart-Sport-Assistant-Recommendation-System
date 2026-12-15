# src/data_preprocessing.py
"""Dataset inspection helper aligned with the shared data cleaning pipeline."""

from __future__ import annotations

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_cleaning import CATEGORICAL_COLUMNS, load_and_clean_data


def inspect_dataset(file_path: str = "data/workout_dataset.csv") -> None:
    """Prints shape, column types, category distributions, and sample rows."""
    df = load_and_clean_data(file_path)

    print("=== Dataset Summary ===")
    print(f"Total rows: {df.shape[0]}")
    print(f"Total columns: {df.shape[1]}")
    print("\n=== Column Names & Data Types ===")
    print(df.dtypes)

    print("\n=== Missing Values ===")
    print(df.isnull().sum())

    print("\n=== Category Counts ===")
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            print(f"{col}: {df[col].nunique()} unique values")

    print("\n=== First 3 Rows ===")
    print(df.head(3))


if __name__ == "__main__":
    inspect_dataset()
