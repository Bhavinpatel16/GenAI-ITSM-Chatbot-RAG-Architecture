# load_data.py – Data ingestion with validation, cleaning & preprocessing

import pandas as pd
import re
import os
from config import CSV_PATH


def load_solutions(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """
    Load and preprocess ITSM ticket CSV data.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"[ERROR] CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
    print(f"[INFO] Loaded {len(df)} raw records from {csv_path}")

    df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_")

    required = {"ISSUE_TYPE", "SOLUTION_TEXT"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"[ERROR] CSV is missing columns: {missing_cols}")

    before = len(df)
    df.dropna(subset=["ISSUE_TYPE", "SOLUTION_TEXT"], inplace=True)
    print(f"[INFO] Dropped {before - len(df)} rows with missing values")

    df["ISSUE_TYPE"]    = df["ISSUE_TYPE"].apply(_clean_text)
    df["SOLUTION_TEXT"] = df["SOLUTION_TEXT"].apply(_clean_text)

    before = len(df)
    df.drop_duplicates(subset=["ISSUE_TYPE", "SOLUTION_TEXT"], inplace=True)
    print(f"[INFO] Removed {before - len(df)} duplicate records")

    df["combined_text"] = df["ISSUE_TYPE"] + ". " + df["SOLUTION_TEXT"]
    df.reset_index(drop=True, inplace=True)
    print(f"[INFO] Final dataset: {len(df)} clean records ready for embedding")
    return df


def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,!?;:()\-]", "", text)
    return text
