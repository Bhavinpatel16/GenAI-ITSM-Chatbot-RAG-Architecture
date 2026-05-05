# feedback.py – Log user feedback for continuous improvement

import os
import csv
from datetime import datetime
from config import FEEDBACK_LOG, DATA_DIR


def save_feedback(query: str, answer: str, rating: int, comment: str = "") -> None:
    """
    Persist user feedback to CSV.
    rating: 1 = thumbs up / positive, 0 = thumbs down / negative
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    file_exists = os.path.exists(FEEDBACK_LOG)
    with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "query", "answer", "rating", "comment"]
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "query":     query[:500],   # truncate for storage
            "answer":    answer[:1000],
            "rating":    rating,
            "comment":   comment,
        })


def load_feedback_stats() -> dict:
    """Return summary stats from feedback log."""
    if not os.path.exists(FEEDBACK_LOG):
        return {"total": 0, "avg_rating": 0.0, "thumbs_up": 0, "thumbs_down": 0}
    import pandas as pd
    df = pd.read_csv(FEEDBACK_LOG)
    total = len(df)
    avg   = round(df["rating"].mean(), 2) if total else 0.0
    up    = int((df["rating"] == 1).sum())
    down  = int((df["rating"] == 0).sum())
    return {"total": total, "avg_rating": avg, "thumbs_up": up, "thumbs_down": down}
