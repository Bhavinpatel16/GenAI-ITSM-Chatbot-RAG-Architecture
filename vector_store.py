# vector_store.py – FAISS vector search with confidence scoring

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from config import FAISS_INDEX, PICKLE_PATH, EMBEDDING_MODEL, TOP_K


class VectorStore:
    """
    Manages FAISS vector index for semantic similarity search
    over ITSM historical incident data.
    """

    def __init__(self):
        print("[INFO] Loading FAISS index...")
        self.index = faiss.read_index(FAISS_INDEX)
        print("[INFO] Loading knowledge base data...")
        with open(PICKLE_PATH, "rb") as f:
            self.df = pickle.load(f)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"[INFO] VectorStore ready — {self.index.ntotal} incidents indexed")

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        """
        Encode query and perform similarity search.
        Returns ranked results with confidence scores.
        """
        vec = self.model.encode([query], normalize_embeddings=True)
        vec = np.array(vec, dtype="float32")
        distances, indices = self.index.search(vec, top_k)

        results = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:
                continue
            row = self.df.iloc[idx]
            confidence = round(float(dist) * 100, 1)
            results.append({
                "rank":             rank + 1,
                "issue":            row.get("ISSUE_TYPE", "N/A"),
                "solution":         row.get("SOLUTION_TEXT", "N/A"),
                "ticket_id":        row.get("TICKET_ID", f"TKT-{idx:04d}"),
                "category":         row.get("CATEGORY", "General"),
                "created_date":     row.get("CREATED_DATE", "N/A"),
                "score":            round(float(dist), 4),
                "confidence":       confidence,
                "confidence_label": _confidence_label(dist),
            })
        return results


def _confidence_label(score: float) -> str:
    if score >= 0.85:
        return "🟢 High"
    elif score >= 0.65:
        return "🟡 Medium"
    else:
        return "🔴 Low"
