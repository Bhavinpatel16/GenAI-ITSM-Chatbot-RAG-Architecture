# embeddings.py – Build vector embeddings and FAISS index from ITSM ticket data

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from load_data import load_solutions
from config import EMBEDDING_MODEL, FAISS_INDEX, PICKLE_PATH, DATA_DIR


def build_index(csv_path: str = None, force_rebuild: bool = False) -> None:
    if not force_rebuild and os.path.exists(FAISS_INDEX) and os.path.exists(PICKLE_PATH):
        print("[INFO] FAISS index already exists. Skipping rebuild.")
        print("[INFO] Run with force_rebuild=True to regenerate.")
        return

    os.makedirs(DATA_DIR, exist_ok=True)

    kwargs = {"csv_path": csv_path} if csv_path else {}
    df = load_solutions(**kwargs)

    print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"[INFO] Encoding {len(df)} records...")
    embeddings = model.encode(
        df["combined_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    if len(df) >= 1000:
        nlist     = min(100, len(df) // 10)
        quantizer = faiss.IndexFlatIP(dimension)
        index     = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.nprobe = 10
    else:
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    print(f"[INFO] FAISS index built — {index.ntotal} vectors stored")

    faiss.write_index(index, FAISS_INDEX)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump(df, f)

    print(f"[SUCCESS] Index saved → {FAISS_INDEX}")
    print(f"[SUCCESS] Data saved  → {PICKLE_PATH}")


if __name__ == "__main__":
    build_index(force_rebuild=True)
