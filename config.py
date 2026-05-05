# config.py – Central configuration for ITSM RAG Chatbot

import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR        = "data"
CSV_PATH        = os.path.join(DATA_DIR, "solutions.csv")
FAISS_INDEX     = os.path.join(DATA_DIR, "faiss_index.index")
PICKLE_PATH     = os.path.join(DATA_DIR, "solutions.pkl")
FEEDBACK_LOG    = os.path.join(DATA_DIR, "feedback_log.csv")
TICKETS_FILE    = os.path.join(DATA_DIR, "tickets.csv")

# ── Embedding Model ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ── FAISS Retrieval ────────────────────────────────────────────────────────────
TOP_K                = 5
SIMILARITY_THRESHOLD = 1.5

# ── HuggingFace (optional LLM) ─────────────────────────────────────────────────
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
