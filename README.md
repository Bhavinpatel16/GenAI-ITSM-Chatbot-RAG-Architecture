# GenAI-ITSM-Chatbot-RAG-Architecture

## Overview

This repository contains an AI-powered IT Service Management (ITSM) chatbot built with a Retrieval-Augmented Generation (RAG) architecture and a Streamlit web interface.

The system uses:
- FAISS for semantic search over historical ITSM incident data.
- SentenceTransformers embeddings for vectorizing knowledge base records.
- A conversational controller that performs category-aware clarification, retrieval, and ticket escalation.
- A staff portal for ticket management and status tracking.

## Key Features

- **Conversational IT support**: User chat interface with multi-turn follow-up questions.
- **Semantic search**: Matches incoming issues with historical solutions using vector similarity.
- **Ticket creation**: Automatically opens tickets for unresolved issues and stores them in `data/tickets.csv`.
- **Staff portal**: Login-based view for support staff to review, update, and assign tickets.
- **Feedback capture**: Logs user ratings and comments for future improvement.
- **Sample data generator**: Creates synthetic ITSM incident history for demo and testing.

## Architecture

### Flow
1. User opens the Streamlit app (`app.py`).
2. The app validates that the FAISS vector index and knowledge base pickle exist.
3. User describes their IT issue.
4. The conversational engine classifies the issue category and asks clarification questions if needed.
5. The `VectorStore` performs a semantic search against the historical issue+solution corpus.
6. The chatbot formats and returns a suggested solution.
7. If the issue is unresolved or needs escalation, a ticket is created and stored.
8. Staff members can log in to view and manage tickets.

### Core components
- `app.py`: Main Streamlit app with user and staff UI.
- `rag_chatbot.py`: Conversation engine with gating stages and category-aware workflows.
- `vector_store.py`: FAISS-backed semantic search using SentenceTransformers.
- `embeddings.py`: Builds the vector index from the knowledge base.
- `generate_sample_data.py`: Generates synthetic historical ticket data.
- `tickets.py`: Ticket creation, loading, filtering, and updates.
- `auth.py`: Simple staff authentication and roles.
- `feedback.py`: Feedback logging for answer quality.
- `config.py`: Central configuration constants and file paths.

## Project Structure

- `app.py` — Streamlit frontend and app logic.
- `auth.py` — Staff authentication and display names.
- `config.py` — Constants for data files, model, and retrieval settings.
- `embeddings.py` — Build FAISS index and serialize data.
- `feedback.py` — Capture user feedback to CSV.
- `generate_sample_data.py` — Generate sample ITSM records.
- `load_data.py` — Load and normalize solution data.
- `rag_chatbot.py` — Conversational RAG engine.
- `tickets.py` — Ticket lifecycle management.
- `vector_store.py` — Vector similarity search interface.
- `data/` — Persistence folder for CSVs, FAISS index, and pickle store.

## Setup & Installation

1. Clone the repo.
2. Create a Python environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Generate sample data and build the FAISS index:

```bash
python generate_sample_data.py
python embeddings.py
```

5. Run the app:

```bash
streamlit run app.py
```

## Data Pipeline

1. `generate_sample_data.py` creates `data/solutions.csv` with historical incident records.
2. `load_data.py` reads and normalizes these records.
3. `embeddings.py` embeds each record and builds the FAISS index (`data/faiss_index.index`).
4. A pickle file (`data/solutions.pkl`) stores the dataset for fast retrieval.
5. `vector_store.py` loads the index and performs semantic searches during runtime.

## Usage

- Open the Streamlit app and use the chat interface to report IT issues.
- The assistant will ask follow-up questions based on issue category.
- If the solution is insufficient, it may create a ticket for staff review.
- Staff can log in using predefined credentials in `auth.py`.

### Default staff credentials

- `admin` / `admin123`
- `staff01` / `staff456`
- `staff02` / `staff789`
- `manager` / `manager999`

> Note: These credentials are hardcoded for demo purposes only. In production, use secure secrets storage.

## Notes

- The current vector search model is `all-MiniLM-L6-v2` from SentenceTransformers.
- The FAISS similarity threshold and top-K retrieval are configurable in `config.py`.
- Feedback events are stored in `data/feedback_log.csv`.
- Ticket state and history are stored in `data/tickets.csv`.

## Contributing

- Add new follow-up question flows in `rag_chatbot.py`.
- Add new sample issue templates in `generate_sample_data.py`.
- Improve ticket logic or staff UI in `tickets.py` and `app.py`.

## License

This repository is provided as a demonstration project.
