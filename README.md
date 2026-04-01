## Sports Dynasties Semantic Search App

This project is a small full‑stack app that lets you:

- **Search in natural language** for famous sports dynasties.
- **Filter results** by year range, sport, and team/individual.
- **Explore enriched details** about each dynasty fetched from online sources.

The backend is written in **Python** (FastAPI), and the frontend uses **React** (Vite + TypeScript).

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm or yarn

### Backend setup

1. Create and activate a virtual environment (recommended):

```bash
cd "sports dynasties database"
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
```

2. Install dependencies:

```bash
pip install -r backend/requirements.txt
```

3. Set your Claude API key (optional but recommended for embeddings):

```bash
export ANTHROPIC_API_KEY="your_key_here"
```

4. Run the backend:

```bash
uvicorn backend.main:app --reload
```

By default the API will be available at `http://127.0.0.1:8000`.

### Frontend setup

1. Install dependencies:

```bash
cd frontend
npm install
```

2. Run the dev server:

```bash
npm run dev
```

The app will be available at the URL that Vite prints (usually `http://127.0.0.1:5173`).

### High‑level architecture

- **Data source**: `dynasties database.xls` in the project root.
- **Backend**:
  - Loads and normalizes dynasty rows from the spreadsheet.
  - Optionally enriches each dynasty with additional context from the web (e.g. Wikipedia summaries).
  - Computes sentence embeddings for all dynasties and keeps them in memory.
  - Exposes REST endpoints for:
    - Listing available filter values.
    - Semantic search over dynasties (natural language query + filters).
- **Frontend**:
  - Search bar for natural‑language queries.
  - Filter controls (sport, era/year range, team vs. individual, etc.).
  - Result cards showing dynasty information and enriched summaries.

### Using Claude for embeddings

The backend is designed so that the embedding function is pluggable:

- By default, it will use a **local embedding model** (e.g. `sentence-transformers`) if configured.
- You can also configure it to use **Claude** via the Anthropic Python SDK by setting:
  - `ANTHROPIC_API_KEY` – your Claude API key.
  - `CLAUDE_EMBEDDING_MODEL` – the embedding model name you want to use.

The concrete wiring lives in `backend/embeddings.py`. Once you are ready, I can help you plug in your exact Claude model name and verify one end‑to‑end request.

