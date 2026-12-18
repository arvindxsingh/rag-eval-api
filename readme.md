# RAG Eval API

A production-style Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **ChromaDB**, **Google Gemini**, and **Langfuse**.

## Features
- **Semantic Search** over company handbook documents (`notes.txt`) using ChromaDB
- **Hot-Reload Endpoint** (`POST /reload`) to re-index updated documents without restarting the server
- **Grounded Generation** using `gemini-3.5-flash-lite` with strict anti-hallucination prompting
- **Full Observability** via Langfuse (latency breakdown, retrieval vs. LLM timing, token usage, estimated cost)
- **Automated Evaluation** (`eval.py`) using LLM-as-a-Judge to score faithfulness

## Quick Start
1. Create a `.env` file with:
   - `GEMINI_API_KEY`
   - `LANGFUSE_SECRET_KEY`
   - `LANGFUSE_PUBLIC_KEY`
   - `LANGFUSE_BASE_URL`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the server: `uvicorn main:app --reload`
4. Open `http://127.0.0.1:8000/docs`
5. Run evals: `python eval.py`