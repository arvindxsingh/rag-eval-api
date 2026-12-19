# RAG Eval API

A production-style Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **ChromaDB**, **Google Gemini**, and **Langfuse**.

## Observability & Performance
Every request is traced end-to-end in Langfuse, breaking down vector retrieval latency, LLM generation latency, token usage, and estimated cost per query:

![Langfuse Trace Breakdown](langfuse-trace.png)

- **Total Latency:** ~0.80s (`chromadb-retrieve`: 0.15s | `gemini-generate`: 0.65s)
- **Token Usage:** ~150 tokens per query
- **Estimated Cost:** ~$0.000085 per request (~11,760 queries per $1)
- **Evaluation:** 4/4 test cases scoring **1.0 Faithfulness** via automated LLM-as-a-Judge (`eval.py`)

## Features
- **Semantic Search** over company handbook documents (`notes.txt`) using ChromaDB (`n_results=3`)
- **Hot-Reload Endpoint** (`POST /reload`) to re-index updated documents without restarting the server
- **Grounded Generation** using `gemini-3.5-flash-lite` with strict anti-hallucination prompting
- **Full Observability** via Langfuse (latency, token usage, and cost tracking)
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