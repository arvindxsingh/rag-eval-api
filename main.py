import os
from fastapi import FastAPI
from dotenv import load_dotenv
from google import genai
from langfuse import get_client
import chromadb

load_dotenv()

ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
langfuse = get_client()

app = FastAPI(title="RAG Eval API")
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="company_notes")

def load_notes():
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    with open("notes.txt", "r", encoding="utf-8") as f:
        chunks = [line.strip() for line in f if line.strip()]

    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    return len(chunks)

load_notes()

@app.get("/")
def home():
    return {"status": "ok", "chunks_loaded": collection.count()}

@app.post("/reload")
def reload_notes():
    return {"status": "reloaded", "chunks_loaded": load_notes()}

@app.get("/ask")
def ask(question: str):
    with langfuse.start_as_current_observation(
        as_type="span",
        name="rag-ask-request",
        input={"question": question}
    ) as trace_span:

        # 1. Trace ChromaDB retrieval
        with langfuse.start_as_current_observation(
            as_type="span",
            name="chromadb-retrieve",
            input={"query": question}
        ) as retrieve_span:
            results = collection.query(query_texts=[question], n_results=3)
            sources = results["documents"][0]
            retrieve_span.update(output={"sources": sources})

        context = "\n".join(sources)
        prompt = f"""Answer the user's question using ONLY the context below.
If the answer is not in the context, say "I don't have enough information in the provided notes."

Context:
{context}

Question: {question}"""

        # 2. Trace Gemini LLM generation + token usage
        with langfuse.start_as_current_observation(
            as_type="generation",
            name="gemini-generate",
            model="gemini-3.5-flash-lite",
            input=prompt
        ) as gen_span:
            response = ai_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )
            usage = response.usage_metadata
            gen_span.update(
                output=response.text,
                usage_details={
                    "input": usage.prompt_token_count,
                    "output": usage.candidates_token_count,
                    "total": usage.total_token_count
                }
            )

        result = {
            "question": question,
            "answer": response.text,
            "sources_used": sources
        }
        trace_span.update(output=result)

    langfuse.flush()
    return result