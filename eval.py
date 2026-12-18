import os
import json
import urllib.request
import urllib.parse
from dotenv import load_dotenv
from google import genai
from langfuse import get_client

load_dotenv()
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
langfuse = get_client()

API_URL = "http://127.0.0.1:8000/ask"

# 4 test questions covering different policies + 1 out-of-scope trap
TEST_QUESTIONS = [
    "How much money do I get for courses and books?",
    "If I pay for a full year, do I save anything?",
    "What happens if my webhook fails?",
    "What is the salary of a software engineer?"
]

def ask_api(question: str):
    url = f"{API_URL}?question={urllib.parse.quote(question)}"
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read().decode("utf-8"))

def judge_faithfulness(question: str, sources: list, answer: str) -> tuple[float, str]:
    context = "\n".join(sources)
    prompt = f"""You are a strict RAG evaluator.
Check if the Answer is strictly supported by the Context (or properly states that the info is missing).
Respond in valid JSON only with two keys:
- "score": 1.0 if faithful/no hallucination, 0.0 if it made something up.
- "reason": one short sentence explaining why.

Context:
{context}

Question: {question}
Answer: {answer}"""

    res = ai_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    text = res.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
        return float(data["score"]), str(data["reason"])
    except Exception:
        return 0.0, f"Could not parse judge output: {text}"

def run_eval():
    print("Running RAG Faithfulness Evaluation...\n")
    for q in TEST_QUESTIONS:
        result = ask_api(q)
        score, reason = judge_faithfulness(q, result["sources_used"], result["answer"])
        print(f"Q: {q}")
        print(f"  Answer: {result['answer'].strip()}")
        print(f"  Faithfulness Score: {score} | Reason: {reason}\n")

    print("Evaluation complete!")

if __name__ == "__main__":
    run_eval()
    