import chromadb

# 1. Start a local in-memory ChromaDB database
client = chromadb.Client()
collection = client.create_collection(name="company_notes")

# 2. Read your notes.txt and split it into simple line chunks
with open("notes.txt", "r", encoding="utf-8") as f:
    chunks = [line.strip() for line in f if line.strip()]

# 3. Save the chunks into ChromaDB
collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

# 4. Ask a question and find the closest matching chunk
question = "How many days can I work from home?"
results = collection.query(query_texts=[question], n_results=1)

print("Question:", question)
print("Best matching chunk:", results["documents"][0][0])