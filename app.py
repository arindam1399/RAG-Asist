import os
import subprocess
import chainlit as cl
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from duckduckgo_search import DDGS

# -----------------------
# Config
# -----------------------
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "knowledge_base"
EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")  # fallback model
K = 3
MEMORY_LIMIT = 5  # keep last 5 user-assistant turns

# -----------------------
# Initialize
# -----------------------
embedder = SentenceTransformer(EMBED_MODEL)
client = chromadb.Client(Settings(persist_directory=CHROMA_DIR))
collection = client.get_or_create_collection(name=COLLECTION_NAME)

# Conversation memory
memory = []  # list of (role, text)


# -----------------------
# Retrieval from ChromaDB
# -----------------------
def retrieve_context(query, k=K):
    q_emb = embedder.encode([query]).tolist()
    res = collection.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )
    docs = res["documents"][0] if res and "documents" in res else []
    return docs


# -----------------------
# DuckDuckGo Search
# -----------------------
def web_search(query: str, max_results: int = 3):
    with DDGS() as ddgs:
        results = [r for r in ddgs.text(query, max_results=max_results)]
    return [f"{r['title']}: {r['body']} ({r['href']})" for r in results]


# -----------------------
# Heuristic: Does this query need web search?
# -----------------------
def needs_web(query: str) -> bool:
    keywords = ["latest", "today", "news", "update", "current", "2025", "release", "event"]
    return any(kw in query.lower() for kw in keywords)


# -----------------------
# Prompt builder
# -----------------------
def build_prompt(query, docs, web_results=None):
    context_parts = []

    # Memory context
    if memory:
        conv = "\n".join([f"{role}: {text}" for role, text in memory[-MEMORY_LIMIT:]])
        context_parts.append("[Conversation Memory]\n" + conv)

    # Knowledge Base
    if docs:
        context_parts.append("[Knowledge Base]\n" + "\n\n".join(docs))

    # Web Results
    if web_results:
        context_parts.append("[Web Results]\n" + "\n".join(web_results))

    context = "\n\n".join(context_parts)

    system = (
        "You are a helpful AI specialist. "
        "Use memory, knowledge base, and web results to answer. "
        "If the answer is not found, say 'I don’t know'.\n\n"
    )
    prompt = f"{system}Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    return prompt


# -----------------------
# Call Ollama
# -----------------------
def ask_ollama(prompt, model=OLLAMA_MODEL, timeout=60):
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode("utf-8"),
            capture_output=True,
            check=True,
            timeout=timeout
        )
        return result.stdout.decode("utf-8").strip()
    except subprocess.CalledProcessError as e:
        stderr = e.stderr.decode("utf-8") if e.stderr else str(e)
        return f"[Ollama error] {stderr}"
    except Exception as e:
        return f"[Ollama invocation failed] {str(e)}"


# -----------------------
# Chainlit Event
# -----------------------
@cl.on_message
async def main(msg: cl.Message):
    user_text = msg.content or ""

    # Step 1: Retrieve from ChromaDB
    docs = retrieve_context(user_text, k=K)

    # Step 2: Check web if needed
    web_results = None
    if needs_web(user_text) or not docs:
        web_results = web_search(user_text, max_results=3)

    # Step 3: Build final prompt
    prompt = build_prompt(user_text, docs, web_results)

    # Step 4: Ask Ollama
    reply = ask_ollama(prompt)

    # Step 5: Update memory
    memory.append(("User", user_text))
    memory.append(("Assistant", reply))

    # Step 6: Send back to Chainlit
    await cl.Message(content=reply).send()
