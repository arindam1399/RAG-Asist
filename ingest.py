# ingest.py
import os
import glob
from pypdf import PdfReader     # pip install pypdf (or PyPDF2)
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

EMBED_MODEL = "all-MiniLM-L6-v2"
DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "knowledge_base"

def load_texts_from_folder(folder=DOCS_DIR):
    texts = []
    ids = []
    for path in glob.glob(os.path.join(folder, "*")):
        name = os.path.basename(path)
        if path.lower().endswith((".txt", ".md")):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            texts.append(text)
            ids.append(name)
        elif path.lower().endswith(".pdf"):
            reader = PdfReader(path)
            text = ""
            for page in reader.pages:
                pg = page.extract_text()
                if pg:
                    text += pg + "\n"
            texts.append(text)
            ids.append(name)
    return texts, ids

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    if len(words) <= chunk_size:
        return [text]
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def main():
    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.Client(Settings(persist_directory=CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    texts, ids = load_texts_from_folder()
    all_docs = []
    all_ids = []
    metadatas = []

    for doc_text, doc_id in zip(texts, ids):
        chunks = chunk_text(doc_text)
        for i, chunk in enumerate(chunks):
            uid = f"{doc_id}__{i}"
            all_docs.append(chunk)
            all_ids.append(uid)
            metadatas.append({"source": doc_id})

    if not all_docs:
        print("No documents found in ./docs — add txt/pdf/md and re-run.")
        return

    embeddings = model.encode(all_docs).tolist()
    collection.add(documents=all_docs, ids=all_ids, embeddings=embeddings, metadatas=metadatas)
    print(f"Indexed {len(all_docs)} document chunks into ChromaDB at '{CHROMA_DIR}'.")

if __name__ == "__main__":
    main()
