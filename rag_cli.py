#!/usr/bin/env python3

"""

rag_cli.py - Improved Document Search & QnA with OpenAI
 
Features:

- Load multiple PDFs from folder

- Chunk + embed with text-embedding-large-3

- Store in FAISS

- Retrieve with top-k similarity + reranking

- Ask GPT-4o for contextual + reasoning-based answers

"""
 
import os

import sys

import faiss

import pdfplumber

import openai

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from openai import OpenAI

from typing import List
 
client = OpenAI()
 
# ---------- CONFIG ----------

EMBED_MODEL = "text-embedding-large-3"

LLM_MODEL = "gpt-4o"

CHUNK_SIZE = 800

CHUNK_OVERLAP = 150

TOP_K = 5
 
# ---------- UTILS ----------

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:

    """Split text into overlapping chunks."""

    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size - overlap):

        chunk = " ".join(words[i:i+chunk_size])

        chunks.append(chunk)

    return chunks
 
def embed_texts(texts: List[str]) -> np.ndarray:

    """Get embeddings for list of texts."""

    response = client.embeddings.create(model=EMBED_MODEL, input=texts)

    return np.array([d.embedding for d in response.data], dtype="float32")
 
def load_pdfs(folder: str) -> List[str]:

    """Extract text from all PDFs in a folder."""

    docs = []

    for fname in os.listdir(folder):

        if fname.lower().endswith(".pdf"):

            with pdfplumber.open(os.path.join(folder, fname)) as pdf:

                text = "\n".join(page.extract_text() or "" for page in pdf.pages)

                docs.append(text)

    return docs
 
def hybrid_search(query: str, texts: List[str], embeddings: np.ndarray, index, top_k: int):

    """Hybrid retrieval: embedding + keyword (TF-IDF)."""

    # Embedding similarity

    q_emb = embed_texts([query])

    D, I = index.search(q_emb, top_k*2)  # get more, rerank later

    emb_results = [texts[i] for i in I[0]]
 
    # Keyword (TF-IDF) similarity

    vectorizer = TfidfVectorizer(stop_words="english")

    tfidf = vectorizer.fit_transform(texts)

    q_vec = vectorizer.transform([query])

    scores = (tfidf * q_vec.T).toarray().ravel()

    kw_results = [texts[i] for i in np.argsort(scores)[::-1][:top_k]]
 
    # Merge + dedup

    results = list(dict.fromkeys(emb_results + kw_results))

    return results[:top_k]
 
# ---------- MAIN ----------

def main(folder: str):

    print(f"Loading PDFs from {folder}...")

    raw_texts = load_pdfs(folder)
 
    # Chunk docs

    chunks = []

    for doc in raw_texts:

        chunks.extend(chunk_text(doc, CHUNK_SIZE, CHUNK_OVERLAP))
 
    # Build FAISS index

    print("Building embeddings index...")

    embeddings = embed_texts(chunks)

    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)

    index.add(embeddings)
 
    # QnA loop

    print("Ready. Ask me questions (type 'exit' to quit).")

    while True:

        q = input("\n❓ Question: ")

        if q.lower() in ["exit", "quit"]:

            break
 
        # Retrieve context

        retrieved = hybrid_search(q, chunks, embeddings, index, TOP_K)

        context = "\n\n".join(retrieved)
 
        # Ask GPT-4o

        prompt = f"""

You are a payroll tax expert. 

Use the provided context AND your own knowledge to answer clearly.
 
Context:

{context}
 
Question:

{q}
 
Answer:

"""

        response = client.chat.completions.create(

            model=LLM_MODEL,

            messages=[{"role": "system", "content": "You are a helpful assistant."},

                      {"role": "user", "content": prompt}],

            temperature=0.3

        )
 
        print("\n💡 Answer:\n" + response.choices[0].message.content.strip())
 
if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("Usage: python rag_cli.py <pdf_folder>")

        sys.exit(1)

    main(sys.argv[1])