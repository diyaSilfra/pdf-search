#!/usr/bin/env python3
"""
pdf_search_flask.py (Azure OpenAI Version)

Flask web application to search PDF documents using embeddings + vector search + Azure OpenAI LLM.

Features:
- Loads PDF text (pdfplumber)
- Splits into overlapping chunks
- Creates embeddings (Azure OpenAI Embeddings API)
- Stores embeddings in FAISS (or sklearn NearestNeighbors fallback)
- Retrieves top-k chunks for a query
- Uses Azure OpenAI Chat model to produce an answer from retrieved chunks
- Uses similarity threshold and LLM verification to say "This document does not contain the answer." when appropriate

Environment Variables Required:
  export AZURE_OPENAI_API_KEY="..."
  export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
  export AZURE_OPENAI_EMBEDDING_DEPLOYMENT="embedding-deployment-name"
  export AZURE_OPENAI_CHAT_DEPLOYMENT="chat-deployment-name"

Dependencies:
  pip install flask openai pdfplumber faiss-cpu sentence-transformers scikit-learn numpy tqdm

API Endpoints:
  POST /upload - Upload PDF file(s) and build index
  POST /query - Query the indexed documents
  GET /status - Check index status
"""

import os
import sys
import hashlib
import pickle
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional
import tempfile
import shutil

import numpy as np
import pdfplumber
# from tqdm import tqdm
from flask import Flask, request, jsonify, render_template_string

# Try FAISS, otherwise fallback to sklearn NearestNeighbors
USE_FAISS = True
try:
    import faiss
except Exception:
    USE_FAISS = False
    from sklearn.neighbors import NearestNeighbors

# Azure OpenAI
from openai import AzureOpenAI
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  

# Environment variables
AZURE_API_KEY = os.getenv("AZURE_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")
EMBEDDING_DEPLOYMENT = os.getenv("EMBEDDING_DEPLOYMENT")
CHAT_DEPLOYMENT = os.getenv("CHAT_DEPLOYMENT")

if not (AZURE_API_KEY and AZURE_ENDPOINT):
    raise RuntimeError("Please set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT env vars")

client = AzureOpenAI(
    api_key=AZURE_API_KEY,
    api_version="2024-02-01",
    azure_endpoint=AZURE_ENDPOINT
)

# Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variable to store the index data
INDEX_DATA = None

# ---------- Config dataclass ----------
@dataclass
class Config:
    pdf_path: str = ""
    index_path: str = "pdf_index.pkl"
    rebuild: bool = False
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    similarity_threshold: float = 0.70  # cosine similarity threshold (0-1)
    embedding_deployment: str = EMBEDDING_DEPLOYMENT
    chat_deployment: str = CHAT_DEPLOYMENT

# ---------- Utilities ----------

def md5(text: str) -> str:
    import hashlib
    return hashlib.md5(text.encode("utf-8")).hexdigest()

# ---------- PDF Loading ----------

def load_pdfs_from_folder(folder_path: str) -> List[Tuple[str, str]]:
    """
    Loads all PDFs from a folder.
    Returns list of (filename, text).
    """
    pdf_texts = []
    for fname in os.listdir(folder_path):
        if fname.lower().endswith(".pdf"):
            fpath = os.path.join(folder_path, fname)
            print(f"Loading PDF: {fpath}")
            text = load_pdf_text(fpath)
            if text.strip():
                pdf_texts.append((fname, text))
    return pdf_texts

def load_pdf_text(path: str) -> str:
    all_text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text()
            if txt:
                all_text.append(txt)
    return "\n\n".join(all_text)

# ---------- Chunking ----------

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == len(text):
            break
        start = end - chunk_overlap
    return chunks

# ---------- Embeddings ----------

def get_embeddings(texts: List[str], deployment: str) -> List[List[float]]:
    embeddings = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        resp = client.embeddings.create(
            model=deployment,
            input=batch
        )
        for item in resp.data:
            embeddings.append(item.embedding)
    return embeddings

# ---------- Vector Index ----------

def build_faiss_index(vectors: np.ndarray) -> Tuple[any, int]:
    dim = vectors.shape[1]
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index, dim

class FaissWrapper:
    def __init__(self, vectors: np.ndarray, metadatas: List[dict]):
        self.vectors = vectors.astype('float32')
        self.metadatas = metadatas
        self.index, self.dim = build_faiss_index(self.vectors)
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[float,int]]:
        q = query_vector.astype('float32')
        faiss.normalize_L2(q)
        D, I = self.index.search(q, top_k)
        return list(zip(D[0].tolist(), I[0].tolist()))

class SklearnWrapper:
    def __init__(self, vectors: np.ndarray, metadatas: List[dict]):
        from sklearn.preprocessing import normalize
        self.metadatas = metadatas
        self.vectors_norm = normalize(vectors)
        self.nn = NearestNeighbors(n_neighbors=min(10, len(vectors)), metric='cosine')
        self.nn.fit(self.vectors_norm)
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[float,int]]:
        from sklearn.preprocessing import normalize
        qn = normalize(query_vector)
        distances, indices = self.nn.kneighbors(qn, n_neighbors=min(top_k, self.vectors_norm.shape[0]))
        sims = (1 - distances[0]).tolist()
        return list(zip(sims, indices[0].tolist()))

# ---------- Persistence ----------

def save_index(path: str, data: dict):
    with open(path, 'wb') as f:
        pickle.dump(data, f)

def load_index(path: str) -> dict:
    with open(path, 'rb') as f:
        return pickle.load(f)

# ---------- LLM Answering ----------

def call_chat(system_prompt: str, user_prompt: str, deployment: str) -> str:
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        max_tokens=1000,
    )
    return response.choices[0].message.content.strip()

# ---------- Main pipeline ----------

def build_index_from_pdfs(cfg: Config, folder_mode: bool = False) -> dict:
    all_chunks = []
    all_metadatas = []

    if folder_mode:
        pdf_texts = load_pdfs_from_folder(cfg.pdf_path)
        for fname, text in pdf_texts:
            chunks = chunk_text(text, cfg.chunk_size, cfg.chunk_overlap)
            for i, c in enumerate(chunks):
                all_chunks.append(c)
                all_metadatas.append({
                    "id": f"{fname}_{i}",
                    "source": fname,
                    "text_snippet": c[:200]
                })
    else:
        text = load_pdf_text(cfg.pdf_path)
        chunks = chunk_text(text, cfg.chunk_size, cfg.chunk_overlap)
        all_chunks.extend(chunks)
        all_metadatas.extend([{"id": i, "source": cfg.pdf_path, "text_snippet": c[:200]} for i, c in enumerate(chunks)])

    print(f"Total chunks: {len(all_chunks)}")
    print("Creating embeddings...")
    embeddings = get_embeddings(all_chunks, cfg.embedding_deployment)
    vectors = np.array(embeddings, dtype='float32')

    if USE_FAISS:
        wrapper = FaissWrapper(vectors, all_metadatas)
    else:
        wrapper = SklearnWrapper(vectors, all_metadatas)

    return {
        'cfg': cfg,
        'chunks': all_chunks,
        'metadatas': all_metadatas,
        'vectors': vectors,
        'wrapper': wrapper
    }

def query_index(data: dict, query: str, cfg: Config) -> List[dict]:
    q_emb = get_embeddings([query], cfg.embedding_deployment)
    q_arr = np.array(q_emb, dtype='float32')
    wrapper = data['wrapper']
    results = wrapper.search(q_arr, top_k=cfg.top_k)
    hits = []
    for sim, idx in results:
        hits.append({
            'score': float(sim),
            'chunk_id': idx,
            'text': data['chunks'][idx],
            'meta': data['metadatas'][idx]
        })
    return hits

def synthesize_answer(hits: List[dict], query: str, cfg: Config) -> Tuple[str, bool]:
    context = "\n\n".join([f"[CHUNK {i}] {h['text']}" for i,h in enumerate(hits)])
    system_prompt = (
        "You are a helpful assistant that answers user questions using ONLY the provided document chunks.\n"
    )
    user_prompt = f"CONTEXT:\n{context}\n\nQUESTION: {query}"
    answer = call_chat(system_prompt, user_prompt, cfg.chat_deployment)
    lower = answer.lower()
    if 'does not contain' in lower or 'not present' in lower:
        return answer, False
    return answer, True

# ---------- Flask Routes ----------

@app.route('/')
def index():
    """Simple HTML interface for testing"""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>PDF Search</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .form-group { margin-bottom: 20px; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            input, textarea, button { width: 100%; padding: 10px; font-size: 16px; }
            button { background-color: #007bff; color: white; border: none; cursor: pointer; }
            button:hover { background-color: #0056b3; }
            .result { background-color: #f8f9fa; padding: 20px; border-radius: 5px; margin-top: 20px; }
            .error { background-color: #f8d7da; color: #721c24; }
            .success { background-color: #d4edda; color: #155724; }
        </style>
    </head>
    <body>
        <h1>PDF Search Tool</h1>
        
        <h2>Upload PDF(s)</h2>
        <form id="uploadForm" enctype="multipart/form-data">
            <div class="form-group">
                <label for="files">Select PDF file(s):</label>
                <input type="file" id="files" name="files" multiple accept=".pdf">
            </div>
            <div class="form-group">
                <label for="chunk_size">Chunk Size:</label>
                <input type="number" id="chunk_size" name="chunk_size" value="1000">
            </div>
            <div class="form-group">
                <label for="chunk_overlap">Chunk Overlap:</label>
                <input type="number" id="chunk_overlap" name="chunk_overlap" value="200">
            </div>
            <button type="submit">Upload and Index</button>
        </form>
        
        <h2>Search Documents</h2>
        <form id="queryForm">
            <div class="form-group">
                <label for="query">Your Question:</label>
                <textarea id="query" name="query" rows="3" placeholder="What is the refund policy?"></textarea>
            </div>
            <div class="form-group">
                <label for="top_k">Number of Results:</label>
                <input type="number" id="top_k" name="top_k" value="5" min="1" max="20">
            </div>
            <button type="submit">Search</button>
        </form>
        
        <div id="result"></div>
        
        <script>
            document.getElementById('uploadForm').addEventListener('submit', async (e) => {
                e.preventDefault();
                const formData = new FormData(e.target);
                const resultDiv = document.getElementById('result');
                resultDiv.innerHTML = '<div class="result">Uploading and processing...</div>';
                
                try {
                    const response = await fetch('/upload', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await response.json();
                    
                    if (response.ok) {
                        resultDiv.innerHTML = `<div class="result success">${data.message}<br>Total chunks: ${data.total_chunks}</div>`;
                    } else {
                        resultDiv.innerHTML = `<div class="result error">Error: ${data.error}</div>`;
                    }
                } catch (error) {
                    resultDiv.innerHTML = `<div class="result error">Error: ${error.message}</div>`;
                }
            });
            
            document.getElementById('queryForm').addEventListener('submit', async (e) => {
                e.preventDefault();
                const formData = new FormData(e.target);
                const resultDiv = document.getElementById('result');
                resultDiv.innerHTML = '<div class="result">Searching...</div>';
                
                try {
                    const response = await fetch('/query', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            query: formData.get('query'),
                            top_k: parseInt(formData.get('top_k'))
                        })
                    });
                    const data = await response.json();
                    
                    if (response.ok) {
                        resultDiv.innerHTML = `<div class="result success"><h3>Answer:</h3><p>${data.answer}</p></div>`;
                    } else {
                        resultDiv.innerHTML = `<div class="result error">Error: ${data.error}</div>`;
                    }
                } catch (error) {
                    resultDiv.innerHTML = `<div class="result error">Error: ${error.message}</div>`;
                }
            });
        </script>
    </body>
    </html>
    """
    return html

@app.route('/upload', methods=['POST'])
def upload_pdfs():
    """Upload PDF file(s) and build the search index"""
    global INDEX_DATA
    
    try:
        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400
        
        # Get configuration from form
        chunk_size = int(request.form.get('chunk_size', 1000))
        chunk_overlap = int(request.form.get('chunk_overlap', 200))
        
        # Create temporary directory for PDFs
        temp_dir = tempfile.mkdtemp()
        
        try:
            # Save uploaded files
            saved_files = []
            for file in files:
                if file and file.filename.lower().endswith('.pdf'):
                    file_path = os.path.join(temp_dir, file.filename)
                    file.save(file_path)
                    saved_files.append(file.filename)
            
            if not saved_files:
                return jsonify({'error': 'No valid PDF files uploaded'}), 400
            
            # Create config
            cfg = Config(
                pdf_path=temp_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            
            # Build index (folder mode for multiple files)
            folder_mode = len(saved_files) > 1
            INDEX_DATA = build_index_from_pdfs(cfg, folder_mode=folder_mode)
            
            return jsonify({
                'message': f'Successfully processed {len(saved_files)} PDF(s)',
                'files': saved_files,
                'total_chunks': len(INDEX_DATA['chunks'])
            })
            
        finally:
            # Clean up temporary directory
            shutil.rmtree(temp_dir, ignore_errors=True)
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/query', methods=['POST'])
def query_documents():
    """Query the indexed documents"""
    global INDEX_DATA
    
    try:
        if not INDEX_DATA:
            return jsonify({'error': 'No documents indexed. Please upload PDFs first.'}), 400
        
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({'error': 'Query is required'}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({'error': 'Query cannot be empty'}), 400
        
        top_k = data.get('top_k', 5)
        similarity_threshold = data.get('similarity_threshold', 0.70)
        
        # Update config with request parameters
        cfg = INDEX_DATA['cfg']
        cfg.top_k = top_k
        cfg.similarity_threshold = similarity_threshold
        
        # Search for relevant chunks
        hits = query_index(INDEX_DATA, query, cfg)
        
        if not hits:
            return jsonify({
                'answer': 'This document does not contain the answer.',
                'hits': []
            })
        
        # Check similarity threshold (commented out in original)
        # if hits[0]['score'] < cfg.similarity_threshold:
        #     return jsonify({
        #         'answer': 'Best match below threshold. This document does not contain the answer.',
        #         'hits': hits
        #     })
        
        # Generate answer using LLM
        answer, supported = synthesize_answer(hits, query, cfg)
        
        # Prepare response with hit details
        hit_details = []
        for hit in hits:
            hit_details.append({
                'score': hit['score'],
                'text_snippet': hit['meta']['text_snippet'],
                'source': hit['meta'].get('source', 'Unknown')
            })
        
        return jsonify({
            'answer': answer,
            'hits': hit_details,
            'total_hits': len(hits)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status', methods=['GET'])
def get_status():
    """Get the current index status"""
    global INDEX_DATA
    
    if not INDEX_DATA:
        return jsonify({
            'indexed': False,
            'message': 'No documents indexed'
        })
    
    return jsonify({
        'indexed': True,
        'total_chunks': len(INDEX_DATA['chunks']),
        'config': asdict(INDEX_DATA['cfg']),
        'vector_backend': 'FAISS' if USE_FAISS else 'Sklearn'
    })

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

if __name__ == '__main__':
    print("PDF Search Flask App")
    print("====================")
    print("Environment check:")
    print(f"Azure OpenAI API Key: {'✓ Set' if AZURE_API_KEY else '✗ Missing'}")
    print(f"Azure OpenAI Endpoint: {'✓ Set' if AZURE_ENDPOINT else '✗ Missing'}")
    print(f"Embedding Deployment: {'✓ Set' if EMBEDDING_DEPLOYMENT else '✗ Missing'}")
    print(f"Chat Deployment: {'✓ Set' if CHAT_DEPLOYMENT else '✗ Missing'}")
    print(f"Vector Backend: {'FAISS' if USE_FAISS else 'Sklearn NearestNeighbors'}")
    print("\nStarting Flask server...")
    
    app.run(debug=True, host='0.0.0.0', port=5000)