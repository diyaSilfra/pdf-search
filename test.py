#!/usr/bin/env python3
"""
pdf_search_flask.py (Azure OpenAI Version) - WITH DOWNLOAD FEATURE, LOGGING & REFRESH

Flask web application to search PDF documents using embeddings + vector search + Azure OpenAI LLM.

Features:
- Loads PDF text (pdfplumber)
- Splits into overlapping chunks
- Creates embeddings (Azure OpenAI Embeddings API)
- Stores embeddings in FAISS (or sklearn NearestNeighbors fallback)
- Retrieves top-k chunks for a query
- Uses Azure OpenAI Chat model to produce an answer from retrieved chunks
- Uses similarity threshold and LLM verification to say "This document does not contain the answer." when appropriate
- Download search results as formatted PDF report
- Comprehensive production logging
- Refresh button to clear index

Environment Variables Required:
  export AZURE_API_KEY="..."
  export AZURE_ENDPOINT="https://<your-resource>.openai.azure.com/"
  export EMBEDDING_DEPLOYMENT="embedding-deployment-name"
  export CHAT_DEPLOYMENT="chat-deployment-name"

Dependencies:
  pip install flask openai pdfplumber faiss-cpu sentence-transformers scikit-learn numpy tqdm reportlab

API Endpoints:
  POST /upload - Upload PDF file(s) and build index
  POST /query - Query the indexed documents
  POST /download_results - Download search results as PDF
  POST /refresh - Clear the current index
  GET /status - Check index status
"""

import os
import sys
import hashlib
import pickle
import logging
import logging.handlers
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict, Literal
import tempfile
import shutil
from datetime import datetime
import io
import traceback
from dotenv import load_dotenv
import numpy as np
import pdfplumber
# from tqdm import tqdm
from flask import Flask, request, jsonify, abort, send_file, render_template
import re
import pandas as pd

load_dotenv();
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

logger = logging.getLogger(__name__)

# PDF generation
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.colors import HexColor
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# ========== LOGGING CONFIGURATION ==========
def setup_logging():
    """Configure production-ready logging with rotation and proper formatting."""
    
    # Create logs directory if it doesn't exist
    log_dir = os.path.join(os.getcwd(), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Get the main application logger
    logger = logging.getLogger('pdf_search_app')
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # File handler with rotation (10MB files, keep 5 backups)
    file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, 'pdf_search_app.log'),
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)
    
    # Error file handler (only errors and above)
    error_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, 'pdf_search_errors.log'),
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=3,
        encoding='utf-8'
    )
    error_handler.setLevel(logging.ERROR)
    
    # Console handler for development
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(funcName)s() - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Apply formatters
    file_handler.setFormatter(detailed_formatter)
    error_handler.setFormatter(detailed_formatter)
    console_handler.setFormatter(simple_formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(error_handler)
    logger.addHandler(console_handler)
    
    # Prevent propagation to root logger to avoid duplicates
    logger.propagate = False
    
    return logger

# Initialize logging
logger = setup_logging()

# Flask request logging
class RequestFormatter(logging.Formatter):
    def format(self, record):
        if hasattr(record, 'remote_addr'):
            record.client_info = f"[{record.remote_addr}]"
        else:
            record.client_info = "[unknown]"
        return super().format(record)

# Setup Flask request logger
request_logger = logging.getLogger('flask_requests')
request_handler = logging.handlers.RotatingFileHandler(
    os.path.join('logs', 'requests.log'),
    maxBytes=5 * 1024 * 1024,  # 5MB
    backupCount=3
)
request_formatter = RequestFormatter(
    '%(asctime)s - %(client_info)s - %(method)s %(path)s - %(status_code)s - %(response_time)0.3fs',
    datefmt='%Y-%m-%d %H:%M:%S'
)
request_handler.setFormatter(request_formatter)
request_logger.addHandler(request_handler)
request_logger.setLevel(logging.INFO)
request_logger.propagate = False

# ========== ENVIRONMENT VARIABLES ==========
AZURE_API_KEY = os.getenv("AZURE_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")
EMBEDDING_DEPLOYMENT = os.getenv("EMBEDDING_DEPLOYMENT")
CHAT_DEPLOYMENT = os.getenv("CHAT_DEPLOYMENT")

if not (AZURE_API_KEY and AZURE_ENDPOINT):
    logger.warning("Azure OpenAI credentials not found in environment variables")

if AZURE_API_KEY and AZURE_ENDPOINT:
    try:
        client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            api_version="2024-02-01",
            azure_endpoint=AZURE_ENDPOINT
        )
        logger.info("Azure OpenAI client initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Azure OpenAI client: {e}")
        client = None
else:
    client = None

# Flask app
app = Flask(__name__, static_url_path='/pdf-search/static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['APPLICATION_ROOT'] = '/pdf-search'

# Add request logging middleware
@app.before_request
def log_request_info():
    request.start_time = datetime.now()

@app.after_request
def log_request_result(response):
    if hasattr(request, 'start_time'):
        response_time = (datetime.now() - request.start_time).total_seconds()
        
        # Log to request logger
        request_logger.info(
            '',  # message will be formatted by RequestFormatter
            extra={
                'remote_addr': request.remote_addr or 'unknown',
                'method': request.method,
                'path': request.path,
                'status_code': response.status_code,
                'response_time': response_time
            }
        )
        
        # Log errors to main logger
        if response.status_code >= 400:
            logger.warning(
                f"HTTP {response.status_code} - {request.method} {request.path} - "
                f"Client: {request.remote_addr} - Time: {response_time:.3f}s"
            )
    
    return response

# Global variables
INDEX_DATA = None
LAST_SEARCH_RESULTS = None  # Store last search results for download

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
    embedding_deployment: str = EMBEDDING_DEPLOYMENT or "text-embedding-ada-002"
    chat_deployment: str = CHAT_DEPLOYMENT or "gpt-35-turbo"
    table_output_format: Literal['markdown', 'html'] = 'html'
    min_chunk_size: int = 100
# ---------- Utilities ----------

def md5(text: str) -> str:
    import hashlib
    return hashlib.md5(text.encode("utf-8")).hexdigest()

# ---------- PDF Loading ----------

def load_pdf_with_tables(
    pdf_path: str,
    output_format: Literal['markdown', 'html'] = 'markdown'
) -> Tuple[str, List[Tuple[int, int, int]]]:
    """
    Extracts all text and tables from a PDF, preserving reading order.
    Tables are formatted according to the specified output format.
    Returns: (full_content, page_mappings)
    where page_mappings is a list of (start_char, end_char, page_number) tuples
    """
    if output_format not in ['markdown', 'html']:
        raise ValueError("output_format must be either 'markdown' or 'html'")

    full_content = []
    page_mappings = []  # Track which characters belong to which page
    current_position = 0
    
    logger.debug(f"Opening PDF: {pdf_path}")
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_elements = []
                
                # Find all tables and their bounding boxes
                tables = page.find_tables()
                table_bboxes = [tbl.bbox for tbl in tables]

                def is_within_any_table(y_coord, bboxes):
                    return any(bbox[1] <= y_coord <= bbox[3] for bbox in bboxes)

                # Extract and format table data
                for table in tables:
                    raw_data = table.extract()
                    if not raw_data:
                        continue
                    
                    header = raw_data[0]
                    body = raw_data[1:]
                    if not all(header):
                        header = [f"Col_{j+1}" for j in range(len(header))]

                    df = pd.DataFrame(body, columns=header)
                    
                    if output_format == 'markdown':
                        formatted_table = df.to_markdown(index=False)
                    else: # 'html'
                        formatted_table = df.to_html(index=False, border=1)

                    page_elements.append({
                        'top': table.bbox[1],
                        'type': 'table',
                        'content': formatted_table
                    })

                # Extract text lines that are NOT part of any table
                text_lines = page.extract_text_lines(return_chars=False)
                for line in text_lines:
                    line_midpoint = (line['top'] + line['bottom']) / 2
                    if not is_within_any_table(line_midpoint, table_bboxes):
                        page_elements.append({
                            'top': line['top'],
                            'type': 'text',
                            'content': line['text']
                        })

                # Sort all elements by their 'top' position and join content
                sorted_elements = sorted(page_elements, key=lambda x: x['top'])
                page_content = "\n\n".join([el['content'] for el in sorted_elements if el['content']])
                
                # Track the character positions for this page
                if page_content:
                    start_pos = current_position
                    if full_content:  # Add page break separator length
                        start_pos += len("\n\n--- Page Break ---\n\n")
                    end_pos = start_pos + len(page_content)
                    page_mappings.append((start_pos, end_pos, page_num + 1))  # 1-indexed page numbers
                    current_position = end_pos
                
                full_content.append(page_content)
                logger.debug(f"Processed page {page_num + 1} of {os.path.basename(pdf_path)}")
                
    except Exception as e:
        logger.error(f"Failed to process PDF {pdf_path}: {e}")
        raise
        
    final_content = "\n\n--- Page Break ---\n\n".join(full_content)
    
    # Adjust page mappings for the page break separators
    adjusted_mappings = []
    separator_length = len("\n\n--- Page Break ---\n\n")
    cumulative_offset = 0
    
    for i, (start, end, page_num) in enumerate(page_mappings):
        adjusted_start = start + cumulative_offset
        adjusted_end = end + cumulative_offset
        adjusted_mappings.append((adjusted_start, adjusted_end, page_num))
        
        if i < len(page_mappings) - 1:  # Not the last page
            cumulative_offset += separator_length
    
    return final_content, adjusted_mappings

def load_pdfs_from_folder(
    folder_path: str,
    table_output_format: Literal['markdown', 'html'] = 'html'
) -> List[Tuple[str, str, List[Tuple[int, int, int]]]]:
    """
    Loads all PDFs from a folder using the advanced table-aware extractor.
    Returns a list of (filename, document_content, page_mappings).
    """
    logger.info(f"Loading PDFs from folder: {folder_path} (Table format: {table_output_format})")
    pdf_docs = []
    
    try:
        pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]
        logger.info(f"Found {len(pdf_files)} PDF files.")
        
        for fname in pdf_files:
            fpath = os.path.join(folder_path, fname)
            logger.debug(f"Processing PDF: {fpath}")
            
            try:
                # Use the new, powerful loader function
                document_content, page_mappings = load_pdf_with_tables(fpath, output_format=table_output_format)
                if document_content.strip():
                    pdf_docs.append((fname, document_content, page_mappings))
                    logger.info(f"Successfully loaded PDF: {fname} ({len(document_content)} chars)")
                else:
                    logger.warning(f"No text extracted from PDF: {fname}")
            except Exception as e:
                logger.error(f"Error loading PDF {fname}: {e}")
                continue
                
    except Exception as e:
        logger.error(f"Error reading folder {folder_path}: {e}")
        raise
    
    logger.info(f"Successfully loaded {len(pdf_docs)} PDFs.")
    return pdf_docs

# ---------- Chunking ----------
def chunk_text_only(text: str, chunk_size: int, chunk_overlap: int, min_chunk_size: int) -> List[str]:
    """
    Robustly chunks text based on sentences with proper size and overlap.
    """
    if not text.strip():
        return []

    text = re.sub(r'\s+', ' ', text).strip()
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks = []
    current_chunk = []
    
    i = 0
    while i < len(sentences):
        sentence = sentences[i]
        
        # Check if adding the next sentence would exceed the chunk size
        if len(" ".join(current_chunk + [sentence])) > chunk_size and current_chunk:
            # Append the full chunk
            chunk_text = " ".join(current_chunk)
            if len(chunk_text) >= min_chunk_size:
                chunks.append(chunk_text)

            # Start the new chunk with overlap
            overlap_sentences = []
            overlap_length = 0
            for j in range(len(current_chunk) - 1, -1, -1):
                sentence_to_add = current_chunk[j]
                if overlap_length + len(sentence_to_add) + (1 if overlap_length > 0 else 0) <= chunk_overlap:
                    overlap_sentences.insert(0, sentence_to_add)
                    overlap_length += len(sentence_to_add) + (1 if overlap_length > 0 else 0)
                else:
                    break
            
            current_chunk = overlap_sentences
            
        current_chunk.append(sentence)
        i += 1

    # Add the final chunk
    if current_chunk:
        final_chunk_text = " ".join(current_chunk)
        if len(final_chunk_text) >= min_chunk_size:
            chunks.append(final_chunk_text)
            
    return chunks

def find_sections(document_text: str):
    """
    Identifies all logical sections (headings and tables) and their positions.
    """
    sections = []
    
    # Pattern to find headings like "1. Scenario Overview" or "2. Variance Description"
    heading_pattern = re.compile(r"^[0-9]+\. [^\n]+$", re.MULTILINE)
    
    # Pattern to find markdown tables
    table_pattern = re.compile(r"(\|.*\|.*?\n(?:\|-+\|.*?)+\n(?:\|.*\|.*?\n?)+)", re.DOTALL)
    
    # Find all headings
    for match in heading_pattern.finditer(document_text):
        sections.append({'type': 'heading', 'text': match.group(0).strip(), 'start': match.start(), 'end': match.end()})

    # Find all tables
    for match in table_pattern.finditer(document_text):
        sections.append({'type': 'table', 'text': match.group(0).strip(), 'start': match.start(), 'end': match.end()})
    
    # Sort sections by their start position to process them in order
    sections.sort(key=lambda x: x['start'])
    return sections

def get_page_number_for_position(char_position: int, page_mappings: List[Tuple[int, int, int]]) -> int:
    """
    Find which page a character position belongs to.
    Returns the page number (1-indexed) or 1 if not found.
    """
    for start, end, page_num in page_mappings:
        if start <= char_position < end:
            return page_num
    return 1  # Default to page 1 if not found

def chunk_document_with_tables_and_pages(
    document_text: str,
    page_mappings: List[Tuple[int, int, int]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    min_chunk_size: int = 100,
    table_format: Literal['markdown', 'html'] = 'markdown'
) -> List[Tuple[str, int]]:
    """
    Chunks a document by processing tables and text blocks separately and in order.
    Tables are identified and their preceding headings are included in the same chunk.
    This version combines adjacent sections if the chunk size allows.
    Returns: List of (chunk_content, page_number) tuples
    """
    print(f"Chunking document with table-aware strategy ({len(document_text)} chars).")
    print(f"Parameters: chunk_size={chunk_size}, overlap={chunk_overlap}, min_size={min_chunk_size}")

    final_chunks = []
    current_chunk = ""
    current_chunk_start_pos = 0
    last_end = 0

    # Step 1: Find all tables and headings
    sections = find_sections(document_text)

    # Step 2: Iterate through sections, combining them if possible
    for i, section in enumerate(sections):
        # Get the text block before the current section
        text_block_before = document_text[last_end:section['start']].strip()
        
        # Check if we can add the text block and the next section to the current chunk
        potential_chunk = current_chunk + " " + text_block_before if current_chunk else text_block_before
        
        # Track the start position of the current chunk if it's new
        if not current_chunk:
            current_chunk_start_pos = last_end
        
        # Add the content of the current section to the potential chunk
        section_content = section['text']
        
        # Special handling for tables to ensure they are grouped with their heading
        if section['type'] == 'table':
            preceding_heading = None
            for j in range(i - 1, -1, -1):
                if sections[j]['type'] == 'heading':
                    preceding_heading = sections[j]['text']
                    break
            if preceding_heading:
                section_content = f"{preceding_heading}\n\n{section['text']}"

        potential_chunk += " " + section_content
        
        # If the potential chunk is too big, finalize the current one and start a new one
        if len(potential_chunk) > chunk_size and current_chunk:
            # Get page number for the current chunk
            page_num = get_page_number_for_position(current_chunk_start_pos, page_mappings)
            final_chunks.append((current_chunk.strip(), page_num))
            
            # Start new chunk
            current_chunk = (text_block_before + " " + section_content).strip()
            current_chunk_start_pos = last_end
        else:
            current_chunk = potential_chunk
        
        last_end = section['end']

    # Step 3: Add the current chunk if it exists
    if current_chunk:
        page_num = get_page_number_for_position(current_chunk_start_pos, page_mappings)
        final_chunks.append((current_chunk.strip(), page_num))

    # Step 4: Process any remaining text after the last section
    remaining_text = document_text[last_end:].strip()
    if remaining_text:
        # For remaining text, use the basic chunking but track page numbers
        text_chunks = chunk_text_only(remaining_text, chunk_size, chunk_overlap, min_chunk_size)
        
        # Calculate starting position for remaining text chunks
        remaining_start_pos = last_end
        cumulative_pos = remaining_start_pos
        
        for chunk in text_chunks:
            # Find this chunk's position in the remaining text
            chunk_start_in_remaining = remaining_text.find(chunk)
            if chunk_start_in_remaining != -1:
                actual_start_pos = remaining_start_pos + chunk_start_in_remaining
                page_num = get_page_number_for_position(actual_start_pos, page_mappings)
            else:
                # Fallback: estimate based on cumulative position
                page_num = get_page_number_for_position(cumulative_pos, page_mappings)
                cumulative_pos += len(chunk)
            
            final_chunks.append((chunk, page_num))
        
    print(f"Document chunking complete: {len(final_chunks)} total chunks created.")
    print(f"Chunk sizes: {[len(chunk) for chunk, _ in final_chunks]}")
    return final_chunks

# ---------- Embeddings ----------

def get_embeddings(texts: List[str], deployment: str) -> List[List[float]]:
    """Get embeddings for a list of texts."""
    logger.info(f"Creating embeddings for {len(texts)} texts using deployment: {deployment}")
    
    if not client:
        error_msg = "Azure OpenAI client not initialized"
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    
    if not texts:
        logger.warning("Empty text list provided for embeddings")
        return []
    
    embeddings = []
    batch_size = 16
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in range(0, len(texts), batch_size):
        batch_num = i // batch_size + 1
        batch = texts[i:i+batch_size]
        
        logger.debug(f"Processing embedding batch {batch_num}/{total_batches} ({len(batch)} texts)")
        
        try:
            resp = client.embeddings.create(
                model=deployment,
                input=batch
            )
            
            batch_embeddings = [item.embedding for item in resp.data]
            embeddings.extend(batch_embeddings)
            
            logger.debug(f"Batch {batch_num} completed successfully")
            
        except Exception as e:
            logger.error(f"Error getting embeddings for batch {batch_num}: {e}")
            raise
    
    logger.info(f"Embeddings creation complete: {len(embeddings)} vectors generated")
    return embeddings

# ---------- Vector Index ----------

def build_faiss_index(vectors: np.ndarray) -> Tuple[any, int]:
    """Build a FAISS index from vectors."""
    logger.info(f"Building FAISS index from {vectors.shape[0]} vectors of dimension {vectors.shape[1]}")
    
    dim = vectors.shape[1]
    vectors_copy = vectors.copy().astype('float32')
    faiss.normalize_L2(vectors_copy)
    
    index = faiss.IndexFlatIP(dim)
    index.add(vectors_copy)
    
    logger.info(f"FAISS index built successfully: {index.ntotal} vectors indexed")
    return index, dim

class FaissWrapper:
    def __init__(self, vectors: np.ndarray, metadatas: List[dict]):
        logger.debug("Initializing FAISS wrapper")
        self.vectors = vectors.astype('float32')
        self.metadatas = metadatas
        self.index, self.dim = build_faiss_index(self.vectors)
        logger.info(f"FAISS wrapper initialized: {len(metadatas)} vectors, dimension {self.dim}")
    
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[float,int]]:
        logger.debug(f"FAISS search: top_k={top_k}")
        q = query_vector.reshape(1, -1).astype('float32')
        faiss.normalize_L2(q)
        
        search_k = min(top_k, self.vectors.shape[0])
        D, I = self.index.search(q, search_k)
        
        results = list(zip(D[0].tolist(), I[0].tolist()))
        logger.debug(f"FAISS search completed: {len(results)} results")
        return results

class SklearnWrapper:
    def __init__(self, vectors: np.ndarray, metadatas: List[dict]):
        logger.debug("Initializing Sklearn wrapper")
        from sklearn.preprocessing import normalize
        
        self.metadatas = metadatas
        self.vectors_norm = normalize(vectors)
        
        n_neighbors = min(10, len(vectors))
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        self.nn.fit(self.vectors_norm)
        
        logger.info(f"Sklearn wrapper initialized: {len(metadatas)} vectors")
    
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[float,int]]:
        logger.debug(f"Sklearn search: top_k={top_k}")
        from sklearn.preprocessing import normalize
        
        qn = normalize(query_vector.reshape(1, -1))
        search_k = min(top_k, self.vectors_norm.shape[0])
        
        distances, indices = self.nn.kneighbors(qn, n_neighbors=search_k)
        sims = (1 - distances[0]).tolist()
        results = list(zip(sims, indices[0].tolist()))
        
        logger.debug(f"Sklearn search completed: {len(results)} results")
        return results

# ---------- Persistence ----------

def save_index(path: str, data: dict):
    """Save index to disk."""
    logger.info(f"Saving index to: {path}")
    try:
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        logger.info("Index saved successfully")
    except Exception as e:
        logger.error(f"Failed to save index: {e}")
        raise

def load_index(path: str) -> dict:
    """Load index from disk."""
    logger.info(f"Loading index from: {path}")
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        logger.info("Index loaded successfully")
        return data
    except Exception as e:
        logger.error(f"Failed to load index: {e}")
        raise

# ---------- LLM Answering ----------

def call_chat(system_prompt: str, user_prompt: str, deployment: str) -> str:
    """Call Azure OpenAI chat model."""
    logger.debug(f"Calling chat model: {deployment}")
    logger.debug(f"System prompt length: {len(system_prompt)}, User prompt length: {len(user_prompt)}")
    
    if not client:
        error_msg = "Azure OpenAI client not available"
        logger.error(error_msg)
        return f"Error: {error_msg}"
    
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        
        answer = response.choices[0].message.content.strip()
        logger.info(f"Chat completion successful: {len(answer)} characters generated")
        return answer
        
    except Exception as e:
        logger.error(f"Error calling chat model: {e}")
        return f"Error generating response: {str(e)}"

# ---------- Main pipeline ----------

from sklearn.feature_extraction.text import TfidfVectorizer

def build_index_from_pdfs(cfg: Config, folder_mode: bool = False, filename_to_url: dict = None) -> dict:
    """Build search index from PDF files."""
    logger.info(f"Building index - folder_mode: {folder_mode}, config: {cfg}")
    
    # Initialize filename_to_url if not provided
    if filename_to_url is None:
        filename_to_url = {}
    
    all_chunks = []
    all_metadatas = []

    try:
        if folder_mode:
            logger.info(f"Processing multiple PDFs from folder: {cfg.pdf_path}")
            # Use the updated function that returns page mappings
            pdf_docs = load_pdfs_from_folder(cfg.pdf_path, table_output_format=cfg.table_output_format)
            
            if not pdf_docs:
                error_msg = "No valid PDFs found in the folder"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            for fname, text, page_mappings in pdf_docs:
                logger.info(f"Processing chunks for file: {fname}")
                # Use the new chunking function that handles tables and page numbers
                chunks_with_pages = chunk_document_with_tables_and_pages(
                    text, 
                    page_mappings,
                    cfg.chunk_size, 
                    cfg.chunk_overlap, 
                    cfg.min_chunk_size, 
                    table_format=cfg.table_output_format
                )
                
                # Get the PDF URL for this file
                pdf_url = filename_to_url.get(fname, None)
                
                for i, (chunk_text, page_num) in enumerate(chunks_with_pages):
                    all_chunks.append(chunk_text)
                    metadata = {
                        "id": f"{fname}_{i}",
                        "source": fname,
                        "page_number": page_num,
                        "text_snippet": chunk_text[:200]
                    }
                    
                    # Add PDF URL to metadata if available
                    if pdf_url:
                        metadata["pdf_url"] = pdf_url
                    
                    all_metadatas.append(metadata)
                    
                logger.info(f"Added {len(chunks_with_pages)} chunks from {fname}")
        else:
            logger.info(f"Processing single PDF: {cfg.pdf_path}")
            # Use the updated PDF loading function that returns page mappings
            text, page_mappings = load_pdf_with_tables(cfg.pdf_path, output_format=cfg.table_output_format)
            
            if not text.strip():
                error_msg = "No text found in the PDF"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            # Use the new chunking function that handles tables and page numbers
            chunks_with_pages = chunk_document_with_tables_and_pages(
                text, 
                page_mappings,
                cfg.chunk_size, 
                cfg.chunk_overlap, 
                cfg.min_chunk_size, 
                table_format=cfg.table_output_format
            )
            
            if not chunks_with_pages:
                error_msg = "No chunks created from the PDF"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            source_name = os.path.basename(cfg.pdf_path)
            
            # Get the PDF URL for this file
            pdf_url = filename_to_url.get(source_name, None)
            
            for i, (chunk_text, page_num) in enumerate(chunks_with_pages):
                all_chunks.append(chunk_text)
                metadata = {
                    "id": i, 
                    "source": source_name, 
                    "page_number": page_num,
                    "text_snippet": chunk_text[:200]
                }
                
                # Add PDF URL to metadata if available
                if pdf_url:
                    metadata["pdf_url"] = pdf_url
                
                all_metadatas.append(metadata)
            
            logger.info(f"Added {len(chunks_with_pages)} chunks from single PDF")

        if not all_chunks:
            error_msg = "No text chunks were created"
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.info(f"Total chunks created: {len(all_chunks)}")
        logger.info("Starting embedding creation...")
        
        embeddings = get_embeddings(all_chunks, cfg.embedding_deployment)
        
        if not embeddings:
            error_msg = "Failed to create embeddings"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        vectors = np.array(embeddings, dtype='float32')
        logger.info(f"Embeddings array shape: {vectors.shape}")

        # Create vector search wrapper
        if USE_FAISS:
            logger.info("Creating FAISS vector search wrapper")
            wrapper = FaissWrapper(vectors, all_metadatas)
        else:
            logger.info("Creating Sklearn vector search wrapper")
            wrapper = SklearnWrapper(vectors, all_metadatas)

        # Build TF-IDF matrix for keyword search
        logger.info("Building TF-IDF index for keyword search...")
        vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
        tfidf_matrix = vectorizer.fit_transform(all_chunks)
        logger.info(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

        index_data = {
            'cfg': cfg,
            'chunks': all_chunks,
            'metadatas': all_metadatas,
            'vectors': vectors,
            'wrapper': wrapper,
            'vectorizer': vectorizer,
            'tfidf_matrix': tfidf_matrix,
            'created_at': datetime.now().isoformat()
        }
        
        logger.info("Index building completed successfully")
        return index_data
    
    except Exception as e:
        logger.error(f"Error building index: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise
        
class HybridSearchEngine:
    """hybrid search with scoring and ranking."""
    
    def __init__(self, data: dict):
        self.wrapper = data['wrapper']
        self.chunks = data['chunks']
        self.metadatas = data['metadatas']
        self.cfg = data['cfg']
        self.vectorizer = data['vectorizer']
        self.tfidf_matrix = data['tfidf_matrix']
        
        # Pre-compute chunk statistics for better scoring
        self._compute_chunk_stats()
    
    def _compute_chunk_stats(self):
        """Pre-compute statistics for relevance scoring."""
        self.chunk_lengths = [len(chunk) for chunk in self.chunks]
        self.avg_chunk_length = np.mean(self.chunk_lengths)
        logger.debug(f"Average chunk length: {self.avg_chunk_length:.1f}")
    
    def _get_embedding_results(self, query: str, top_k: int) -> List[Dict]:
        """embedding search with filtering."""
        logger.debug("Getting embedding results...")
        try:
            q_emb = get_embeddings([query], self.cfg.embedding_deployment)
            if not q_emb:
                return []
            
            q_arr = np.array(q_emb, dtype='float32')
            raw_results = self.wrapper.search(q_arr, top_k=min(top_k * 2, len(self.chunks)))
            
            results = []
            for sim, idx in raw_results:
                if 0 <= idx < len(self.chunks):
                    # Apply minimum similarity threshold
                    if sim > 0.1:  # Adjust threshold based on your embedding model
                        results.append({
                            'score': float(sim),
                            'chunk_id': int(idx),
                            'text': self.chunks[idx],
                            'meta': self.metadatas[idx],
                            'search_type': 'embedding'
                        })
            
            # Sort by score and return top_k
            results.sort(key=lambda x: x['score'], reverse=True)
            logger.info(f"Embedding search: {len(results[:top_k])} results after filtering")
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Embedding search failed: {e}")
            return []
    
    def _get_tfidf_results(self, query: str, top_k: int) -> List[Dict]:
        """TF-IDF search with dynamic thresholding."""
        logger.debug("Getting TF-IDF results...")
        try:
            q_vec = self.vectorizer.transform([query])
            scores = (self.tfidf_matrix @ q_vec.T).toarray().ravel()
            
            # Dynamic threshold based on score distribution
            if len(scores) > 0:
                score_std = np.std(scores)
                score_mean = np.mean(scores)
                dynamic_threshold = max(0.05, score_mean + 0.5 * score_std)
            else:
                dynamic_threshold = 0.05
            
            # Get indices above threshold
            valid_indices = np.where(scores > dynamic_threshold)[0]
            
            if len(valid_indices) == 0:
                logger.info("No TF-IDF results above dynamic threshold")
                return []
            
            # Sort and take top results
            sorted_indices = valid_indices[np.argsort(scores[valid_indices])[::-1][:top_k]]
            
            results = []
            for idx in sorted_indices:
                results.append({
                    'score': float(scores[idx]),
                    'chunk_id': int(idx),
                    'text': self.chunks[idx],
                    'meta': self.metadatas[idx],
                    'search_type': 'keyword'
                })
            
            logger.info(f"TF-IDF search: {len(results)} results (threshold: {dynamic_threshold:.3f})")
            return results
            
        except Exception as e:
            logger.error(f"TF-IDF search failed: {e}")
            return []
    
    def _reciprocal_rank_fusion(self, embedding_results: List[Dict], 
                                       tfidf_results: List[Dict], 
                                       k: int = 60) -> List[Dict]:
        """
        Enhanced RRF with better search type tracking.
        """
        # Create rank maps
        emb_ranks = {r['chunk_id']: i + 1 for i, r in enumerate(embedding_results)}
        tfidf_ranks = {r['chunk_id']: i + 1 for i, r in enumerate(tfidf_results)}
        
        # Collect all unique chunks with their original search types
        all_chunks = {}
        
        # Add embedding results
        for result in embedding_results:
            chunk_id = result['chunk_id']
            all_chunks[chunk_id] = result.copy()
            all_chunks[chunk_id]['search_type'] = 'semantic'
        
        # Add/update with TF-IDF results
        for result in tfidf_results:
            chunk_id = result['chunk_id']
            if chunk_id in all_chunks:
                # Already exists from embedding - mark as hybrid
                all_chunks[chunk_id]['search_type'] = 'hybrid'
            else:
                all_chunks[chunk_id] = result.copy()
                all_chunks[chunk_id]['search_type'] = 'keyword'
        
        # Calculate RRF scores and add ranking information
        rrf_scores = {}
        for chunk_id in all_chunks:
            rrf_score = 0
            if chunk_id in emb_ranks:
                rrf_score += 1 / (k + emb_ranks[chunk_id])
                all_chunks[chunk_id]['original_embedding_rank'] = emb_ranks[chunk_id]
            if chunk_id in tfidf_ranks:
                rrf_score += 1 / (k + tfidf_ranks[chunk_id])
                all_chunks[chunk_id]['original_tfidf_rank'] = tfidf_ranks[chunk_id]
            
            rrf_scores[chunk_id] = rrf_score
            all_chunks[chunk_id]['score'] = rrf_score
        
        # Create final results sorted by RRF score
        final_results = list(all_chunks.values())
        final_results.sort(key=lambda x: x['score'], reverse=True)
        
        return final_results
    
    
    def search(self, query: str, top_k: int = 5, use_rrf: bool = True) -> List[Dict]:
        """
        Search.
        """
        if not query or not query.strip():
            return []
        
        query = query.strip()
        logger.info(f"Search: '{query[:50]}...', top_k={top_k}")
        
        try:
            # Optional query expansion
            queries_to_search = [query]
            all_embedding_results = []
            all_tfidf_results = []
            
            # Search with all query variations
            for q in queries_to_search:
                emb_results = self._get_embedding_results(q, top_k * 2)
                tfidf_results = self._get_tfidf_results(q, top_k * 2)
                all_embedding_results.extend(emb_results)
                all_tfidf_results.extend(tfidf_results)
            
            # Remove duplicates while preserving best scores
            def deduplicate_results(results):
                # Sort by score first, then take first occurrence of each chunk_id
                results.sort(key=lambda x: x['score'], reverse=True)
                seen = set()
                unique_results = []
                for result in results:
                    chunk_id = result['chunk_id']
                    if chunk_id not in seen:
                        seen.add(chunk_id)
                        unique_results.append(result)
                return unique_results
            all_embedding_results = deduplicate_results(all_embedding_results)
            all_tfidf_results = deduplicate_results(all_tfidf_results)
            
            # Sort each method's results
            all_embedding_results.sort(key=lambda x: x['score'], reverse=True)
            all_tfidf_results.sort(key=lambda x: x['score'], reverse=True)
            
            if not all_embedding_results and not all_tfidf_results:
                logger.info("No results from either search method")
                return []
            
            # Combine results
            if use_rrf:
                final_results = self._reciprocal_rank_fusion(
                    all_embedding_results[:top_k * 2], 
                    all_tfidf_results[:top_k * 2]
                )
            else:
                # Fallback to original method but with improvements
                final_results = self._combine_results_improved(
                    all_embedding_results, all_tfidf_results, top_k
                )
            
            final_results = final_results[:top_k]
            logger.info(f"Enhanced search completed: {len(final_results)} results")
            return final_results
            
        except Exception as e:
            logger.error(f"Enhanced search failed: {e}")
            return []
    
    def _combine_results_improved(self, emb_results: List[Dict], 
                                 tfidf_results: List[Dict], top_k: int) -> List[Dict]:
        """Improved version of result combination with better normalization."""
        # Use percentile-based normalization instead of max normalization
        if emb_results:
            emb_scores = [r['score'] for r in emb_results]
            emb_75th = np.percentile(emb_scores, 75) if len(emb_scores) > 1 else max(emb_scores)
            for result in emb_results:
                result['score'] = min(result['score'] / emb_75th, 1.0) * 0.7
        
        if tfidf_results:
            tfidf_scores = [r['score'] for r in tfidf_results]
            tfidf_75th = np.percentile(tfidf_scores, 75) if len(tfidf_scores) > 1 else max(tfidf_scores)
            for result in tfidf_results:
                result['score'] = min(result['score'] / tfidf_75th, 1.0) * 0.3
        
        # Combine and deduplicate
        chunk_to_result = {}
        for result in emb_results + tfidf_results:
            chunk_id = result['chunk_id']
            if chunk_id not in chunk_to_result or result['score'] > chunk_to_result[chunk_id]['score']:
                chunk_to_result[chunk_id] = result
        
        combined_results = list(chunk_to_result.values())
        combined_results.sort(key=lambda x: x['score'], reverse=True)
        return combined_results

    def search_with_grouping(self, query: str, top_k: int = 5, use_rrf: bool = True,
                            group_results: bool = True, sort_within_group: str = 'chunk_id') -> List[Dict]:
        """
        search method with result grouping and sorting.
        """
        if not query or not query.strip():
            return []

        query = query.strip()
        logger.info(f"Search with grouping: '{query[:50]}...', top_k={top_k}, group={group_results}")

        try:
            queries_to_search = [query]
            all_embedding_results = []
            all_tfidf_results = []

            for q in queries_to_search:
                emb_results = self._get_embedding_results(q, top_k * 2)
                tfidf_results = self._get_tfidf_results(q, top_k * 2)
                all_embedding_results.extend(emb_results)
                all_tfidf_results.extend(tfidf_results)

            # Deduplicate
            def deduplicate_results(results):
                seen = {}
                for result in results:
                    chunk_id = result['chunk_id']
                    if chunk_id not in seen or result['score'] > seen[chunk_id]['score']:
                        seen[chunk_id] = result
                return list(seen.values())

            all_embedding_results = deduplicate_results(all_embedding_results)
            all_tfidf_results = deduplicate_results(all_tfidf_results)

            # Sort each method's results
            all_embedding_results.sort(key=lambda x: x['score'], reverse=True)
            all_tfidf_results.sort(key=lambda x: x['score'], reverse=True)

            if not all_embedding_results and not all_tfidf_results:
                logger.info("No results from either search method")
                return []

            # Combine results using RRF or improved method
            if use_rrf:
                combined_results = self._reciprocal_rank_fusion(
                    all_embedding_results[:top_k * 2], 
                    all_tfidf_results[:top_k * 2]
                )
            else:
                combined_results = self._combine_results_improved(
                    all_embedding_results, all_tfidf_results, top_k * 2
                )

            # Apply grouping and sorting
            if group_results:
                combined_results = group_and_sort_results(
                    # combined_results,
                    combined_results[:top_k],
                    group_by_source=True,
                    sort_within_group=sort_within_group,
                    sort_groups_by='max_score'
                )

            # Take final top_k results
            final_results = combined_results[:top_k]

            logger.info(f"Search with grouping completed: {len(final_results)} results")
            return final_results

        except Exception as e:
            logger.error(f"Search with grouping failed: {e}")
            return []

def synthesize_answer(hits: List[dict], query: str, cfg: Config) -> Tuple[str, bool]:
    """Generate answer from retrieved chunks using LLM with structured document context."""
    logger.info(f"Synthesizing answer from {len(hits)} hits")
    
    if not hits:
        logger.warning("No hits provided for answer synthesis")
        return "No relevant information found in the documents.", False
    
    # Group chunks by document source
    documents = {}
    for hit in hits:
        source = hit.get('meta', {}).get('source', 'Unknown Document')
        if source not in documents:
            documents[source] = []
        documents[source].append(hit)
    
    # Build structured context
    context_parts = []
    for doc_name, doc_hits in documents.items():
        # Sort chunks by chunk_id within each document
        doc_hits.sort(key=lambda x: x.get('chunk_id', 0))
        
        context_parts.append(f"[DOCUMENT {doc_name}]")
        for i, hit in enumerate(doc_hits, 1):  # 1-based indexing
            context_parts.append(f"[CHUNK {i} of {doc_name}] {hit['text']}")
        context_parts.append("")  # Empty line between documents
    
    context = "\n".join(context_parts)
    
    print("--------------- context ---------------")
    
    print(context)
    print("--------------- context ---------------")
    
    logger.debug(f"Context length: {len(context)} characters")
    
    system_prompt = (
        "You are a helpful assistant that answers user questions using ONLY the provided document chunks.\n"
    )
    user_prompt = f"CONTEXT:\n{context}\n\nQUESTION: {query}"
    
    # answer = call_chat(system_prompt, user_prompt, cfg.chat_deployment)
    answer = context
    # lower = answer.lower()
    
    # supported = not ('does not contain' in lower or 'not present' in lower or 'not found' in lower)
    supported = len(hits) > 0
    logger.info(f"Answer synthesis complete: supported={supported}, length={len(answer)}")
    
    return answer, supported

def group_and_sort_results(hits: List[dict], 
    group_by_source: bool = True,
    sort_within_group: str = 'chunk_id',
    sort_groups_by: str = 'max_score') -> List[dict]:
    """
    Advanced grouping and sorting with configurable options.
    If sources are invalid (empty, None, 'Unknown'), disable grouping automatically.
    
    Args:
        hits: List of search result dictionaries
        group_by_source: Whether to group by source document
        sort_within_group: How to sort within each group ('chunk_id', 'score', 'none')
        sort_groups_by: How to sort groups ('max_score', 'avg_score', 'count', 'source_name')
        
    Returns:
        Grouped and sorted results, or just sorted by score if no valid sources
    """
    from collections import defaultdict
    import statistics
    
    if not hits:
        return []
    
    # Check if we have valid sources for grouping
    has_valid_sources = False
    if group_by_source:
        for hit in hits:
            source = hit.get('meta', {}).get('source', '')
            if source and source.strip() and source.lower() not in ['unknown', 'none', '']:
                has_valid_sources = True
                break
    
    # If no valid sources or grouping disabled, just sort and return
    if not group_by_source or not has_valid_sources:
        if not has_valid_sources and group_by_source:
            logger.info("No valid sources found, disabling grouping and sorting by score")
        else:
            logger.info(f"Grouping disabled, sorting by {sort_within_group if sort_within_group != 'none' else 'score'}")
        
        # Sort by chunk_id if requested, otherwise by score
        if sort_within_group == 'chunk_id':
            hits.sort(key=lambda x: (x.get('meta', {}).get('source', ''), x.get('chunk_id', 0)))
        else:
            hits.sort(key=lambda x: x.get('score', 0), reverse=True)
        return hits
    
    logger.info(f"Advanced grouping: {len(hits)} results, "
               f"sort_within={sort_within_group}, sort_groups_by={sort_groups_by}")
    
    # Group by source (only valid sources)
    source_groups = defaultdict(list)
    ungrouped_hits = []
    
    for hit in hits:
        source = hit.get('meta', {}).get('source', '')
        if source and source.strip() and source.lower() not in ['unknown', 'none']:
            source_groups[source.strip()].append(hit)
        else:
            ungrouped_hits.append(hit)
    
    # Sort within each group
    for source, group_hits in source_groups.items():
        if sort_within_group == 'chunk_id':
            group_hits.sort(key=lambda x: x.get('chunk_id', 0))
        elif sort_within_group == 'score':
            group_hits.sort(key=lambda x: x.get('score', 0), reverse=True)
        # 'none' means no sorting within groups
    
    # Sort groups
    def get_group_sort_key(source_and_hits):
        source, group_hits = source_and_hits
        scores = [hit.get('score', 0) for hit in group_hits]
        
        if sort_groups_by == 'max_score':
            return max(scores)
        elif sort_groups_by == 'avg_score':
            return statistics.mean(scores)
        elif sort_groups_by == 'count':
            return len(group_hits)
        elif sort_groups_by == 'source_name':
            return source
        else:
            return max(scores)  # default
    
    sorted_sources = sorted(source_groups.items(), 
                          key=get_group_sort_key, 
                          reverse=(sort_groups_by != 'source_name'))
    
    # Combine results
    final_results = []
    group_info = []
    
    for source, group_hits in sorted_sources:
        final_results.extend(group_hits)
        group_info.append({
            'source': source,
            'count': len(group_hits),
            'chunk_range': f"{min(h.get('chunk_id', 0) for h in group_hits)}-"
                          f"{max(h.get('chunk_id', 0) for h in group_hits)}",
            'max_score': max(h.get('score', 0) for h in group_hits)
        })
    
    # Add ungrouped hits at the end, sorted by score
    if ungrouped_hits:
        ungrouped_hits.sort(key=lambda x: x.get('score', 0), reverse=True)
        final_results.extend(ungrouped_hits)
        logger.info(f"Added {len(ungrouped_hits)} ungrouped hits")
    
    logger.info(f"Group summary: {group_info}")
    return final_results

def hybrid_search_call_with_grouping(query: str, data: dict, top_k: int = 5, 
    group_results: bool = True,
    sort_within_group: str = 'chunk_id',
    **kwargs) -> List[dict]:
    """
    Enhanced hybrid search with grouping and sorting options.
    
    Args:
        query: Search query
        data: Index data dictionary
        top_k: Number of results to return
        group_results: Whether to group by source document
        sort_within_group: 'chunk_id', 'score', or 'none'
        **kwargs: Additional parameters (use_rrf, embedding_weight, etc.)
    """
    use_rrf = kwargs.get('use_rrf', True)
    
    try:
        search_engine = HybridSearchEngine(data)
        
        # Add the new search method to your HybridSearchEngine class
        if hasattr(search_engine, 'search_with_grouping'):
            results = search_engine.search_with_grouping(
                query, top_k, use_rrf=use_rrf,
                group_results=group_results,
                sort_within_group=sort_within_group
            )
        else:
            # Fallback: get results and then group them
            results = search_engine.search(query, top_k, use_rrf=use_rrf)
            if group_results and results:
                results = group_and_sort_results(
                    results,
                    group_by_source=True,
                    sort_within_group=sort_within_group,
                    sort_groups_by='max_score'
                )
        
        return results
        
    except Exception as e:
        logger.error(f"Grouped search failed: {e}")
        return []

def classify_and_enhance_search_types(hits: List[dict], query: str) -> List[dict]:
    """
    Enhance search results with detailed search type classification and confidence scores.
    
    Args:
        hits: List of search result dictionaries
        query: Original search query
        
    Returns:
        Enhanced hits with detailed search type information
    """
    enhanced_hits = []
    
    for hit in hits:
        enhanced_hit = hit.copy()
        
        # Get existing search type info
        original_search_type = hit.get('search_type', 'unknown')
        embedding_rank = hit.get('original_embedding_rank')
        tfidf_rank = hit.get('original_tfidf_rank')
        
        # Classify search type based on ranking presence and performance
        search_type, confidence, details = classify_search_result_type(
            original_search_type, embedding_rank, tfidf_rank, hit.get('score', 0)
        )
        
        # Add enhanced search type information
        enhanced_hit['search_type'] = search_type
        enhanced_hit['search_confidence'] = confidence
        enhanced_hit['search_details'] = details
        
        # Add query relevance indicators
        enhanced_hit['query_overlap'] = calculate_query_overlap(query, hit.get('text', ''))
        
        enhanced_hits.append(enhanced_hit)
    
    return enhanced_hits


def classify_search_result_type(original_type: str, embedding_rank: int = None, 
                              tfidf_rank: int = None, score: float = 0.0) -> tuple:
    """
    Classify search result type with confidence scoring.
    
    Returns:
        tuple: (search_type, confidence, details_dict)
    """
    details = {
        'embedding_rank': embedding_rank,
        'tfidf_rank': tfidf_rank,
        'original_type': original_type
    }
    
    # Determine search type based on ranking presence
    if embedding_rank is not None and tfidf_rank is not None:
        # Present in both - hybrid result
        search_type = 'hybrid'
        # Confidence based on how well it ranked in both
        if embedding_rank <= 5 and tfidf_rank <= 5:
            confidence = 0.95  # High confidence - top performer in both
        elif embedding_rank <= 10 and tfidf_rank <= 10:
            confidence = 0.85  # Good performance in both
        else:
            confidence = 0.70  # Present in both but lower ranks
            
    elif embedding_rank is not None:
        # Only semantic/embedding result
        search_type = 'semantic'
        if embedding_rank <= 3:
            confidence = 0.90  # High semantic relevance
        elif embedding_rank <= 10:
            confidence = 0.80  # Good semantic match
        else:
            confidence = 0.60  # Lower semantic relevance
            
    elif tfidf_rank is not None:
        # Only keyword/TF-IDF result
        search_type = 'keyword'
        if tfidf_rank <= 3:
            confidence = 0.90  # High keyword relevance
        elif tfidf_rank <= 10:
            confidence = 0.80  # Good keyword match
        else:
            confidence = 0.60  # Lower keyword relevance
            
    else:
        # Fallback case
        search_type = original_type if original_type != 'unknown' else 'hybrid'
        confidence = 0.50  # Low confidence due to missing rank info
    
    # Adjust confidence based on overall score
    if score > 0.8:
        confidence = min(confidence + 0.1, 1.0)
    elif score < 0.3:
        confidence = max(confidence - 0.2, 0.1)
    
    details['confidence_factors'] = {
        'rank_based': True if embedding_rank or tfidf_rank else False,
        'score_adjustment': score,
        'final_confidence': confidence
    }
    
    return search_type, round(confidence, 3), details


def calculate_query_overlap(query: str, text: str) -> float:
    """
    Calculate simple query-text overlap for additional relevance indication.
    
    Returns:
        float: Overlap ratio (0.0 to 1.0)
    """
    try:
        import re
        
        # Simple word-based overlap
        query_words = set(re.findall(r'\w+', query.lower()))
        text_words = set(re.findall(r'\w+', text.lower()[:500]))  # First 500 chars
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words.intersection(text_words))
        return round(overlap / len(query_words), 3)
        
    except Exception:
        return 0.0

def semantic_search_only(query, data, top_k, group_results=True, sort_within_group='chunk_id'):
    """Perform pure semantic search using embeddings with improved logic from hybrid search."""
    try:
        logger.debug("Getting semantic search results...")
       
        if not query or not query.strip():
            return []
       
        query = query.strip()
        logger.info(f"Semantic search: '{query[:50]}...', top_k={top_k}")
       
        # Use the same embedding method as hybrid search
        q_emb = get_embeddings([query], data['cfg'].embedding_deployment)
        if not q_emb:
            logger.warning("Failed to get query embeddings")
            return []
       
        q_arr = np.array(q_emb, dtype='float32')
       
        # Use wrapper search for better results (same as hybrid)
        raw_results = data['wrapper'].search(q_arr, top_k=min(top_k * 2, len(data['chunks'])))
       
        hits = []
        for sim, idx in raw_results:
            if 0 <= idx < len(data['chunks']):
                # Apply minimum similarity threshold (same as hybrid)
                if sim > 0.1:  # Adjust threshold based on your embedding model
                    # Fix: Use the correct metadata access
                    metadata = {}
                    if 'metadatas' in data and idx < len(data['metadatas']):
                        metadata = data['metadatas'][idx]
                    
                    hits.append({
                        'chunk_id': int(idx),
                        'score': float(sim),
                        'text': data['chunks'][idx],
                        'meta': metadata,  # Fixed metadata access
                        'search_type': 'semantic',
                        'search_confidence': float(sim),
                        'search_details': {
                            'embedding_similarity': float(sim),
                            'method': 'semantic_only'
                        }
                    })
       
        # Sort by score and take top results
        hits.sort(key=lambda x: x['score'], reverse=True)
        hits = hits[:top_k]
       
        logger.info(f"Semantic search: {len(hits)} results after filtering")
       
        # Apply grouping if requested
        if group_results:
            hits = apply_grouping_and_sorting(hits, sort_within_group)
       
        return hits
       
    except Exception as e:
        logger.error(f"Semantic search error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return []

def keyword_search_only(query, data, top_k, group_results=True, sort_within_group='chunk_id'):
    """Perform pure keyword search using TF-IDF."""
    try:
        logger.debug("Getting keyword search results...")
        
        if not query or not query.strip():
            return []
        
        query = query.strip()
        logger.info(f"Keyword search: '{query[:50]}...', top_k={top_k}")
        
        # Transform query using the fitted vectorizer
        query_tfidf = data['vectorizer'].transform([query])
        
        # Calculate cosine similarity with all documents
        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(query_tfidf, data['tfidf_matrix']).flatten()
        
        # Get top results
        top_indices = similarities.argsort()[-top_k*2:][::-1]  # Get more candidates
        
        hits = []
        for idx in top_indices:
            if similarities[idx] > 0.01:  # Minimum threshold for keyword relevance
                # Fix: Use the correct metadata access
                metadata = {}
                if 'metadatas' in data and idx < len(data['metadatas']):
                    metadata = data['metadatas'][idx]
                
                hits.append({
                    'chunk_id': int(idx),
                    'score': float(similarities[idx]),
                    'text': data['chunks'][idx],
                    'meta': metadata,  # Fixed metadata access
                    'search_type': 'keyword',
                    'search_confidence': float(similarities[idx]),
                    'search_details': {
                        'tfidf_similarity': float(similarities[idx]),
                        'method': 'keyword_only'
                    }
                })
        
        # Sort by score and take top results
        hits.sort(key=lambda x: x['score'], reverse=True)
        hits = hits[:top_k]
        
        logger.info(f"Keyword search: {len(hits)} results after filtering")
        
        # Apply grouping if requested
        if group_results:
            hits = apply_grouping_and_sorting(hits, sort_within_group)
        
        return hits
        
    except Exception as e:
        logger.error(f"Keyword search error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return []

def apply_grouping_and_sorting(hits, sort_within_group='chunk_id'):
    """Apply grouping and sorting logic to search hits."""
    try:
        # Group hits by document source
        document_groups = {}
        
        for hit in hits:
            source = hit['meta'].get('source', 'Unknown')
            
            if source not in document_groups:
                document_groups[source] = []
            
            document_groups[source].append(hit)
        
        # Sort within each group based on the specified method
        for source, group_hits in document_groups.items():
            if sort_within_group == 'chunk_id':
                # Sort by chunk ID (document order)
                group_hits.sort(key=lambda x: x['chunk_id'])
            elif sort_within_group == 'score':
                # Sort by relevance score (highest first)
                group_hits.sort(key=lambda x: x['score'], reverse=True)
            # If sort_within_group == 'none', leave in original order
        
        # Flatten back to a single list, maintaining document grouping
        grouped_hits = []
        # Sort document groups by their best score
        sorted_sources = sorted(document_groups.keys(), 
                              key=lambda s: max(hit['score'] for hit in document_groups[s]), 
                              reverse=True)
        
        for source in sorted_sources:
            grouped_hits.extend(document_groups[source])
        
        return grouped_hits
        
    except Exception as e:
        logger.error(f"Grouping and sorting error: {e}")
        return hits  # Return original hits if grouping fails
    
def keyword_search_only(query, data, top_k, group_results=True, sort_within_group='chunk_id'):
    """Perform pure keyword search using TF-IDF with improved logic from hybrid search."""
    try:
        logger.debug("Getting keyword search results...")
        
        if not query or not query.strip():
            return []
        
        query = query.strip()
        logger.info(f"Keyword search: '{query[:50]}...', top_k={top_k}")
        
        # Check if we have the required components
        if 'vectorizer' not in data or 'tfidf_matrix' not in data:
            logger.warning("TF-IDF components not available, falling back to BM25")
            return _fallback_bm25_search(query, data, top_k, group_results, sort_within_group)
        
        # Use TF-IDF search (same improved logic as hybrid)
        vectorizer = data['vectorizer']
        tfidf_matrix = data['tfidf_matrix']
        
        q_vec = vectorizer.transform([query])
        scores = (tfidf_matrix @ q_vec.T).toarray().ravel()
        
        # Dynamic threshold based on score distribution (same as hybrid)
        if len(scores) > 0:
            score_std = np.std(scores)
            score_mean = np.mean(scores)
            dynamic_threshold = max(0.05, score_mean + 0.5 * score_std)
        else:
            dynamic_threshold = 0.05
        
        # Get indices above threshold
        valid_indices = np.where(scores > dynamic_threshold)[0]
        
        if len(valid_indices) == 0:
            logger.info("No keyword results above dynamic threshold")
            return []
        
        # Sort and take top results
        sorted_indices = valid_indices[np.argsort(scores[valid_indices])[::-1][:top_k]]
        
        hits = []
        for idx in sorted_indices:
            hits.append({
                'chunk_id': int(idx),
                'score': float(scores[idx]),
                'text': data['chunks'][idx],
                'meta': data.get('metadata', data.get('metadatas', []))[idx],
                'search_type': 'keyword',
                'search_confidence': float(scores[idx]),
                'search_details': {
                    'tfidf_score': float(scores[idx]),
                    'threshold_used': dynamic_threshold,
                    'method': 'tfidf_only'
                }
            })
        
        logger.info(f"Keyword search: {len(hits)} results (threshold: {dynamic_threshold:.3f})")
        
        # Apply grouping if requested
        if group_results:
            hits = apply_grouping_and_sorting(hits, sort_within_group)
        
        return hits
        
    except Exception as e:
        logger.error(f"Keyword search error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return []


def _fallback_bm25_search(query, data, top_k, group_results, sort_within_group):
    """Fallback to BM25 search if TF-IDF components are not available."""
    try:
        if 'bm25' not in data:
            logger.warning("Neither TF-IDF nor BM25 index available for keyword search")
            return []
        
        logger.info("Using BM25 fallback for keyword search")
        
        # Get BM25 scores
        bm25_scores = data['bm25'].get_scores(query.lower().split())
        
        # Apply dynamic threshold for BM25 scores
        if len(bm25_scores) > 0:
            score_std = np.std(bm25_scores)
            score_mean = np.mean(bm25_scores)
            dynamic_threshold = max(0.1, score_mean + 0.5 * score_std)
        else:
            dynamic_threshold = 0.1
        
        # Create hits with keyword scores above threshold
        hits = []
        for idx, score in enumerate(bm25_scores):
            if score > dynamic_threshold:
                hits.append({
                    'chunk_id': idx,
                    'score': float(score),
                    'text': data['chunks'][idx],
                    'meta': data.get('metadata', data.get('metadatas', []))[idx],
                    'search_type': 'keyword',
                    'search_confidence': float(score),
                    'search_details': {
                        'bm25_score': float(score),
                        'threshold_used': dynamic_threshold,
                        'method': 'bm25_fallback'
                    }
                })
        
        # Sort by score and take top_k
        hits.sort(key=lambda x: x['score'], reverse=True)
        hits = hits[:top_k]
        
        logger.info(f"BM25 fallback: {len(hits)} results (threshold: {dynamic_threshold:.3f})")
        
        # Apply grouping if requested
        if group_results:
            hits = apply_grouping_and_sorting(hits, sort_within_group)
        
        return hits
        
    except Exception as e:
        logger.error(f"BM25 fallback search error: {e}")
        return []

def classify_and_enhance_search_types_v2(hits, query, search_type, embedding_weight):
    """Enhanced search type classification with more detailed information."""
    enhanced_hits = []
    
    for hit in hits:
        enhanced_hit = hit.copy()
        
        # Set primary search type based on the search method used
        if search_type == 'semantic':
            enhanced_hit['search_type'] = 'semantic'
        elif search_type == 'keyword':
            enhanced_hit['search_type'] = 'keyword'
        else:  # hybrid
            # For hybrid, determine which component contributed more
            if 'semantic_score' in hit and 'bm25_score' in hit:
                semantic_contribution = hit['semantic_score'] * embedding_weight
                keyword_contribution = hit['bm25_score'] * (1 - embedding_weight)
                
                if semantic_contribution > keyword_contribution:
                    enhanced_hit['search_type'] = 'semantic'
                else:
                    enhanced_hit['search_type'] = 'keyword'
            else:
                enhanced_hit['search_type'] = 'hybrid'
        
        # Add search details for debugging/analysis
        enhanced_hit['search_details'] = {
            'primary_search_method': search_type,
            'embedding_weight': embedding_weight,
            'final_score': hit['score']
        }
        
        # Add any additional scoring details if available
        if 'semantic_score' in hit:
            enhanced_hit['search_details']['semantic_score'] = hit['semantic_score']
        if 'bm25_score' in hit:
            enhanced_hit['search_details']['bm25_score'] = hit['bm25_score']
        
        enhanced_hits.append(enhanced_hit)
    
    return enhanced_hits

# ---------- PDF Report Generation ----------

def generate_search_report(search_data: dict) -> io.BytesIO:
    """Generate PDF report of search results."""
    logger.info("Generating PDF search report")
    
    if not REPORTLAB_AVAILABLE:
        error_msg = "ReportLab not available"
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    
    try:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=1*inch, bottomMargin=1*inch)
        
        # Create custom styles
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=20,
            spaceAfter=30,
            textColor=HexColor('#2c3e50')
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            spaceBefore=20,
            textColor=HexColor('#34495e')
        )
        
        question_style = ParagraphStyle(
            'Question',
            parent=styles['Normal'],
            fontSize=12,
            spaceAfter=15,
            leftIndent=20,
            fontName='Helvetica-Bold',
            backColor=HexColor('#f8f9fa')
        )
        
        answer_style = ParagraphStyle(
            'Answer',
            parent=styles['Normal'],
            fontSize=12,
            spaceAfter=20,
            leftIndent=20,
            rightIndent=20,
            spaceBefore=10
        )
        
        reference_style = ParagraphStyle(
            'Reference',
            parent=styles['Normal'],
            fontSize=10,
            spaceAfter=15,
            leftIndent=30,
            rightIndent=20,
            borderWidth=1,
            borderColor=HexColor('#dee2e6'),
            borderPadding=10,
            backColor=HexColor('#ffffff')
        )
        
        source_style = ParagraphStyle(
            'Source',
            parent=styles['Normal'],
            fontSize=11,
            spaceAfter=15,
            leftIndent=30,
            fontName='Helvetica-Bold',
            textColor=HexColor('#007bff')
            
        )
        
        metadata_style = ParagraphStyle(
            'Metadata',
            parent=styles['Normal'],
            fontSize=11,
            spaceAfter=8,
            spaceBefore=5,
            textColor=HexColor('#495057')
        )
        
        # Build content
        content = []
        
        # Title
        content.append(Paragraph("PDF Search Results Report", title_style))
        content.append(Spacer(1, 20))
        
        # Metadata section
        content.append(Paragraph("Search Configuration", heading_style))
        
        timestamp = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        content.append(Paragraph(f"<b>Generated:</b> {timestamp}", metadata_style))
        
        if search_data.get('total_hits', 0) > 0:
            content.append(Paragraph(f"<b>Total References:</b> {search_data['total_hits']}", metadata_style))

        # Add search parameters section
        search_params = search_data.get('search_params', {})
        if search_params:
            content.append(Paragraph(f"<b>Results Returned:</b> {search_params.get('top_k', 'Not specified')}", metadata_style))
            content.append(Paragraph(f"<b>Embedding Weight:</b> {search_params.get('embedding_weight', 'Not specified')}", metadata_style))

            # Add grouping options
            group_results = search_params.get('group_results', True)
            group_text = "Yes - Grouped by document" if group_results else "No - Flat list by relevance"
            content.append(Paragraph(f"<b>Group Results:</b> {group_text}", metadata_style))

            if group_results:  # Only show sort option if grouping is enabled
                sort_option = search_params.get('sort_within_group', 'chunk_id')
                sort_text = {
                    'chunk_id': 'By document order',
                    'score': 'By relevance score', 
                    'none': 'No sorting'
                }.get(sort_option, sort_option)
                content.append(Paragraph(f"<b>Sort Within Groups:</b> {sort_text}", metadata_style))        

        # Add other search parameters if available
        if 'similarity_threshold' in search_data:
            threshold = search_data['similarity_threshold']
            content.append(Paragraph(f"<b>Similarity Threshold:</b> {threshold}", metadata_style))
        
        if 'max_results' in search_data:
            max_results = search_data['max_results']
            content.append(Paragraph(f"<b>Max Results:</b> {max_results}", metadata_style))
        
        content.append(Spacer(1, 30))
        
        # Question
        content.append(Paragraph("Question", heading_style))
        question_text = search_data.get('query', 'No question provided')
        content.append(Paragraph(f'"{question_text}"', question_style))
        content.append(Spacer(1, 20))
        
        # Answer
        content.append(Paragraph("Answer", heading_style))
        answer_text = search_data.get('answer', 'No answer available')
        # Escape HTML characters and preserve line breaks
        answer_text = answer_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        answer_text = answer_text.replace('\n', '<br/>')
        content.append(Paragraph(answer_text, answer_style))
        content.append(Spacer(1, 30))
        
        # References
        hits = search_data.get('hits', [])
        if hits:
            content.append(Paragraph(f"References ({len(hits)})", heading_style))
            content.append(Spacer(1, 15))
            
            for i, hit in enumerate(hits, 1):
                # Source name
                source_name = hit.get('source', 'Unknown Source')
                score = hit.get('score', 0.0)
                content.append(Paragraph(f"{i}. {source_name} (Score: {score:.3f})", source_style))
                
                # Add chunk information if available
                if 'chunk_id' in hit or 'page_number' in hit:
                    chunk_info = []
                    if 'chunk_id' in hit:
                        chunk_info.append(f"Chunk ID: {hit['chunk_id']}")
                    if 'page_number' in hit:
                        chunk_info.append(f"Page: {hit['page_number']}")
                    
                    chunk_info_text = " | ".join(chunk_info)
                    content.append(Paragraph(f"<i>{chunk_info_text}</i>", 
                                           ParagraphStyle('ChunkInfo', 
                                                        parent=styles['Normal'],
                                                        fontSize=9,
                                                        leftIndent=30,
                                                        textColor=HexColor('#6c757d'),
                                                        spaceAfter=8)))
                
                # Context text
                context_text = hit.get('full_context', hit.get('text_snippet', 'No context available'))
                # Escape HTML and limit length
                if len(context_text) > 2000:
                    context_text = context_text[:2000] + "..."
                context_text = context_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                context_text = context_text.replace('\n', '<br/>')
                
                content.append(Paragraph(context_text, reference_style))
                content.append(Spacer(1, 15))
                
                # Add page break after every 3 references to avoid crowding
                if i % 3 == 0 and i < len(hits):
                    content.append(PageBreak())
        else:
            content.append(Paragraph("References", heading_style))
            content.append(Paragraph("No references found.", styles['Normal']))
        
        # Footer
        content.append(Spacer(1, 30))
        content.append(Paragraph("---", styles['Normal']))
        content.append(Paragraph("This report was generated by the PDF Search Tool.", styles['Normal']))
        
        # Build PDF
        doc.build(content)
        buffer.seek(0)
        
        logger.info("PDF report generated successfully")
        return buffer
        
    except Exception as e:
        logger.error(f"Error generating PDF report: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise
    
# ========== REFRESH FUNCTIONALITY ==========

def clear_index(clear_uploaded_files=True):
    """Clear the current index and reset global state."""
    global INDEX_DATA, LAST_SEARCH_RESULTS
   
    logger.info(f"Clearing index and resetting global state (clear_files={clear_uploaded_files})")
   
    try:
        # Clear global variables
        INDEX_DATA = None
        LAST_SEARCH_RESULTS = None
       
        # Clear any temporary files if they exist
        temp_files = ['pdf_index.pkl']
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    logger.info(f"Removed temporary file: {temp_file}")
                except Exception as e:
                    logger.warning(f"Failed to remove temporary file {temp_file}: {e}")
       
        # Clear uploaded PDF files if requested
        if clear_uploaded_files and os.path.exists(UPLOAD_FOLDER):
            try:
                # Get list of files before deletion for logging
                files_to_delete = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
               
                if files_to_delete:
                    # Remove all PDF files from upload folder
                    for filename in files_to_delete:
                        file_path = os.path.join(UPLOAD_FOLDER, filename)
                        try:
                            os.remove(file_path)
                            logger.info(f"Removed uploaded file: {filename}")
                        except Exception as e:
                            logger.warning(f"Failed to remove uploaded file {filename}: {e}")
                   
                    logger.info(f"Cleared {len(files_to_delete)} uploaded PDF files")
                else:
                    logger.info("No uploaded PDF files to clear")
                   
            except Exception as e:
                logger.error(f"Error clearing uploaded files: {e}")
                # Don't return False here - partial success is still useful
       
        logger.info("Index cleared successfully")
        return True
       
    except Exception as e:
        logger.error(f"Error clearing index: {e}")
        return False

# ---------- Flask Routes ----------

@app.route('/')
def index():
    return render_template('index.html', api_prefix="/pdf-search")

@app.route('/local')
def local_index():
    print("hmm")
    return render_template('index.html', api_prefix="")

@app.route('/refresh-index-only', methods=['POST'])
def refresh_index_only():
    """Clear only the index but preserve uploaded PDF files."""
    logger.info("Refresh index only endpoint called")
    
    try:
        success = clear_index(clear_uploaded_files=False)
        
        if success:
            logger.info("Index-only refresh completed successfully")
            return jsonify({
                'message': 'Index cleared successfully. Uploaded PDF files were preserved. You can rebuild the index from existing files or upload new ones.',
                'success': True,
                'files_cleared': False
            })
        else:
            logger.error("Index-only refresh failed")
            return jsonify({
                'error': 'Failed to clear index',
                'success': False
            }), 500
            
    except Exception as e:
        logger.error(f"Error in refresh-index-only endpoint: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({
            'error': f'Index-only refresh failed: {str(e)}',
            'success': False
        }), 500

@app.route('/rebuild-from-existing', methods=['POST'])
def rebuild_from_existing():
    """Rebuild the index from existing uploaded PDF files."""
    global INDEX_DATA
    
    logger.info("Rebuild from existing files endpoint called")
    
    try:
        # Check if Azure OpenAI is configured
        if not client:
            error_msg = 'Azure OpenAI not configured. Please set AZURE_API_KEY and AZURE_ENDPOINT environment variables.'
            logger.error(error_msg)
            return jsonify({'error': error_msg, 'success': False}), 400
        
        # Check if upload folder exists and has PDF files
        if not os.path.exists(UPLOAD_FOLDER):
            return jsonify({
                'error': 'No uploaded files found. Please upload PDF files first.',
                'success': False
            }), 400
        
        # Get list of existing PDF files
        existing_files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
        
        if not existing_files:
            return jsonify({
                'error': 'No PDF files found in upload directory. Please upload PDF files first.',
                'success': False
            }), 400
        
        # Get configuration from request
        data = request.get_json() if request.is_json else {}
        chunk_size = int(data.get('chunk_size', 1000))
        chunk_overlap = int(data.get('chunk_overlap', 200))
        table_format = data.get('table_output_format', 'markdown')
        
        # Validate table format
        validated_table_format = 'html' if table_format == 'html' else 'markdown'
        
        # Validate configuration
        if chunk_size < 100 or chunk_size > 10000:
            return jsonify({
                'error': 'Chunk size must be between 100 and 10000',
                'success': False
            }), 400
        
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            return jsonify({
                'error': 'Chunk overlap must be between 0 and chunk_size',
                'success': False
            }), 400
        
        logger.info(f"Rebuilding index from {len(existing_files)} existing files")
        
        # Create filename to URL mapping for existing files
        filename_to_url = {}
        file_info = []
        
        for filename in existing_files:
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            pdf_url = f'/pdf/{filename}'
            
            # Map filename to URL for chunk metadata
            filename_to_url[filename] = pdf_url
            
            file_info.append({
                'original_name': filename,
                'stored_name': filename,
                'url': pdf_url,
                'size': os.path.getsize(file_path)
            })
        
        # Determine processing mode
        folder_mode = len(existing_files) > 1
        
        # Create config
        if folder_mode:
            cfg = Config(
                pdf_path=UPLOAD_FOLDER,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                table_output_format=validated_table_format
            )
        else:
            cfg = Config(
                pdf_path=os.path.join(UPLOAD_FOLDER, existing_files[0]),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                table_output_format=validated_table_format
            )
        
        # Build index with filename to URL mapping
        logger.info("Starting index rebuilding process...")
        INDEX_DATA = build_index_from_pdfs(cfg, folder_mode=folder_mode, filename_to_url=filename_to_url)
        
        # Store file metadata in INDEX_DATA
        if 'metadata' not in INDEX_DATA:
            INDEX_DATA['metadata'] = {}
        INDEX_DATA['metadata']['uploaded_files'] = file_info
        
        logger.info("Index rebuilding completed successfully")
        
        return jsonify({
            'message': f'Successfully rebuilt index from {len(existing_files)} existing PDF(s)',
            'files': file_info,
            'total_chunks': len(INDEX_DATA['chunks']),
            'success': True,
            'config': {
                'chunk_size': chunk_size,
                'chunk_overlap': chunk_overlap,
                'embedding_model': cfg.embedding_deployment,
                'chat_model': cfg.chat_deployment,
                'table_output_format': validated_table_format
            }
        })
        
    except Exception as e:
        logger.error(f"Error rebuilding from existing files: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({
            'error': f'Rebuild failed: {str(e)}',
            'success': False
        }), 500

@app.route('/refresh', methods=['POST'])
def refresh_index():
    """Clear the current index and reset the application state."""
    logger.info("Refresh index endpoint called")
   
    try:
        # Get optional parameters from request
        data = request.get_json() if request.is_json else {}
        clear_files = data.get('clear_files', True)  # Default to clearing files
       
        success = clear_index(clear_uploaded_files=clear_files)
       
        if success:
            message = 'Index cleared successfully.'
            if clear_files:
                message += ' All uploaded PDF files have been removed.'
            else:
                message += ' Uploaded PDF files were preserved.'
            message += ' You can now upload new documents.'
           
            logger.info("Index refresh completed successfully")
            return jsonify({
                'message': message,
                'success': True,
                'files_cleared': clear_files
            })
        else:
            logger.error("Index refresh failed")
            return jsonify({
                'error': 'Failed to clear index completely',
                'success': False
            }), 500
           
    except Exception as e:
        logger.error(f"Error in refresh endpoint: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({
            'error': f'Refresh failed: {str(e)}',
            'success': False
        }), 500

from werkzeug.utils import secure_filename

# Add these constants at the top of your file
UPLOAD_FOLDER = 'uploaded_pdfs'
ALLOWED_EXTENSIONS = {'pdf'}

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    """Check if file has allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_safe_filename(filename):
    """Generate a safe filename with timestamp to avoid conflicts."""
    # Get secure filename
    safe_name = secure_filename(filename)
    
    # Add timestamp to avoid filename conflicts
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name, ext = os.path.splitext(safe_name)
    return f"{name}_{timestamp}{ext}"

@app.route('/debug-files', methods=['GET'])
def debug_files():
    """Debug endpoint to check what files are in the upload directory."""
    try:
        all_files = os.listdir(UPLOAD_FOLDER)
        pdf_files = [f for f in all_files if allowed_file(f)]
        
        return jsonify({
            'upload_folder': UPLOAD_FOLDER,
            'folder_exists': os.path.exists(UPLOAD_FOLDER),
            'all_files': all_files,
            'pdf_files': pdf_files,
            'allowed_extensions': list(ALLOWED_EXTENSIONS)
        })
    except Exception as e:
        return jsonify({
            'error': str(e),
            'upload_folder': UPLOAD_FOLDER,
            'folder_exists': os.path.exists(UPLOAD_FOLDER)
        })
@app.route('/upload', methods=['POST'])
def upload_pdfs():
    """Upload PDF file(s) and build the search index."""
    global INDEX_DATA
    
    logger.info("Upload endpoint called")
    
    try:
        # Check if Azure OpenAI is configured
        if not client:
            error_msg = 'Azure OpenAI not configured. Please set AZURE_API_KEY and AZURE_ENDPOINT environment variables.'
            logger.error(error_msg)
            return jsonify({'error': error_msg}), 400
        
        files = request.files.getlist('files')
        logger.info(f"Received {len(files)} files for upload")
        
        if not files or all(f.filename == '' for f in files):
            logger.warning("No files provided in upload request")
            return jsonify({'error': 'No files selected'}), 400
        
        # Validate file types
        valid_files = [f for f in files if f and allowed_file(f.filename)]
        logger.info(f"Valid PDF files: {len(valid_files)}")
        
        if not valid_files:
            logger.warning("No valid PDF files in upload")
            return jsonify({'error': 'No valid PDF files uploaded'}), 400
        
        # Get configuration from form
        try:
            chunk_size = int(request.form.get('chunk_size', 1000))
            chunk_overlap = int(request.form.get('chunk_overlap', 200))
            raw_table_format = request.form.get('table_output_format', 'markdown')
            if raw_table_format == 'html':
                validated_table_format = 'html'
            else:
                validated_table_format = 'markdown'

            logger.info(f"Upload config: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, table_format={validated_table_format}")
        except ValueError as e:
            logger.error(f"Invalid configuration values: {e}")
            return jsonify({'error': 'Invalid chunk size or overlap values'}), 400
        
        if chunk_size < 100 or chunk_size > 10000:
            logger.warning(f"Invalid chunk_size: {chunk_size}")
            return jsonify({'error': 'Chunk size must be between 100 and 10000'}), 400
        
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            logger.warning(f"Invalid chunk_overlap: {chunk_overlap}")
            return jsonify({'error': 'Chunk overlap must be between 0 and chunk_size'}), 400
        
        # Save uploaded files to permanent storage
        saved_files = []
        file_paths = []
        file_info = []  # Store file info for response
        
        for file in valid_files:
            try:
                # Generate safe filename with timestamp
                safe_filename = get_safe_filename(file.filename)
                file_path = os.path.join(UPLOAD_FOLDER, safe_filename)
                
                # Save file to permanent location
                file.save(file_path)
                
                saved_files.append(safe_filename)
                file_paths.append(file_path)
                file_info.append({
                    'original_name': file.filename,
                    'stored_name': safe_filename,
                    'url': f'/pdf/{safe_filename}',  # URL to access the PDF
                    'size': os.path.getsize(file_path)
                })
                
                logger.info(f"Permanently saved file: {safe_filename}")
            except Exception as e:
                logger.error(f"Error saving file {file.filename}: {e}")
                continue
        
        if not saved_files:
            logger.error("Failed to save any PDF files")
            return jsonify({'error': 'Failed to save any PDF files'}), 400
        
        # Create temporary directory for processing (if needed by your build_index_from_pdfs function)
        temp_dir = tempfile.mkdtemp()
        logger.info(f"Created temporary directory for processing: {temp_dir}")
        
        try:
            # Determine processing mode
            folder_mode = len(saved_files) > 1
            logger.info(f"Processing mode: {'folder' if folder_mode else 'single'}")

            # Create config - use permanent paths or temp based on your build_index_from_pdfs requirements
            if folder_mode:
                # If your function needs all files in one directory, copy to temp
                for file_path in file_paths:
                    shutil.copy2(file_path, temp_dir)
                
                cfg = Config(
                    pdf_path=temp_dir,  # Use temp dir for processing
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    table_output_format=validated_table_format
                )
                logger.info(f"Processing {len(saved_files)} files in folder mode")
            else:
                # For single file, you can use the permanent path directly
                cfg = Config(
                    pdf_path=file_paths[0],  # Use permanent path
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    table_output_format=validated_table_format
                )
                logger.info(f"Processing single file: {file_paths[0]}")
            
            # Build index
            logger.info("Starting index building process...")
            INDEX_DATA = build_index_from_pdfs(cfg, folder_mode=folder_mode)
            
            # Store file metadata in INDEX_DATA for later reference
            if 'metadata' not in INDEX_DATA:
                INDEX_DATA['metadata'] = {}
            INDEX_DATA['metadata']['uploaded_files'] = file_info
            
            logger.info("Index building completed successfully")
            
            return jsonify({
                'message': f'Successfully processed {len(saved_files)} PDF(s)',
                'files': file_info,  # Return detailed file info including URLs
                'total_chunks': len(INDEX_DATA['chunks']),
                'config': {
                    'chunk_size': chunk_size,
                    'chunk_overlap': chunk_overlap,
                    'embedding_model': cfg.embedding_deployment,
                    'chat_model': cfg.chat_deployment
                }
            })
            
        finally:
            # Clean up temporary processing directory
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
                logger.info(f"Cleaned up temporary processing directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory: {e}")
            
    except Exception as e:
        logger.error(f"Upload error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/pdf/<filename>')
def serve_pdf(filename):
    """Serve uploaded PDF files."""
    try:
        # Security check: ensure filename is safe
        safe_filename = secure_filename(filename)
        if safe_filename != filename:
            logger.warning(f"Unsafe filename access attempt: {filename}")
            abort(404)
        
        file_path = os.path.join(UPLOAD_FOLDER, safe_filename)
        
        # Check if file exists
        if not os.path.exists(file_path):
            logger.warning(f"PDF file not found: {safe_filename}")
            abort(404)
        
        # Check file extension
        if not allowed_file(safe_filename):
            logger.warning(f"Non-PDF file access attempt: {safe_filename}")
            abort(404)
        
        logger.info(f"Serving PDF file: {safe_filename}")
        return send_file(file_path, as_attachment=False, mimetype='application/pdf')
        
    except Exception as e:
        logger.error(f"Error serving PDF {filename}: {e}")
        abort(500)

@app.route('/list-files', methods=['GET'])
def list_uploaded_files():
    """List all uploaded PDF files with their metadata."""
    try:
        if not os.path.exists(UPLOAD_FOLDER):
            return jsonify({
                'files': [],
                'total': 0,
                'success': True
            })
        
        # Get list of existing PDF files
        existing_files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
        
        file_list = []
        total_size = 0
        
        for filename in existing_files:
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            try:
                stat_info = os.stat(file_path)
                file_size = stat_info.st_size
                modified_time = datetime.fromtimestamp(stat_info.st_mtime).isoformat()
                
                file_info = {
                    'filename': filename,
                    'original_name': filename,  # For consistency with upload response
                    'stored_name': filename,
                    'url': f'/pdf/{filename}',
                    'size': file_size,
                    'size_readable': format_file_size(file_size),
                    'modified': modified_time
                }
                
                file_list.append(file_info)
                total_size += file_size
                
            except Exception as e:
                logger.warning(f"Error getting stats for file {filename}: {e}")
                continue
        
        # Sort files by modification time (newest first)
        file_list.sort(key=lambda x: x['modified'], reverse=True)
        
        return jsonify({
            'files': file_list,
            'total': len(file_list),
            'total_size': total_size,
            'total_size_readable': format_file_size(total_size),
            'success': True
        })
        
    except Exception as e:
        logger.error(f"Error listing files: {e}")
        return jsonify({
            'error': f'Failed to list files: {str(e)}',
            'success': False
        }), 500

def format_file_size(size_bytes):
    """Convert bytes to human readable format."""
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB"]
    import math
    i = int(math.floor(math.log(size_bytes, 1024)))
    p = math.pow(1024, i)
    s = round(size_bytes / p, 2)
    return f"{s} {size_names[i]}"

@app.route('/delete-pdf/<filename>', methods=['DELETE'])
def delete_pdf(filename):
    """Delete an uploaded PDF file."""
    try:
        # Security check
        safe_filename = secure_filename(filename)
        if safe_filename != filename:
            logger.warning(f"Unsafe filename deletion attempt: {filename}")
            abort(404)
        
        file_path = os.path.join(UPLOAD_FOLDER, safe_filename)
        
        if not os.path.exists(file_path):
            logger.warning(f"PDF file not found for deletion: {safe_filename}")
            return jsonify({'error': 'File not found'}), 404
        
        if not allowed_file(safe_filename):
            logger.warning(f"Non-PDF file deletion attempt: {safe_filename}")
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Delete the file
        os.remove(file_path)
        logger.info(f"Deleted PDF file: {safe_filename}")
        
        return jsonify({'message': f'Successfully deleted {safe_filename}'})
        
    except Exception as e:
        logger.error(f"Error deleting PDF {filename}: {e}")
        return jsonify({'error': 'Failed to delete file'}), 500
      
@app.route('/download_results', methods=['POST'])
def download_results():
    """Download search results as PDF."""
    global LAST_SEARCH_RESULTS
    
    logger.info("Download results endpoint called")
    
    if not REPORTLAB_AVAILABLE:
        error_msg = 'ReportLab not installed. Please install: pip install reportlab'
        logger.error(error_msg)
        return jsonify({'error': error_msg}), 400
    
    if not LAST_SEARCH_RESULTS:
        logger.warning("No search results available for download")
        return jsonify({'error': 'No search results available for download. Please perform a search first.'}), 400
    
    try:
        # Generate PDF report
        logger.info("Generating PDF report...")
        pdf_buffer = generate_search_report(LAST_SEARCH_RESULTS)
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pdf_search_results_{timestamp}.pdf"
        
        logger.info(f"PDF report generated: {filename}")
        
        return send_file(
            pdf_buffer,
            as_attachment=True,
            download_name=filename,
            mimetype='application/pdf'
        )
        
    except Exception as e:
        logger.error(f"Download error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': f'Failed to generate PDF: {str(e)}'}), 500

@app.route('/query', methods=['POST'])
def query_documents():
    """Enhanced query endpoint with search type support and better error handling."""
    global INDEX_DATA, LAST_SEARCH_RESULTS
    
    logger.info("Query endpoint called")
    
    try:
        # Validate indexed data
        if not INDEX_DATA:
            logger.warning("Query attempted without indexed documents")
            return jsonify({
                'error': 'No documents indexed. Please upload PDFs first.'
            }), 400
        
        # Validate request
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Invalid JSON in request body'}), 400
            
        if 'query' not in data:
            return jsonify({'error': 'Query parameter is required'}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({'error': 'Query cannot be empty'}), 400
        
        # Extract and validate parameters
        top_k = data.get('top_k', 5)
        if not isinstance(top_k, int) or top_k <= 0:
            return jsonify({'error': 'top_k must be a positive integer'}), 400
        
        # Handle search type parameter
        search_type = data.get('search_type', 'hybrid').lower()
        if search_type not in ['hybrid', 'semantic', 'keyword']:
            return jsonify({'error': 'search_type must be one of: hybrid, semantic, keyword'}), 400
        
        # Handle embedding weight (only used for hybrid search)
        embedding_weight = data.get('embedding_weight', 0.7)
        if not isinstance(embedding_weight, (int, float)) or not 0 <= embedding_weight <= 1:
            return jsonify({'error': 'embedding_weight must be between 0 and 1'}), 400
        
        # For non-hybrid searches, adjust embedding weight accordingly
        if search_type == 'semantic':
            embedding_weight = 1.0  # Pure semantic search
        elif search_type == 'keyword':
            embedding_weight = 0.0  # Pure keyword search
        
        logger.info(f"Processing query: '{query[:100]}...' (top_k={top_k}, search_type={search_type}, embedding_weight={embedding_weight})")
        
        # Update configuration
        cfg = INDEX_DATA['cfg']
        cfg.top_k = top_k
        
        # Perform search based on type
        group_results = data.get('group_results', True)
        sort_within_group = data.get('sort_within_group', 'chunk_id')
        
        logger.info(f"Starting {search_type} search...")
        
        if search_type == 'semantic':
            hits = semantic_search_only(
                query=query, 
                data=INDEX_DATA, 
                top_k=top_k,
                group_results=group_results,
                sort_within_group=sort_within_group
            )
        elif search_type == 'keyword':
            hits = keyword_search_only(
                query=query, 
                data=INDEX_DATA, 
                top_k=top_k,
                group_results=group_results,
                sort_within_group=sort_within_group
            )
        else:  # hybrid
            hits = hybrid_search_call_with_grouping(
                query=query, 
                data=INDEX_DATA, 
                top_k=top_k,
                embedding_weight=embedding_weight,
                group_results=group_results,
                sort_within_group=sort_within_group,
                use_rrf=True
            )
        
        # Handle no results case
        if not hits:
            logger.info("No search hits found")
            result_data = {
                'query': query,
                'answer': 'This document does not contain the answer.',
                'hits': [],
                'grouped_hits': [],
                'total_hits': 0,
                'supported': False,
                'search_type_summary': {
                    'semantic': 0,
                    'keyword': 0,
                    'hybrid': 0,
                    'total': 0
                },
                'search_params': {
                    'search_type': search_type,
                    'embedding_weight': embedding_weight
                }
            }
            LAST_SEARCH_RESULTS = result_data
            return jsonify({
                'answer': result_data['answer'],
                'hits': result_data['hits'],
                'grouped_hits': result_data['grouped_hits'],
                'search_type_summary': result_data['search_type_summary'],
                'search_params': result_data['search_params']
            })
        
        # Enhance hits with search type classification
        enhanced_hits_with_types = classify_and_enhance_search_types_v2(
            hits, query, search_type, embedding_weight
        )
        
        # Synthesize answer
        logger.info("Synthesizing answer with LLM...")
        try:
            answer, supported = synthesize_answer(enhanced_hits_with_types, query, cfg)
        except Exception as e:
            logger.error(f"Answer synthesis failed: {e}")
            answer = "Unable to generate answer due to processing error."
            supported = False
        
        # Group hits by document source
        def group_hits_by_document(hits, sort_within_group='chunk_id'):
            """Group hits by document source while preserving individual chunk information."""
            document_groups = {}
            search_type_counts = {'semantic': 0, 'keyword': 0, 'hybrid': 0}

            for hit in hits:
                source = hit['meta'].get('source', 'Unknown')
                hit_search_type = hit.get('search_type', search_type)

                # Count search types for summary
                if hit_search_type in search_type_counts:
                    search_type_counts[hit_search_type] += 1

                # Add page number if available in metadata
                page_number = hit.get('meta', {}).get('page_number')

                # Create chunk info
                chunk_info = {
                    'chunk_id': hit['chunk_id'],
                    'score': round(hit['score'], 4),
                    'text_snippet': hit['meta'].get('text_snippet', hit['text'][:200] + '...'),
                    'search_type': hit_search_type,
                    'search_confidence': hit.get('search_confidence', 0.0),
                    'page_number': page_number,
                    'full_context': hit['text'],
                    'search_details': hit.get('search_details', {})
                }

                if source not in document_groups:
                    document_groups[source] = {
                        'source': source,
                        'display_name': source.split('/')[-1].split('\\')[-1],  # Get just filename
                        'chunks': [],
                        'best_score': hit['score'],  # Track the best score for this document
                        'chunk_count': 0,
                        'avg_score': 0,
                        'search_types': set()
                    }

                # Add chunk to document group
                document_groups[source]['chunks'].append(chunk_info)
                document_groups[source]['search_types'].add(hit_search_type)

                # Update best score if this chunk has a higher score
                if hit['score'] > document_groups[source]['best_score']:
                    document_groups[source]['best_score'] = hit['score']

            # Calculate averages and finalize groups
            grouped_hits = []
            for source, group in document_groups.items():
                group['chunk_count'] = len(group['chunks'])
                group['avg_score'] = sum(chunk['score'] for chunk in group['chunks']) / group['chunk_count']
                group['best_score'] = round(group['best_score'], 4)
                group['avg_score'] = round(group['avg_score'], 4)
                group['search_types'] = list(group['search_types'])

                # FIXED: Sort chunks within each document based on the sort_within_group parameter
                if sort_within_group == 'chunk_id':
                    # Sort by document order (chunk 1, 2, 3, etc.)
                    group['chunks'].sort(key=lambda x: x['chunk_id'])
                elif sort_within_group == 'score':
                    # Sort by relevance score (highest first)
                    group['chunks'].sort(key=lambda x: x['score'], reverse=True)
                # If sort_within_group == 'none', leave chunks in their original order

                grouped_hits.append(group)

            # Sort document groups by best score (highest first)
            grouped_hits.sort(key=lambda x: x['best_score'], reverse=True)

            return grouped_hits, search_type_counts
        # Group the enhanced hits
        grouped_hits, search_type_counts = group_hits_by_document(enhanced_hits_with_types)
        
        # Prepare individual response hits for backward compatibility
        response_hits = []
        enhanced_hits = []
        
        for group in grouped_hits:
            for chunk in group['chunks']:
                # Response hit (minimal data)
                response_hit = {
                    'score': chunk['score'],
                    'text_snippet': chunk['text_snippet'],
                    'source': group['source'],
                    'chunk_id': chunk['chunk_id'],
                    'search_type': chunk['search_type'],
                    'search_confidence': chunk['search_confidence'],
                    'page_number': chunk['page_number']
                }
                response_hits.append(response_hit)
                
                # Enhanced hit (full data for download)
                enhanced_hit = response_hit.copy()
                enhanced_hit['full_context'] = chunk['full_context']
                enhanced_hit['search_details'] = chunk['search_details']
                enhanced_hits.append(enhanced_hit)
        
        # Create search type summary
        search_type_summary = {
            'semantic': search_type_counts['semantic'],
            'keyword': search_type_counts['keyword'], 
            'hybrid': search_type_counts['hybrid'],
            'total': len(enhanced_hits_with_types)
        }
        
        # Store results for download
        LAST_SEARCH_RESULTS = {
            'query': query,
            'answer': answer,
            'hits': enhanced_hits,
            'grouped_hits': grouped_hits,
            'total_hits': len(hits),
            'supported': supported,
            'search_type_summary': search_type_summary,
            'search_params': {
                'search_type': search_type,
                'top_k': top_k,
                'embedding_weight': embedding_weight,
                'group_results': group_results,
                'sort_within_group': sort_within_group
            }
        }
        
        logger.info(f"Query completed: {len(hits)} hits, supported={supported}")
        logger.info(f"Search type distribution: {search_type_summary}")
        logger.info(f"Grouped into {len(grouped_hits)} documents")
        
        return jsonify({
            'answer': answer,
            'hits': response_hits,  # Keep for backward compatibility
            'grouped_hits': grouped_hits,  # New grouped format
            'total_hits': len(hits),
            'supported': supported,
            'search_type_summary': search_type_summary,
            'search_params': {
                'search_type': search_type,
                'top_k': top_k,
                'embedding_weight': embedding_weight
            }
        })
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        return jsonify({'error': str(e)}), 400
        
    except Exception as e:
        logger.error(f"Unexpected query error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({
            'error': 'An unexpected error occurred while processing your query.'
        }), 500
        
@app.route('/get_context', methods=['POST'])
def get_context():
    """Get context that mirrors what's sent to the LLM."""
    global INDEX_DATA, LAST_SEARCH_RESULTS
   
    logger.debug("Get context endpoint called")
   
    try:
        if not INDEX_DATA:
            logger.warning("Context requested without indexed documents")
            return jsonify({'error': 'No documents indexed'}), 400
           
        data = request.get_json()
        if not data or 'source' not in data:
            logger.warning("Context request missing required parameters")
            return jsonify({'error': 'Source is required'}), 400
           
        source = data['source']
        chunk_id = data.get('chunk_id')
        context_type = data.get('context_type', 'chunk')
       
        logger.debug(f"Getting context for source: {source}, chunk_id: {chunk_id}, type: {context_type}")
       
        # Extract filename from source path
        filename = source.replace('\\', '/').split('/')[-1]
       
        if chunk_id is not None:
            # Single chunk context 
            if chunk_id < 0 or chunk_id >= len(INDEX_DATA['chunks']):
                logger.warning(f"Invalid chunk_id: {chunk_id}")
                return jsonify({'error': 'Invalid chunk ID'}), 400

            chunk_text = INDEX_DATA['chunks'][chunk_id]
            metadata = INDEX_DATA['metadatas'][chunk_id]

            # Find the position of this chunk within its document for LLM-style labeling
            document_chunks = []
            for i, (chunk, meta) in enumerate(zip(INDEX_DATA['chunks'], INDEX_DATA['metadatas'])):
                if meta.get('source') == source:
                    document_chunks.append((i, chunk, meta))  # (global_id, text, metadata)

            # Sort by global chunk_id (i) to match document order
            document_chunks.sort(key=lambda x: x[0])

            # Find the document-relative position of the requested chunk
            chunk_position = None
            for pos, (idx, _, _) in enumerate(document_chunks, 1):  # 1-based indexing
                if idx == chunk_id:
                    chunk_position = pos
                    break
                
            # FIXED: Use document-relative position in display
            if chunk_position:
                llm_style_label = f"[CHUNK {chunk_position} of {filename}]"
                chunk_display_id = chunk_position  # Show document-relative ID
            else:
                llm_style_label = f"[CHUNK from {filename}]"
                chunk_display_id = "?"

            llm_style_context = f"{llm_style_label} {chunk_text}"

            return jsonify({
                'full_text': chunk_text,
                'llm_context': llm_style_context,
                'source': source,
                'chunk_id': chunk_display_id,  # FIXED: Use document-relative ID for display
                'global_chunk_id': chunk_id,   # Keep global ID for reference
                'chunk_position': chunk_position,
                'total_chunks_in_doc': len(document_chunks),
                'chunk_info': f"Chunk {chunk_display_id} from {filename} (Position {chunk_position}/{len(document_chunks)})",
                'context_type': 'chunk',
                'metadata': metadata
            })
        
        else:
            # Document context
            document_chunks = []
            for i, (chunk, meta) in enumerate(zip(INDEX_DATA['chunks'], INDEX_DATA['metadatas'])):
                if meta.get('source') == source:
                    document_chunks.append({
                        'global_chunk_id': i,  # Keep global ID for reference
                        'chunk_id': i,  # This will be updated to document-relative ID
                        'text': chunk,
                        'metadata': meta,
                        'page_number': meta.get('page_number'),
                        'text_snippet': chunk[:200] + '...' if len(chunk) > 200 else chunk
                    })

            if not document_chunks:
                logger.warning(f"No chunks found for source: {source}")
                return jsonify({'error': 'No chunks found for this document'}), 404

            # Sort by global chunk_id to maintain document order
            document_chunks.sort(key=lambda x: x['global_chunk_id'])

            # FIXED: Update chunk_id to be document-relative (1, 2, 3, etc.)
            for idx, chunk in enumerate(document_chunks, 1):
                chunk['chunk_id'] = idx  # Document-relative numbering starting from 1

            # Build LLM-style context for the entire document
            llm_context_parts = [f"[DOCUMENT {filename}]"]
            for chunk in document_chunks:
                # Use document-relative numbering in LLM context
                llm_context_parts.append(f"[CHUNK {chunk['chunk_id']} of {filename}] {chunk['text']}")
            llm_context_parts.append("")  # Empty line after document

            full_llm_context = "\n".join(llm_context_parts)

            # Get related search chunks if available - also fix their numbering
            related_chunks = []
            if LAST_SEARCH_RESULTS and 'grouped_hits' in LAST_SEARCH_RESULTS:
                for group in LAST_SEARCH_RESULTS['grouped_hits']:
                    if group['source'] == source:
                        # Convert global chunk IDs to document-relative chunk IDs
                        related_chunks = []
                        for chunk in group['chunks']:
                            global_id = chunk['chunk_id']
                            # Find the document-relative position
                            for doc_chunk in document_chunks:
                                if doc_chunk['global_chunk_id'] == global_id:
                                    # Create a copy with document-relative chunk_id
                                    related_chunk = chunk.copy()
                                    related_chunk['chunk_id'] = doc_chunk['chunk_id']  # Document-relative
                                    related_chunks.append(related_chunk)
                                    break
                        break

            return jsonify({
                'source': source,
                'display_name': filename,
                'chunks': document_chunks,
                'llm_context': full_llm_context,
                'total_chunks': len(document_chunks),
                'related_search_chunks': related_chunks,
                'context_type': 'document',
                'chunk_info': f"All chunks from {filename} ({len(document_chunks)} chunks)"
            })      
       
    except Exception as e:
        logger.error(f"Context error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500
           
@app.route('/status', methods=['GET'])
def get_status():
    """Get the current index status."""
    global INDEX_DATA
    
    logger.debug("Status endpoint called")
    
    try:
        # Check Azure OpenAI configuration
        azure_configured = bool(client)
        
        if not INDEX_DATA:
            logger.debug("No index data available")
            return jsonify({
                'indexed': False,
                'message': 'No documents indexed',
                'azure_configured': azure_configured,
                'vector_backend': 'FAISS' if USE_FAISS else 'Sklearn',
                'deployments': {
                    'embedding': EMBEDDING_DEPLOYMENT,
                    'chat': CHAT_DEPLOYMENT
                },
                'download_available': REPORTLAB_AVAILABLE
            })
        
        sources = list(set(meta.get('source', 'Unknown') for meta in INDEX_DATA['metadatas']))
        logger.debug(f"Status check: {len(INDEX_DATA['chunks'])} chunks, {len(sources)} sources")
        
        return jsonify({
            'indexed': True,
            'total_chunks': len(INDEX_DATA['chunks']),
            'config': {
                'chunk_size': INDEX_DATA['cfg'].chunk_size,
                'chunk_overlap': INDEX_DATA['cfg'].chunk_overlap,
                'top_k': INDEX_DATA['cfg'].top_k,
                'similarity_threshold': INDEX_DATA['cfg'].similarity_threshold
            },
            'vector_backend': 'FAISS' if USE_FAISS else 'Sklearn',
            'azure_configured': azure_configured,
            'deployments': {
                'embedding': INDEX_DATA['cfg'].embedding_deployment,
                'chat': INDEX_DATA['cfg'].chat_deployment
            },
            'sources': sources,
            'download_available': REPORTLAB_AVAILABLE,
            'created_at': INDEX_DATA.get('created_at', 'Unknown')
        })
        
    except Exception as e:
        logger.error(f"Status error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    logger.debug("Health check endpoint called")
    
    try:
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'azure_configured': bool(client),
            'vector_backend': 'FAISS' if USE_FAISS else 'Sklearn',
            'indexed': bool(INDEX_DATA),
            'download_available': REPORTLAB_AVAILABLE,
            'logging_active': True
        })
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500

@app.errorhandler(413)
def too_large(e):
    logger.warning(f"File too large error: {request.remote_addr}")
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Internal server error: {e}")
    return jsonify({'error': 'Internal server error occurred.'}), 500

@app.errorhandler(404)
def not_found(e):
    logger.warning(f"404 error: {request.method} {request.path} from {request.remote_addr}")
    return jsonify({'error': 'Endpoint not found.'}), 404

if __name__ == '__main__':
    logger.info("=" * 50)
    logger.info("PDF Search Flask App Starting")
    logger.info("=" * 50)
    
    print("PDF Search Flask App (With Download Feature, Logging & Refresh)")
    print("===============================================================")
    print("Environment check:")
    print(f"Azure OpenAI API Key: {'✓ Set' if AZURE_API_KEY else '✗ Missing'}")
    print(f"Azure OpenAI Endpoint: {'✓ Set' if AZURE_ENDPOINT else '✗ Missing'}")
    print(f"Embedding Deployment: {'✓ Set' if EMBEDDING_DEPLOYMENT else '✗ Missing (using default)'}")
    print(f"Chat Deployment: {'✓ Set' if CHAT_DEPLOYMENT else '✗ Missing (using default)'}")
    print(f"Vector Backend: {'FAISS' if USE_FAISS else 'Sklearn NearestNeighbors'}")
    print(f"PDF Generation: {'✓ Available' if REPORTLAB_AVAILABLE else '✗ Missing (pip install reportlab)'}")
    print(f"Logging Directory: logs/")
    
    logger.info(f"Azure OpenAI configured: {bool(client)}")
    logger.info(f"Vector backend: {'FAISS' if USE_FAISS else 'Sklearn'}")
    logger.info(f"PDF generation available: {REPORTLAB_AVAILABLE}")
    
    if not (AZURE_API_KEY and AZURE_ENDPOINT):
        warning_msg = "Azure OpenAI credentials not configured! Set AZURE_API_KEY and AZURE_ENDPOINT environment variables."
        print(f"\n⚠️  WARNING: {warning_msg}")
        print("   Set these environment variables:")
        print("   export AZURE_API_KEY='your-api-key'")
        print("   export AZURE_ENDPOINT='https://your-resource.openai.azure.com/'")
        print("   export EMBEDDING_DEPLOYMENT='your-embedding-deployment'")
        print("   export CHAT_DEPLOYMENT='your-chat-deployment'")
        print("\n   The web interface will still load but uploads will fail.")
        logger.warning(warning_msg)
    else:
        success_msg = "Azure OpenAI configured successfully"
        print(f"\n✓ {success_msg}")
        logger.info(success_msg)
    
    if not REPORTLAB_AVAILABLE:
        info_msg = "ReportLab not installed - download feature disabled. Install with: pip install reportlab"
        print(f"\n⚠️  INFO: {info_msg}")
        logger.info(info_msg)
    else:
        success_msg = "PDF download feature available"
        print(f"\n✓ {success_msg}")
        logger.info(success_msg)
    
    print("\nLog files:")
    print("  - logs/pdf_search_app.log (main application log)")
    print("  - logs/pdf_search_errors.log (errors only)")
    print("  - logs/requests.log (HTTP requests)")
    
    print("\nStarting Flask server on http://0.0.0.0:5002")
    print("Press Ctrl+C to stop the server")
    
    logger.info("Flask server starting on http://0.0.0.0:5002")
    
    try:
        app.run(debug=False, host='0.0.0.0', port=5002)
    except KeyboardInterrupt:
        logger.info("Server shutdown requested by user")
        print("\nServer stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        print(f"\nServer error: {e}")
    finally:
        logger.info("Application shutdown complete")