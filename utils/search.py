"""Search utilities for RAG system"""

import faiss
import numpy as np
import logging
from typing import List, Tuple
from .embeddings import get_embedding

logger = logging.getLogger(__name__)

_index = None
_chunks = None

def load_index(index_path: str, chunks_path: str):
    """Load FAISS index and document chunks"""
    global _index, _chunks
    try:
        logger.info(f"Loading FAISS index from {index_path}")
        _index = faiss.read_index(index_path)
        logger.info(f"✓ Index loaded with {_index.ntotal} vectors")
        
        logger.info(f"Loading chunks from {chunks_path}")
        _chunks = np.load(chunks_path, allow_pickle=True)
        logger.info(f"✓ Loaded {len(_chunks)} chunks")
    except Exception as e:
        logger.error(f"Error loading index/chunks: {e}")
        raise

def search_similar_documents(query: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """Search for similar documents"""
    if _index is None or _chunks is None:
        raise RuntimeError("Index not loaded. Call load_index() first.")
    
    # Get query embedding
    query_embedding = get_embedding(query)
    query_embedding = np.array([query_embedding])
    
    # Search
    D, I = _index.search(query_embedding, k=top_k)
    
    # Return results with distances
    results = [(str(_chunks[i]), float(D[0][idx])) for idx, i in enumerate(I[0])]
    return results