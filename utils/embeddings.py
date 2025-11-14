"""Embedding utilities for RAG system"""

from sentence_transformers import SentenceTransformer
import numpy as np
import logging

logger = logging.getLogger(__name__)

_model = None

def load_embeddings(model_name: str = 'all-MiniLM-L6-v2'):
    """Load the embedding model"""
    global _model
    try:
        logger.info(f"Loading embedding model: {model_name}")
        _model = SentenceTransformer(model_name)
        logger.info("✓ Model loaded successfully")
        return _model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def get_embedding(text: str) -> np.ndarray:
    """Get embedding for a single text"""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_embeddings() first.")
    return _model.encode([text], convert_to_numpy=True)[0]

def get_embeddings(texts: list) -> np.ndarray:
    """Get embeddings for multiple texts"""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_embeddings() first.")
    return _model.encode(texts, convert_to_numpy=True)