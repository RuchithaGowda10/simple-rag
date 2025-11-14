from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG API", version="1.0", description="Retrieval-Augmented Generation API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
model = None
index = None
chunks = None

@app.on_event("startup")
async def startup_event():
    global model, index, chunks
    try:
        logger.info("Loading embedding model...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("Loading FAISS index...")
        index = faiss.read_index('data/faiss.index')
        logger.info("Loading document chunks...")
        chunks = np.load('data/chunks.npy', allow_pickle=True)
        logger.info("✓ All models loaded successfully!")
    except FileNotFoundError as e:
        logger.error(f"Error: Data files not found. Run ingest.py first. {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise

@app.get("/")
def root():
    return {
        "message": "RAG API is running",
        "status": "healthy",
        "endpoints": {
            "/health": "Health check",
            "/ask": "Search documents",
            "/search": "Advanced search with top_k parameter",
            "/docs": "API documentation"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": model is not None}

@app.post("/ask")
def ask(query: str):
    try:
        if not query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        if model is None or index is None or chunks is None:
            raise HTTPException(status_code=503, detail="Models not loaded. Try again.")
        
        logger.info(f"Processing query: {query}")
        query_embedding = model.encode([query], convert_to_numpy=True)
        D, I = index.search(query_embedding, k=5)
        
        if len(I[0]) == 0:
            raise HTTPException(status_code=404, detail="No results found")
        
        results = [{
            "rank": idx+1,
            "text": chunks[i],
            "distance": float(D[0][idx])
        } for idx, i in enumerate(I[0])]
        
        return {
            "query": query,
            "results": results,
            "count": len(results)
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
def search(query: str, top_k: int = 5):
    try:
        if not query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        top_k = min(max(1, top_k), 10)
        logger.info(f"Search query: {query}, top_k: {top_k}")
        
        query_embedding = model.encode([query], convert_to_numpy=True)
        D, I = index.search(query_embedding, k=top_k)
        
        results = [chunks[i] for i in I[0]]
        return {
            "query": query,
            "top_k": top_k,
            "results": results
        }
    except Exception as e:
        logger.error(f"Error in search: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)