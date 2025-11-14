"""Search routes for RAG API"""

from fastapi import APIRouter, HTTPException
import logging
from typing import List

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/search", tags=["search"])

# These will be injected by the main app
_search_func = None

def set_search_function(func):
    """Set the search function"""
    global _search_func
    _search_func = func

@router.post("/")
async def search(query: str, top_k: int = 5):
    """Search for similar documents"""
    try:
        if not query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        if _search_func is None:
            raise HTTPException(status_code=503, detail="Search service not initialized")
        
        logger.info(f"Search query: {query}, top_k: {top_k}")
        results = _search_func(query, top_k)
        
        return {
            "query": query,
            "top_k": top_k,
            "results": [{
                "text": text,
                "distance": distance
            } for text, distance in results]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))