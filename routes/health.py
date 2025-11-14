"""Health check routes"""

from fastapi import APIRouter
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])

@router.get("/")
async def health_check():
    """Basic health check endpoint"""
    return {
        "status": "healthy",
        "service": "RAG API",
        "version": "1.0"
    }

@router.get("/ready")
async def readiness_check():
    """Check if service is ready"""
    return {
        "ready": True,
        "message": "Service is ready to serve requests"
    }

@router.get("/live")
async def liveness_check():
    """Check if service is alive"""
    return {
        "alive": True,
        "message": "Service is alive"
    }