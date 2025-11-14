# Copilot Instructions for Simple RAG

## Architecture Overview

**Simple RAG** is a FastAPI-based Retrieval-Augmented Generation system that combines semantic search with LLM capabilities.

### Core Data Flow
1. **Data Ingestion** (`ingest.py`) → Load sample documents → Embed with Sentence Transformers → Build FAISS index → Save to `data/` folder
2. **API Runtime** (`app.py`) → Load FAISS index & chunks on startup → Accept queries → Embed query → Search FAISS → Return ranked results
3. **Stateless Search** → Global variables (`model`, `index`, `chunks`) loaded in `@app.on_event("startup")` for fast request handling

### Key Components
- **`app.py`**: Main FastAPI app with `/ask` and `/search` endpoints; manages global model/index state
- **`ingest.py`**: One-time script that creates `data/faiss.index` and `data/chunks.npy`
- **`utils/embeddings.py`**: Singleton pattern for Sentence Transformer model loading
- **`utils/search.py`**: FAISS search wrapper with embedding integration
- **`routes/`**: Modular route handlers (health checks, search endpoints)
- **`config/settings.py`**: Reserved for configuration (currently empty)

## Critical Development Patterns

### Model/Index Lifecycle
- Models are **global singletons** loaded once at startup (see `@app.on_event("startup")`)
- Always check `if model is None` before using to catch initialization errors
- FAISS index is **read-only** at runtime; modifications require regenerating with `ingest.py`

### Error Handling Strategy
- Use **HTTPException** with specific status codes: 400 (bad query), 404 (no results), 503 (models not loaded), 500 (server errors)
- Log all errors to support debugging; use `logger.info()` for request tracking
- Example from `app.py`: `if not query.strip(): raise HTTPException(status_code=400, detail="Query cannot be empty")`

### Embedding Model
- **Fixed**: `all-MiniLM-L6-v2` (384-dimensional vectors)
- **FAISS Index Type**: `IndexFlatL2` (brute-force L2 distance, suitable for small-medium datasets)
- Must match model dimension (384) when building new indices

## Running the Project

### Quick Workflow
```bash
# First time setup
python ingest.py                          # Creates data/faiss.index and data/chunks.npy
uvicorn app:app --reload --port 8000      # Start API with hot-reload

# Access at http://localhost:8000/docs
```

### Testing Endpoints
```python
# Python example
import requests
response = requests.post("http://localhost:8000/ask?query=What%20is%20FastAPI&top_k=5")
print(response.json())

# Or via curl
curl -X POST "http://localhost:8000/ask?query=FastAPI" -H "Content-Type: application/json"
```

## Code Conventions & Patterns

### Response Format (Consistent Across Endpoints)
All endpoints return structured JSON:
```json
{
  "query": "user query",
  "results": [
    {"rank": 1, "text": "document", "distance": 0.45}
  ],
  "count": 5
}
```
See `app.py` `/ask` endpoint for reference implementation.

### Logging Standard
- Use `logging.getLogger(__name__)` in all modules
- Log initialization steps (`logger.info("Loading...")`) and errors (`logger.error()`)
- See `ingest.py` for comprehensive logging pattern

### Dependency Injection Pattern
- Routes use dependency injection via setter functions (see `routes/search.py`: `set_search_function()`)
- Allows decoupling route logic from search implementation

## Adding New Endpoints

1. Create route file in `routes/` with router prefix and tags
2. Handle empty queries: `if not query.strip(): raise HTTPException(status_code=400, ...)`
3. Return responses matching the standard format above
4. Add router to `app.py` with `app.include_router()`
5. Add logging for request tracking

## Important Gotchas

- **Data files required**: Run `ingest.py` before starting `app.py` or API will fail at startup
- **Model download**: First run downloads ~50MB model; set `HF_HOME` env var to cache location
- **FAISS index immutable**: Changes to documents require regenerating with `ingest.py`; cannot modify at runtime
- **Vector dimension mismatch**: If changing embedding model, ensure FAISS index dimension matches (default: 384)

## Testing & Validation

- **Empty tests folder**: `tests/test_api.py` and `tests/test_search.py` exist but are empty—add unit tests here
- **Manual testing**: Use `/docs` endpoint (Swagger UI) for interactive testing
- **Verify setup**: Hit `/health` endpoint to confirm startup succeeded

## Scaling Considerations

For production improvements:
- Use `IndexIVFFlat` or `IndexHNSW` for larger datasets (>100k documents)
- Add caching layer (Redis) for frequent queries
- Implement batch processing in `ingest.py` for large document sets
- Deploy with Gunicorn + Nginx for production WSGI server
