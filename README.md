# Simple RAG (Retrieval-Augmented Generation) System

## 📖 Overview

A **pin-to-pin working Retrieval-Augmented Generation (RAG) system** built with FastAPI, Sentence Transformers, and FAISS. This system combines document retrieval with LLM capabilities for intelligent Q&A.

### Key Features

✅ **Fast Semantic Search** - Using FAISS for efficient vector similarity search  
✅ **Pre-trained Embeddings** - Sentence Transformers (all-MiniLM-L6-v2)  
✅ **RESTful API** - FastAPI with interactive Swagger docs  
✅ **Production Ready** - Error handling, logging, CORS support  
✅ **Modular Architecture** - Separate concerns (utils, routes, config)  
✅ **Docker Ready** - Can be containerized  

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/RuchithaGowda10/simple-rag.git
cd simple-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Prepare data (create FAISS index)
python ingest.py

# 5. Run the API server
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Access the API

- **API Documentation**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

---

## 📦 Project Structure

```
simple-rag/
├── app.py                  # Main FastAPI application
├── ingest.py              # Data ingestion & FAISS indexing
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── .gitignore            # Git ignore patterns
├── .env                  # Environment variables (optional)
│
├── config/
│   └── settings.py       # Configuration management
│
├── utils/                # Utility functions
│   ├── __init__.py
│   ├── embeddings.py     # Embedding model utilities
│   └── search.py         # FAISS search utilities
│
├── routes/               # API route handlers
│   ├── __init__.py
│   ├── health.py         # Health check endpoints
│   └── search.py         # Search endpoints
│
├── tests/                # Unit tests
│   ├── __init__.py
│   ├── test_api.py
│   └── test_search.py
│
├── data/                 # Data directory (auto-generated)
│   ├── faiss.index      # FAISS vector index
│   └── chunks.npy       # Document chunks
│
└── logs/                 # Log files (auto-generated)
    └── app.log
```

---

## 🔌 API Endpoints

### 1. **Health Check**
```bash
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "service": "RAG API",
  "version": "1.0"
}
```

### 2. **Ask Query** (Search for Similar Documents)
```bash
POST /ask?query=What is FastAPI&top_k=5
```
**Response:**
```json
{
  "query": "What is FastAPI?",
  "results": [
    {
      "rank": 1,
      "text": "FastAPI is a modern web framework for building APIs with Python.",
      "distance": 0.45
    }
  ],
  "count": 5
}
```

### 3. **Advanced Search**
```bash
POST /search?query=machine learning&top_k=3
```
**Response:**
```json
{
  "query": "machine learning",
  "top_k": 3,
  "results": [
    "Machine learning models require training on large datasets.",
    "Python is a popular programming language for AI and machine learning.",
    "Deep learning uses neural networks with multiple layers."
  ]
}
```

---

## 🔄 Data Pipeline

```
Document Data
    ↓
[ingest.py]
    ↓
Sentence Transformer (Embedding)
    ↓
FAISS Index Creation
    ↓
Saved: data/faiss.index + data/chunks.npy
    ↓
[app.py startup]
    ↓
Models Loaded
    ↓
API Ready
    ↓
User Query
    ↓
Query Embedding
    ↓
FAISS Similarity Search
    ↓
Return Top-K Results
```

---

## 🛠️ Configuration

### Environment Variables (.env)
```
API_KEY=your_api_key
DEBUG=True
LOG_LEVEL=INFO
MODEL_NAME=all-MiniLM-L6-v2
FAISS_INDEX_PATH=data/faiss.index
CHUNKS_PATH=data/chunks.npy
```

### Settings (config/settings.py)
- Model: `all-MiniLM-L6-v2` (384-dim embeddings)
- Index Type: FAISS IndexFlatL2
- Default Top-K: 5

---

## 📊 Model Information

**Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- Dimensions: 384
- Max Tokens: 256
- Performance: Fast & accurate for semantic search

**FAISS Index**: IndexFlatL2
- Brute-force L2 distance
- Suitable for small to medium datasets

---

## 🧪 Testing

### Run Unit Tests
```bash
pytest tests/ -v
```

### Manual API Testing
```bash
# Using curl
curl -X POST "http://localhost:8000/ask?query=What%20is%20FAISS" \
  -H "Content-Type: application/json"

# Using Python
import requests
response = requests.post(
    "http://localhost:8000/ask",
    params={"query": "What is FastAPI?", "top_k": 5}
)
print(response.json())
```

---

## 🚢 Deployment

### Docker
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python ingest.py
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose
```yaml
version: '3.8'
services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
```

---

## 📈 Scaling Recommendations

### For Larger Datasets:
1. Use `IndexIVFFlat` or `IndexHNSW` for better performance
2. Implement batch processing
3. Add caching layer (Redis)
4. Use async/await for concurrent requests

### For Production:
1. Use HTTPS
2. Implement authentication (JWT)
3. Add rate limiting
4. Monitor with APM tools
5. Use load balancer (Nginx, Gunicorn)

---

## 🐛 Troubleshooting

### Issue: "Data files not found"
**Solution**: Run `python ingest.py` first

### Issue: "Model download slow"
**Solution**: Download manually and set `HF_HOME` env variable

### Issue: "FAISS index corruption"
**Solution**: Delete `data/` folder and regenerate with `ingest.py`

---

## 📝 API Response Format

All responses follow this structure:
```json
{
  "query": "search term",
  "results": [
    {
      "rank": 1,
      "text": "matching document",
      "distance": 0.45
    }
  ],
  "count": 5
}
```

---

## 📚 Dependencies

- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `sentence-transformers` - Embedding model
- `faiss-cpu` - Vector similarity search
- `numpy` - Numerical computing
- `python-dotenv` - Environment management

See `requirements.txt` for all dependencies.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 📞 Support

For issues, questions, or suggestions:
- Open an GitHub Issue
- Check existing documentation
- Review API docs at `/docs`

---

## 🎯 Next Steps

1. ✅ Run `python ingest.py`
2. ✅ Start API: `uvicorn app:app --reload`
3. ✅ Visit http://localhost:8000/docs
4. ✅ Test endpoints
5. ✅ Customize documents in `ingest.py`

---

**Made with ❤️ for RAG enthusiasts**