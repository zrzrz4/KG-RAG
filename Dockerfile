FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]" 2>/dev/null || pip install --no-cache-dir \
    openai tiktoken faiss-cpu chromadb sentence-transformers \
    crawl4ai beautifulsoup4 httpx trafilatura \
    neo4j networkx langchain-text-splitters pypdf \
    rank-bm25 FlagEmbedding \
    fastapi uvicorn pydantic pydantic-settings \
    streamlit numpy loguru tenacity pyyaml python-dotenv rich

COPY . .

EXPOSE 8000 8501

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
