"""FastAPI REST API for the RAG pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

from src.config import load_settings
from src.rag_pipeline import RAGPipeline


# ── Request / Response Models ───────────────────────────────

class IngestURLRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=100, description="URLs to scrape and ingest")


class CrawlRequest(BaseModel):
    seed_urls: list[str] = Field(..., min_length=1, max_length=10)
    max_pages: int = Field(50, ge=1, le=500)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    kg_context: str = ""
    metadata: dict[str, Any] = {}


class IngestResponse(BaseModel):
    chunks_indexed: int
    message: str


class StatsResponse(BaseModel):
    stats: dict[str, Any]


# ── App ─────────────────────────────────────────────────────

settings = load_settings()
pipeline = RAGPipeline(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    logger.info("Starting RAG API...")
    pipeline.load()  # Load existing indices if available
    yield
    pipeline.save()
    logger.info("RAG API shut down.")


app = FastAPI(
    title="Advanced RAG API",
    description="Knowledge Graph + FAISS + Hybrid Search + Reranking RAG System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ───────────────────────────────────────────────

@app.post("/ingest/urls", response_model=IngestResponse)
async def ingest_urls(req: IngestURLRequest):
    """Scrape and ingest content from URLs."""
    try:
        count = await pipeline.ingest_urls(req.urls)
        return IngestResponse(chunks_indexed=count, message=f"Successfully ingested {count} chunks")
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/crawl", response_model=IngestResponse)
async def ingest_crawl(req: CrawlRequest):
    """Crawl from seed URLs and ingest content."""
    try:
        count = await pipeline.ingest_crawl(req.seed_urls, req.max_pages)
        return IngestResponse(chunks_indexed=count, message=f"Crawled and ingested {count} chunks")
    except Exception as e:
        logger.error(f"Crawl error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Query the RAG system."""
    try:
        result = await pipeline.query_async(req.question, req.top_k)
        sources = [
            {
                "content": c.content[:500],
                "source": c.source,
                "title": c.title,
                "url": c.url,
                "chunk_id": c.chunk_id,
            }
            for c in result.sources
        ]
        return QueryResponse(
            answer=result.answer,
            sources=sources,
            kg_context=result.kg_context,
            metadata=result.metadata,
        )
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def stats():
    """Return pipeline statistics."""
    return StatsResponse(stats=pipeline.stats())


@app.post("/save")
async def save():
    """Persist all indices to disk."""
    pipeline.save()
    return {"message": "Indices saved successfully"}


@app.get("/health")
async def health():
    return {"status": "ok"}


def run():
    """Entry point for `python -m src.api`."""
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    run()
