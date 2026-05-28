"""Document ingestion: scraping → cleaning → chunking → metadata extraction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import DocumentProcessingConfig, Settings


# ── Data Models ─────────────────────────────────────────────

@dataclass
class Document:
    """Raw document before chunking."""
    content: str
    source: str
    title: str = ""
    url: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = ""

    def __post_init__(self):
        if not self.doc_id:
            raw = f"{self.source}:{self.content[:500]}"
            self.doc_id = hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class Chunk:
    """A chunk ready for embedding and indexing."""
    content: str
    chunk_id: str
    doc_id: str
    source: str
    title: str = ""
    url: str = ""
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: Any = None  # np.ndarray, set later

    def __post_init__(self):
        if not self.chunk_id:
            raw = f"{self.doc_id}:{self.chunk_index}:{self.content[:200]}"
            self.chunk_id = hashlib.sha256(raw.encode()).hexdigest()[:16]


# ── Text Cleaning ───────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove noise, normalize whitespace, strip boilerplate."""
    text = re.sub(r"<[^>]+>", " ", text)                     # strip HTML tags
    text = re.sub(r"\[编辑[^\]]*\]", "", text)               # wiki edit links
    text = re.sub(r"(Cookie|隐私|登录|注册|广告).*?\n", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)                   # collapse blank lines
    text = re.sub(r"[ \t]{2,}", " ", text)                   # collapse spaces
    return text.strip()


# ── Chunking Strategies ─────────────────────────────────────

class RecursiveChunker:
    """LangChain-style recursive character splitter."""

    def __init__(self, config: DocumentProcessingConfig):
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";", " ", ""],
        )

    def split(self, text: str) -> list[str]:
        return self._splitter.split_text(text)


class SemanticChunker:
    """Embedding-based semantic chunking using sentence similarity breakpoints."""

    def __init__(self, config: DocumentProcessingConfig, embed_fn):
        self.config = config
        self._embed_fn = embed_fn

    def split(self, text: str) -> list[str]:
        import numpy as np

        # Split into sentences first
        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        if len(sentences) <= 1:
            return [text] if len(text) >= self.config.min_chunk_size else []

        # Embed all sentences
        embeddings = self._embed_fn(sentences)

        # Compute cosine similarities between consecutive sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1]) + 1e-8
            )
            similarities.append(sim)

        # Find breakpoints: where similarity drops below percentile threshold
        threshold = np.percentile(similarities, 100 - self.config.semantic_breakpoint)
        breakpoints = [i + 1 for i, s in enumerate(similarities) if s < threshold]

        # Build chunks
        chunks: list[str] = []
        start = 0
        for bp in breakpoints:
            chunk = " ".join(sentences[start:bp])
            if len(chunk) >= self.config.min_chunk_size:
                chunks.append(chunk)
            start = bp
        # Last chunk
        remaining = " ".join(sentences[start:])
        if len(remaining) >= self.config.min_chunk_size:
            chunks.append(remaining)

        # Merge tiny chunks
        return self._merge_small(chunks)

    def _merge_small(self, chunks: list[str]) -> list[str]:
        merged: list[str] = []
        buf = ""
        for c in chunks:
            if len(buf) + len(c) < self.config.max_chunk_size:
                buf = f"{buf}\n{c}" if buf else c
            else:
                if buf:
                    merged.append(buf.strip())
                buf = c
        if buf and len(buf) >= self.config.min_chunk_size:
            merged.append(buf.strip())
        return merged


class SlidingWindowChunker:
    """Token-aware sliding window chunker using tiktoken."""

    def __init__(self, config: DocumentProcessingConfig):
        self.config = config
        import tiktoken
        self._enc = tiktoken.get_encoding("cl100k_base")

    def split(self, text: str) -> list[str]:
        tokens = self._enc.encode(text)
        chunks: list[str] = []
        step = self.config.chunk_size - self.config.chunk_overlap
        for i in range(0, len(tokens), step):
            window = tokens[i : i + self.config.chunk_size]
            chunk = self._enc.decode(window)
            if len(chunk) >= self.config.min_chunk_size:
                chunks.append(chunk)
        return chunks


# ── Document Processor ──────────────────────────────────────

class DocumentProcessor:
    """Orchestrates cleaning → chunking → metadata extraction."""

    def __init__(self, config: DocumentProcessingConfig, embed_fn=None):
        self.config = config
        self._chunker = self._build_chunker(embed_fn)

    def _build_chunker(self, embed_fn):
        match self.config.splitter:
            case "semantic":
                if embed_fn is None:
                    logger.warning("Semantic chunker needs embed_fn; falling back to recursive")
                    return RecursiveChunker(self.config)
                return SemanticChunker(self.config, embed_fn)
            case "sliding_window":
                return SlidingWindowChunker(self.config)
            case _:
                return RecursiveChunker(self.config)

    def process(self, doc: Document) -> list[Chunk]:
        """Clean, chunk, and annotate a document."""
        cleaned = clean_text(doc.content)
        if len(cleaned) < self.config.min_chunk_size:
            logger.debug(f"Skipping short document: {doc.source}")
            return []

        raw_chunks = self._chunker.split(cleaned)
        chunks: list[Chunk] = []
        for idx, text in enumerate(raw_chunks):
            chunk = Chunk(
                content=text,
                chunk_id="",
                doc_id=doc.doc_id,
                source=doc.source,
                title=doc.title,
                url=doc.url,
                chunk_index=idx,
                metadata={
                    **doc.metadata,
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                    "char_count": len(text),
                },
            )
            chunks.append(chunk)

        logger.info(f"Processed {doc.source}: {len(chunks)} chunks")
        return chunks

    def process_batch(self, docs: list[Document]) -> list[Chunk]:
        """Process multiple documents."""
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.process(doc))
        return all_chunks
