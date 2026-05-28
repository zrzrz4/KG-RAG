"""FAISS vector store with IVF/PQ/HNSW indexing + BM25 hybrid search."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from src.config import HybridSearchConfig, VectorStoreConfig
from src.document_processor import Chunk


# ── FAISS Index Builder ─────────────────────────────────────

class FAISSIndexBuilder:
    """Build various FAISS index types with GPU support."""

    @staticmethod
    def build_flat(dim: int, use_gpu: bool = False) -> faiss.Index:
        index = faiss.IndexFlatIP(dim)  # Inner-product (cosine after normalization)
        if use_gpu:
            return FAISSIndexBuilder._to_gpu(index)
        return index

    @staticmethod
    def build_ivf_flat(dim: int, nlist: int, nprobe: int, use_gpu: bool = False) -> faiss.Index:
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.nprobe = nprobe
        if use_gpu:
            return FAISSIndexBuilder._to_gpu(index)
        return index

    @staticmethod
    def build_ivf_pq(dim: int, nlist: int, m_pq: int, nprobe: int, use_gpu: bool = False) -> faiss.Index:
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m_pq, 8, faiss.METRIC_INNER_PRODUCT)
        index.nprobe = nprobe
        if use_gpu:
            return FAISSIndexBuilder._to_gpu(index)
        return index

    @staticmethod
    def build_hnsw(dim: int, ef_search: int, ef_construction: int) -> faiss.Index:
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = ef_search
        index.hnsw.efConstruction = ef_construction
        return index

    @staticmethod
    def _to_gpu(index: faiss.Index) -> faiss.Index:
        try:
            res = faiss.StandardGpuResources()
            return faiss.index_cpu_to_gpu(res, 0, index)
        except Exception as e:
            logger.warning(f"GPU fallback to CPU: {e}")
            return index


# ── FAISS Vector Store ──────────────────────────────────────

class FAISSVectorStore:
    """FAISS-based vector store with persistence and batch operations."""

    def __init__(self, config: VectorStoreConfig, dim: int):
        self.config = config
        self.dim = dim
        self.index: faiss.Index | None = None
        self.chunk_map: dict[int, Chunk] = {}  # row_id → Chunk
        self._id_counter: int = 0
        self._build_index()

    def _build_index(self):
        cfg = self.config.faiss
        match cfg.index_type:
            case "Flat":
                self.index = FAISSIndexBuilder.build_flat(self.dim, cfg.use_gpu)
            case "IVF_Flat":
                self.index = FAISSIndexBuilder.build_ivf_flat(self.dim, cfg.nlist, cfg.nprobe, cfg.use_gpu)
            case "IVF_PQ":
                self.index = FAISSIndexBuilder.build_ivf_pq(self.dim, cfg.nlist, cfg.m_pq, cfg.nprobe, cfg.use_gpu)
            case "HNSW":
                self.index = FAISSIndexBuilder.build_hnsw(self.dim, cfg.ef_search, cfg.ef_construction)
            case _:
                logger.warning(f"Unknown index type {cfg.index_type}, using Flat")
                self.index = FAISSIndexBuilder.build_flat(self.dim, cfg.use_gpu)

    def add_chunks(self, chunks: list[Chunk]):
        """Add chunks with pre-computed embeddings to the index."""
        if not chunks:
            return

        embeddings = np.array([c.embedding for c in chunks], dtype=np.float32)
        assert embeddings.shape[1] == self.dim, f"Dim mismatch: {embeddings.shape[1]} != {self.dim}"

        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        # Train if needed (IVF indexes require training)
        if not self.index.is_trained:
            if len(embeddings) < self.config.faiss.nlist:
                logger.warning(f"Not enough vectors ({len(embeddings)}) to train IVF with nlist={self.config.faiss.nlist}")
                # Fallback to Flat index
                self.index = FAISSIndexBuilder.build_flat(self.dim, self.config.faiss.use_gpu)
            else:
                logger.info(f"Training FAISS index on {len(embeddings)} vectors...")
                self.index.train(embeddings)

        start_id = self._id_counter
        self.index.add(embeddings)

        for i, chunk in enumerate(chunks):
            self.chunk_map[start_id + i] = chunk
        self._id_counter += len(chunks)

        logger.info(f"FAISS index: {self.index.ntotal} vectors, type={self.config.faiss.index_type}")

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Search for similar chunks. Returns (chunk, score) pairs."""
        if self.index.ntotal == 0:
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query, k)

        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunk_map.get(idx)
            if chunk:
                results.append((chunk, float(score)))
        return results

    def save(self, path: str | Path):
        """Persist index and chunk map to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index (CPU version for portability)
        index_to_save = faiss.index_gpu_to_cpu(self.index) if hasattr(self.index, "index") else self.index
        faiss.write_index(index_to_save, str(path / "faiss.index"))

        # Save chunk map
        with open(path / "chunk_map.pkl", "wb") as f:
            pickle.dump(self.chunk_map, f)

        # Save metadata
        meta = {
            "dim": self.dim,
            "ntotal": self.index.ntotal,
            "id_counter": self._id_counter,
            "index_type": self.config.faiss.index_type,
        }
        with open(path / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Saved FAISS index ({self.index.ntotal} vectors) to {path}")

    def load(self, path: str | Path):
        """Load index and chunk map from disk."""
        path = Path(path)
        self.index = faiss.read_index(str(path / "faiss.index"))

        with open(path / "chunk_map.pkl", "rb") as f:
            self.chunk_map = pickle.load(f)

        with open(path / "meta.json") as f:
            meta = json.load(f)
        self._id_counter = meta["id_counter"]

        logger.info(f"Loaded FAISS index ({self.index.ntotal} vectors) from {path}")


# ── BM25 Retriever ──────────────────────────────────────────

class BM25Retriever:
    """BM25 keyword-based sparse retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []
        self._tokenized: list[list[str]] = []

    def build_index(self, chunks: list[Chunk]):
        """Build BM25 index from chunks."""
        self._chunks = chunks
        self._tokenized = [self._tokenize(c.content) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized, k1=self.k1, b=self.b)
        logger.info(f"BM25 index built: {len(chunks)} documents")

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Search using BM25. Returns (chunk, score) pairs."""
        if self._bm25 is None or not self._chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: list[tuple[Chunk, float]] = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self._chunks[idx], float(scores[idx])))
        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace + CJK character tokenization."""
        import jieba
        return list(jieba.cut(text))


# ── Hybrid Search ───────────────────────────────────────────

class HybridSearchEngine:
    """Combine dense (FAISS) + sparse (BM25) retrieval with score fusion."""

    def __init__(
        self,
        faiss_store: FAISSVectorStore,
        bm25_retriever: BM25Retriever,
        config: HybridSearchConfig,
    ):
        self.faiss = faiss_store
        self.bm25 = bm25_retriever
        self.config = config

    def search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Hybrid search with Reciprocal Rank Fusion (RRF)."""
        k = top_k or self.config.rerank_top_k

        if not self.config.enabled:
            return self.faiss.search(query_embedding, top_k=k)

        # Get results from both retrievers
        dense_results = self.faiss.search(query_embedding, top_k=k * 3)
        sparse_results = self.bm25.search(query_text, top_k=k * 3)

        # Reciprocal Rank Fusion
        rrf_scores: dict[str, float] = {}
        chunk_lookup: dict[str, Chunk] = {}

        for rank, (chunk, _score) in enumerate(dense_results):
            rrf = self.config.dense_weight / (60 + rank)
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + rrf
            chunk_lookup[chunk.chunk_id] = chunk

        for rank, (chunk, _score) in enumerate(sparse_results):
            rrf = self.config.bm25_weight / (60 + rank)
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + rrf
            chunk_lookup[chunk.chunk_id] = chunk

        # Sort by fused score
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
        return [(chunk_lookup[cid], rrf_scores[cid]) for cid in sorted_ids]
