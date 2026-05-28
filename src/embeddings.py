"""Embedding service: sentence-transformers / BGE-M3 / OpenAI embeddings."""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.config import EmbeddingConfig


class EmbeddingService:
    """Unified embedding interface supporting multiple providers."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model = None
        self._openai_client = None

    # ── Lazy init ───────────────────────────────────────────

    def _init_sentence_transformers(self):
        if self._model is None:
            import os
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading embedding model: {self.config.model_name} on {self.config.device}")

            # 先尝试本地缓存，再用 HF 镜像下载
            try:
                self._model = SentenceTransformer(
                    self.config.model_name,
                    device=self.config.device,
                    local_files_only=True,
                )
                logger.info("Loaded from local cache")
            except Exception:
                os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
                self._model = SentenceTransformer(
                    self.config.model_name,
                    device=self.config.device,
                )
                logger.info("Downloaded from HF mirror")

            logger.info(f"Embedding dimension: {self._model.get_embedding_dimension()}")

    def _init_openai(self):
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI()
            logger.info(f"Using OpenAI embedding: {self.config.model_name}")

    # ── Public API ──────────────────────────────────────────

    @property
    def dimension(self) -> int:
        return self.config.dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts. Returns (N, dim) float32 array."""
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.dimension)

        if self.config.provider == "openai":
            return self._embed_openai(texts)
        return self._embed_st(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Returns (dim,) float32 array."""
        vecs = self.embed_texts([query])
        return vecs[0]

    # ── Implementations ─────────────────────────────────────

    def _embed_st(self, texts: list[str]) -> np.ndarray:
        self._init_sentence_transformers()
        all_vecs: list[np.ndarray] = []
        bs = self.config.batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            vecs = self._model.encode(
                batch,
                normalize_embeddings=self.config.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            all_vecs.append(vecs.astype(np.float32))
        return np.vstack(all_vecs)

    def _embed_openai(self, texts: list[str]) -> np.ndarray:
        self._init_openai()
        all_vecs: list[list[float]] = []
        bs = self.config.batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            resp = self._openai_client.embeddings.create(
                model=self.config.model_name,
                input=batch,
            )
            all_vecs.extend([d.embedding for d in resp.data])
        return np.array(all_vecs, dtype=np.float32)
