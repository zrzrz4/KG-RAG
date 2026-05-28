"""Reranker: Cross-Encoder / BGE-Reranker for improving retrieval precision."""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.config import RerankerConfig
from src.document_processor import Chunk


class CrossEncoderReranker:
    """Rerank retrieved chunks using a cross-encoder model."""

    def __init__(self, config: RerankerConfig):
        self.config = config
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading reranker: {self.config.model_name}")
            self._model = CrossEncoder(self.config.model_name, max_length=512)

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        scores: list[float] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Rerank chunks by cross-encoder relevance score."""
        if not chunks:
            return []

        self._load_model()

        # Build query-document pairs
        pairs = [(query, c.content) for c in chunks]

        # Score with cross-encoder
        ce_scores = self._model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )

        # Combine with original scores (weighted)
        combined: list[tuple[Chunk, float]] = []
        for i, chunk in enumerate(chunks):
            ce_score = float(ce_scores[i])
            orig_score = scores[i] if scores else 0.0
            # Cross-encoder score dominates
            final = 0.8 * ce_score + 0.2 * orig_score if scores else ce_score
            combined.append((chunk, final))

        # Sort by combined score
        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[: self.config.top_k]


class BGEReranker:
    """BGE reranker using FlagEmbedding (supports cross-lingual reranking)."""

    def __init__(self, config: RerankerConfig):
        self.config = config
        self._model = None

    def _load_model(self):
        if self._model is None:
            from FlagEmbedding import FlagReranker

            logger.info(f"Loading BGE reranker: {self.config.model_name}")
            self._model = FlagReranker(self.config.model_name, use_fp16=True)

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        scores: list[float] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Rerank chunks using BGE reranker."""
        if not chunks:
            return []

        self._load_model()

        pairs = [[query, c.content] for c in chunks]
        ce_scores = self._model.compute_score(pairs, normalize=True)

        if isinstance(ce_scores, float):
            ce_scores = [ce_scores]

        combined: list[tuple[Chunk, float]] = []
        for i, chunk in enumerate(chunks):
            combined.append((chunk, float(ce_scores[i])))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[: self.config.top_k]


def create_reranker(config: RerankerConfig):
    """Factory: create the appropriate reranker."""
    if not config.enabled:
        return None
    match config.provider:
        case "bge_reranker":
            return BGEReranker(config)
        case _:
            return CrossEncoderReranker(config)
