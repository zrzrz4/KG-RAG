"""RAG Pipeline: orchestrates scraping → processing → indexing → retrieval → generation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger
from openai import OpenAI

from src.config import Settings
from src.document_processor import Chunk, Document, DocumentProcessor
from src.embeddings import EmbeddingService
from src.knowledge_graph import EntityExtractor, KnowledgeGraphStore
from src.reranker import CrossEncoderReranker, create_reranker
from src.scraper import Crawl4AIScraper, WebScraper
from src.vector_store import BM25Retriever, FAISSVectorStore, HybridSearchEngine


@dataclass
class RetrievalResult:
    """Result of a single RAG query."""
    answer: str
    sources: list[Chunk]
    kg_context: str = ""
    scores: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """End-to-end RAG pipeline with knowledge graph augmentation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._initialized = False

        # Components (lazy init)
        self._embedder: EmbeddingService | None = None
        self._processor: DocumentProcessor | None = None
        self._faiss_store: FAISSVectorStore | None = None
        self._bm25: BM25Retriever | None = None
        self._hybrid: HybridSearchEngine | None = None
        self._reranker: CrossEncoderReranker | None = None
        self._kg: KnowledgeGraphStore | None = None
        self._kg_extractor: EntityExtractor | None = None
        self._llm: OpenAI | None = None
        self._scraper: WebScraper | None = None
        self._crawl4ai: Crawl4AIScraper | None = None

    # ── Lazy Initialization ─────────────────────────────────

    @property
    def embedder(self) -> EmbeddingService:
        if self._embedder is None:
            self._embedder = EmbeddingService(self.settings.embedding)
        return self._embedder

    @property
    def processor(self) -> DocumentProcessor:
        if self._processor is None:
            embed_fn = self.embedder.embed_texts if self.settings.document_processing.splitter == "semantic" else None
            self._processor = DocumentProcessor(self.settings.document_processing, embed_fn=embed_fn)
        return self._processor

    @property
    def faiss_store(self) -> FAISSVectorStore:
        if self._faiss_store is None:
            self._faiss_store = FAISSVectorStore(self.settings.vector_store, self.embedder.dimension)
        return self._faiss_store

    @property
    def bm25(self) -> BM25Retriever:
        if self._bm25 is None:
            cfg = self.settings.hybrid_search
            self._bm25 = BM25Retriever(k1=cfg.bm25_k1, b=cfg.bm25_b)
        return self._bm25

    @property
    def hybrid(self) -> HybridSearchEngine:
        if self._hybrid is None:
            self._hybrid = HybridSearchEngine(self.faiss_store, self.bm25, self.settings.hybrid_search)
        return self._hybrid

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = create_reranker(self.settings.reranker)
        return self._reranker

    @property
    def kg(self) -> KnowledgeGraphStore:
        if self._kg is None:
            self._kg = KnowledgeGraphStore(self.settings.knowledge_graph)
            self._kg.connect()
        return self._kg

    @property
    def llm(self) -> OpenAI:
        if self._llm is None:
            self._llm = OpenAI(
                base_url=self.settings.llm.base_url,
                api_key=self.settings.llm.api_key,
                timeout=self.settings.llm.timeout,
            )
        return self._llm

    @property
    def scraper(self) -> WebScraper:
        if self._scraper is None:
            self._scraper = WebScraper(self.settings.scraper)
        return self._scraper

    # ── Ingestion Pipeline ──────────────────────────────────

    async def ingest_urls(self, urls: list[str]) -> int:
        """Scrape URLs → process → embed → index."""
        logger.info(f"Ingesting {len(urls)} URLs...")

        # 1. Scrape
        docs = await self.scraper.scrape_urls(urls)
        if not docs:
            logger.warning("No documents scraped")
            return 0

        return self._ingest_documents(docs)

    async def ingest_crawl(self, seed_urls: list[str], max_pages: int = 50) -> int:
        """Crawl from seed URLs → process → embed → index."""
        docs = await self.scraper.crawl(seed_urls, max_pages=max_pages)
        return self._ingest_documents(docs)

    def _ingest_documents(self, docs: list[Document]) -> int:
        """Process documents, embed, and add to stores."""
        # 2. Chunk
        chunks = self.processor.process_batch(docs)
        if not chunks:
            logger.warning("No chunks produced")
            return 0

        # 3. Embed
        logger.info(f"Embedding {len(chunks)} chunks...")
        texts = [c.content for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb

        # 4. Add to FAISS
        self.faiss_store.add_chunks(chunks)

        # 5. Build/update BM25
        all_chunks = list(self.faiss_store.chunk_map.values())
        self.bm25.build_index(all_chunks)

        # 6. Extract entities and build KG
        if self.settings.knowledge_graph.enabled:
            self._build_kg(chunks)

        logger.info(f"Ingestion complete: {len(chunks)} chunks indexed")
        return len(chunks)

    def _build_kg(self, chunks: list[Chunk]):
        """Extract entities/relations from chunks and add to KG."""
        if self._kg_extractor is None:
            def llm_fn(prompt: str) -> str:
                resp = self.llm.chat.completions.create(
                    model=self.settings.knowledge_graph.entity_extraction.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=1000,
                )
                return resp.choices[0].message.content or ""

            self._kg_extractor = EntityExtractor(self.settings.knowledge_graph, llm_fn=llm_fn)

        # 只处理前 10 个 chunk，避免太慢
        sample_chunks = chunks[:10]
        logger.info(f"Extracting entities from {len(sample_chunks)}/{len(chunks)} chunks...")
        all_entities = []
        all_relations = []
        for chunk in sample_chunks:
            entities, relations = self._kg_extractor.extract(chunk.content, chunk.chunk_id)
            all_entities.extend(entities)
            all_relations.extend(relations)

        if all_entities:
            self.kg.add_entities(all_entities)
            self.kg.add_relations(all_relations)
            logger.info(f"KG updated: {len(all_entities)} entities, {len(all_relations)} relations")

    # ── Query Pipeline ──────────────────────────────────────

    def query(self, question: str, top_k: int | None = None) -> RetrievalResult:
        """Full RAG query: retrieve → rerank → augment → generate."""
        k = top_k or self.settings.reranker.top_k

        # 1. Embed query
        q_emb = self.embedder.embed_query(question)

        # 2. Hybrid retrieval
        retrieved = self.hybrid.search(q_emb, question, top_k=k * 3)
        if not retrieved:
            return RetrievalResult(
                answer="抱歉，没有找到相关的知识来回答您的问题。",
                sources=[],
            )

        chunks, scores = zip(*retrieved)
        chunks, scores = list(chunks), list(scores)

        # 3. Rerank
        if self.reranker:
            reranked = self.reranker.rerank(question, chunks, scores)
            chunks = [c for c, _ in reranked]
            scores = [s for _, s in reranked]

        chunks = chunks[:k]
        scores = scores[:k]

        # 4. Knowledge graph augmentation
        kg_context = ""
        if self.settings.knowledge_graph.enabled:
            kg_result = self.kg.query_entity(question, hops=2)
            if kg_result.entities:
                kg_context = kg_result.context_text

        # 5. Build prompt and generate
        context = self._build_context(chunks, kg_context)
        answer = self._generate(question, context)

        return RetrievalResult(
            answer=answer,
            sources=chunks,
            kg_context=kg_context,
            scores=scores,
            metadata={"num_retrieved": len(retrieved), "num_reranked": len(chunks)},
        )

    async def query_async(self, question: str, top_k: int | None = None) -> RetrievalResult:
        """Async wrapper for query."""
        return await asyncio.to_thread(self.query, question, top_k)

    def _build_context(self, chunks: list[Chunk], kg_context: str) -> str:
        """Build the context string for LLM generation."""
        parts: list[str] = []

        if kg_context:
            parts.append(kg_context)
            parts.append("")

        parts.append("## Retrieved Documents\n")
        for i, chunk in enumerate(chunks, 1):
            source_info = f"[{chunk.source}]"
            if chunk.title:
                source_info += f" {chunk.title}"
            if chunk.url:
                source_info += f" ({chunk.url})"
            parts.append(f"### Document {i} {source_info}")
            parts.append(chunk.content)
            parts.append("")

        return "\n".join(parts)

    def _generate(self, question: str, context: str) -> str:
        """Generate answer using LLM with RAG context."""
        system_prompt = """你是一个基于知识库的智能问答助手。请根据以下规则回答问题：

1. 严格基于提供的上下文信息回答，不要编造不存在的内容
2. 如果上下文信息不足以回答问题，明确说明"根据现有知识库，无法完全回答此问题"
3. 引用具体的来源文档编号
4. 回答要准确、简洁、有条理
5. 使用中文回答"""

        user_prompt = f"""## 上下文信息

{context}

## 问题

{question}

请基于上述上下文信息回答问题。"""

        resp = self.llm.chat.completions.create(
            model=self.settings.llm.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.settings.llm.temperature,
            max_tokens=self.settings.llm.max_tokens,
        )
        return resp.choices[0].message.content or ""

    # ── Persistence ─────────────────────────────────────────

    def save(self):
        """Save all indices to disk."""
        index_dir = Path(self.settings.pipeline.index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        if self._faiss_store:
            self.faiss_store.save(index_dir / "faiss")

        if self._kg and self.settings.knowledge_graph.provider == "networkx":
            self.kg.save()

        logger.info(f"All indices saved to {index_dir}")

    def load(self):
        """Load indices from disk."""
        index_dir = Path(self.settings.pipeline.index_dir)

        faiss_path = index_dir / "faiss"
        if (faiss_path / "faiss.index").exists():
            self.faiss_store.load(faiss_path)
            # Rebuild BM25 from loaded chunks
            all_chunks = list(self.faiss_store.chunk_map.values())
            self.bm25.build_index(all_chunks)
            logger.info("Loaded existing indices")

    # ── Stats ───────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Return pipeline statistics."""
        return {
            "faiss_vectors": self.faiss_store.index.ntotal if self._faiss_store else 0,
            "bm25_docs": len(self.bm25._chunks) if self._bm25 else 0,
            "kg_provider": self.settings.knowledge_graph.provider,
            "embedding_model": self.settings.embedding.model_name,
            "llm_model": self.settings.llm.model,
            "reranker": self.settings.reranker.model_name if self.settings.reranker.enabled else "disabled",
            "hybrid_search": self.settings.hybrid_search.enabled,
        }
