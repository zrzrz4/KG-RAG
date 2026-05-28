"""Configuration management with Pydantic Settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

CONFIG_DIR = Path(__file__).parent.parent / "config"
DEFAULT_CONFIG = CONFIG_DIR / "settings.yaml"


# ── Sub-models ──────────────────────────────────────────────

class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout: int = 60

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")


class EmbeddingConfig(BaseModel):
    provider: str = "sentence-transformers"
    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024
    batch_size: int = 32
    device: str = "cuda"
    normalize: bool = True


class FAISSConfig(BaseModel):
    index_type: str = "IVF_PQ"
    nlist: int = 256
    nprobe: int = 32
    m_pq: int = 64
    use_gpu: bool = False
    ef_search: int = 64
    ef_construction: int = 200


class ChromaConfig(BaseModel):
    collection_name: str = "rag_docs"
    persist_dir: str = "./data/chroma"


class VectorStoreConfig(BaseModel):
    provider: str = "faiss"
    faiss: FAISSConfig = FAISSConfig()
    chroma: ChromaConfig = ChromaConfig()
    similarity_top_k: int = 10


class HybridSearchConfig(BaseModel):
    enabled: bool = True
    bm25_weight: float = 0.3
    dense_weight: float = 0.7
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rerank_top_k: int = 5


class RerankerConfig(BaseModel):
    enabled: bool = True
    provider: str = "cross-encoder"
    model_name: str = "BAAI/bge-reranker-v2-m3"
    top_k: int = 5
    batch_size: int = 16


class Neo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password_env: str = "NEO4J_PASSWORD"
    database: str = "rag_kg"

    def resolve(self):
        """Override with env vars if set."""
        self.uri = os.environ.get("NEO4J_URI", self.uri)
        self.username = os.environ.get("NEO4J_USERNAME", self.username)
        self.database = os.environ.get("NEO4J_DATABASE", self.database)

    @property
    def password(self) -> str:
        return os.environ.get(self.password_env, "password")


class NetworkXConfig(BaseModel):
    graph_path: str = "./data/knowledge_graph.gml"


class EntityExtractionConfig(BaseModel):
    model: str = "gpt-4o-mini"
    max_entities: int = 50
    relation_types: list[str] = Field(
        default_factory=lambda: ["IS_A", "PART_OF", "RELATED_TO", "CAUSES", "USED_FOR"]
    )


class KnowledgeGraphConfig(BaseModel):
    enabled: bool = True
    provider: str = "neo4j"
    neo4j: Neo4jConfig = Neo4jConfig()
    networkx: NetworkXConfig = NetworkXConfig()
    entity_extraction: EntityExtractionConfig = EntityExtractionConfig()


class DocumentProcessingConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64
    splitter: str = "semantic"
    semantic_breakpoint: int = 85
    min_chunk_size: int = 100
    max_chunk_size: int = 1500
    metadata_extraction: bool = True


class ScraperConfig(BaseModel):
    max_pages: int = 50
    concurrency: int = 5
    timeout: int = 30
    user_agent: str = "AdvancedRAG/1.0 (Research Bot)"
    respect_robots: bool = True


class ContentFilterConfig(BaseModel):
    min_length: int = 200
    remove_boilerplate: bool = True
    extract_main_content: bool = True


class PipelineConfig(BaseModel):
    cache_dir: str = "./data/cache"
    index_dir: str = "./data/indexes"
    log_level: str = "INFO"
    max_concurrent_queries: int = 10
    query_cache_ttl: int = 3600


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    rate_limit: str = "60/minute"


class UIConfig(BaseModel):
    port: int = 8501
    theme: str = "dark"
    max_history: int = 50


# ── Root Config ─────────────────────────────────────────────

class Settings(BaseSettings):
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    hybrid_search: HybridSearchConfig = HybridSearchConfig()
    reranker: RerankerConfig = RerankerConfig()
    knowledge_graph: KnowledgeGraphConfig = KnowledgeGraphConfig()
    document_processing: DocumentProcessingConfig = DocumentProcessingConfig()
    scraper: ScraperConfig = ScraperConfig()
    pipeline: PipelineConfig = PipelineConfig()
    api: APIConfig = APIConfig()
    ui: UIConfig = UIConfig()

    model_config = {"arbitrary_types_allowed": True}


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load settings from YAML file, falling back to defaults."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return Settings(**data)
    return Settings()
