"""
完整 RAG 流程演示 —— 爬取 → 分块 → 向量化 → 检索。
运行: python scripts/full_pipeline_demo.py

不需要 OPENAI_API_KEY（纯检索演示，不调用 LLM 生成）。
如需完整问答（含 LLM 生成），启动 API 后通过 /query 端点调用。
"""

import asyncio
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))

# 加载 .env
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import httpx
import trafilatura
from bs4 import BeautifulSoup

from src.config import load_settings, DocumentProcessingConfig
from src.document_processor import Document, DocumentProcessor
from src.embeddings import EmbeddingService
from src.vector_store import FAISSVectorStore, BM25Retriever, HybridSearchEngine


# ── 国内可访问的 RAG 技术文章 ───────────────────────────────

TARGETS = [
    "https://www.runoob.com/ai-agent/retrieval-augmented-generation.html",
    "https://www.cnblogs.com/yupi/p/19914426",
]


async def fetch_pages() -> list[Document]:
    """爬取真实网页，返回 Document 列表。"""
    docs: list[Document] = []
    async with httpx.AsyncClient(
        timeout=30,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    ) as client:
        for url in TARGETS:
            try:
                resp = await client.get(url)
                html = resp.text

                # 提取正文
                content = trafilatura.extract(
                    html, url=str(resp.url),
                    include_comments=False,
                    include_tables=True,
                    favor_precision=True,
                )
                if not content or len(content) < 200:
                    print(f"  [SKIP] 内容过短: {url}")
                    continue

                # 提取标题
                soup = BeautifulSoup(html, "html.parser")
                title = soup.title.string.strip() if soup.title and soup.title.string else ""

                doc = Document(
                    content=content,
                    source="web",
                    title=title,
                    url=url,
                    metadata={"domain": str(resp.url).split("/")[2]},
                )
                docs.append(doc)
                print(f"  [OK] {title} ({len(content):,} chars)")

            except Exception as e:
                print(f"  [ERR] {url}: {e}")

    return docs


async def main():
    print("=" * 65)
    print("  Advanced RAG — 完整流程演示")
    print("  爬取 -> 清洗 -> 分块 -> Embedding -> FAISS+BM25 -> 检索")
    print("=" * 65)

    # ─────────────────────────────────────────────────────────
    # Step 1: 爬取
    # ─────────────────────────────────────────────────────────
    print("\n[Step 1] 爬取网页内容")
    print("-" * 50)
    docs = await fetch_pages()
    print(f"\n  共爬取 {len(docs)} 个页面")

    if not docs:
        print("  没有爬取到内容，退出")
        return

    # ─────────────────────────────────────────────────────────
    # Step 2: 分块
    # ─────────────────────────────────────────────────────────
    print(f"\n[Step 2] 文档分块 (recursive, chunk_size=512)")
    print("-" * 50)

    proc_config = DocumentProcessingConfig(
        chunk_size=512,
        chunk_overlap=64,
        splitter="recursive",
    )
    processor = DocumentProcessor(proc_config)
    chunks = processor.process_batch(docs)

    for i, c in enumerate(chunks[:3]):
        preview = c.content[:80].replace("\n", " ")
        print(f"  Chunk {i+1}: [{c.source}] {preview}...")

    if len(chunks) > 3:
        print(f"  ... 共 {len(chunks)} 个分块")
    print(f"  总计: {len(chunks)} 个分块")

    # ─────────────────────────────────────────────────────────
    # Step 3: Embedding
    # ─────────────────────────────────────────────────────────
    settings = load_settings()
    print(f"\n[Step 3] 向量化 (模型: {settings.embedding.model_name}, 设备: {settings.embedding.device})")
    print("-" * 50)

    embedder = EmbeddingService(settings.embedding)
    texts = [c.content for c in chunks]

    print(f"  编码 {len(texts)} 个文本...")
    embeddings = embedder.embed_texts(texts)

    for chunk, emb in zip(chunks, embeddings):
        chunk.embedding = emb

    print(f"  向量维度: {embeddings.shape[1]}")
    print(f"  向量矩阵: {embeddings.shape}")

    # ─────────────────────────────────────────────────────────
    # Step 4: 构建索引
    # ─────────────────────────────────────────────────────────
    print(f"\n[Step 4] 构建 FAISS + BM25 索引")
    print("-" * 50)

    faiss_store = FAISSVectorStore(settings.vector_store, embeddings.shape[1])
    faiss_store.add_chunks(chunks)
    print(f"  FAISS: {faiss_store.index.ntotal} vectors (index_type={settings.vector_store.faiss.index_type})")

    bm25 = BM25Retriever()
    bm25.build_index(chunks)
    print(f"  BM25: {len(bm25._chunks)} documents")

    hybrid = HybridSearchEngine(faiss_store, bm25, settings.hybrid_search)
    print(f"  Hybrid: FAISS(w={settings.hybrid_search.dense_weight}) + BM25(w={settings.hybrid_search.bm25_weight})")

    # ─────────────────────────────────────────────────────────
    # Step 5: 测试检索
    # ─────────────────────────────────────────────────────────
    test_queries = [
        "什么是RAG？检索增强生成的原理是什么？",
        "RAG有哪些常见的优化策略？",
        "向量数据库在RAG中起什么作用？",
        "如何解决RAG中的幻觉问题？",
    ]

    print(f"\n[Step 5] 测试混合检索 ({len(test_queries)} 条查询)")
    print("-" * 50)

    for query in test_queries:
        print(f"\n  Q: {query}")

        q_emb = embedder.embed_query(query)
        results = hybrid.search(q_emb, query, top_k=3)

        for rank, (chunk, score) in enumerate(results, 1):
            preview = chunk.content[:100].replace("\n", " ")
            print(f"    [{rank}] score={score:.4f} | {chunk.title[:30] if chunk.title else chunk.source}")
            print(f"        {preview}...")

    # ─────────────────────────────────────────────────────────
    # Step 6: 持久化
    # ─────────────────────────────────────────────────────────
    print(f"\n[Step 6] 保存索引")
    print("-" * 50)
    index_dir = Path(settings.pipeline.index_dir) / "faiss"
    faiss_store.save(index_dir)
    print(f"  Saved to: {index_dir}")

    # ─────────────────────────────────────────────────────────
    # 统计
    # ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("  流程完成！")
    print(f"{'=' * 65}")
    print(f"  爬取页面:   {len(docs)}")
    print(f"  文本分块:   {len(chunks)}")
    print(f"  向量维度:   {embeddings.shape[1]}")
    print(f"  FAISS 索引: {faiss_store.index.ntotal} vectors")
    print(f"  BM25 文档:  {len(bm25._chunks)}")
    print(f"  测试查询:   {len(test_queries)} 条")
    print(f"\n  启动完整问答（含 LLM 生成）:")
    print(f"    uvicorn src.api:app --port 8000")
    print(f"    streamlit run src.ui.py --port 8501")


if __name__ == "__main__":
    asyncio.run(main())
