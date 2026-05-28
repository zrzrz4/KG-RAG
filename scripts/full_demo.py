"""完整实例演示：展示 RAG 系统每个阶段的实际输出。"""

import asyncio
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import numpy as np
from src.config import load_settings, DocumentProcessingConfig, ScraperConfig
from src.document_processor import Document, DocumentProcessor
from src.embeddings import EmbeddingService
from src.vector_store import FAISSVectorStore, BM25Retriever, HybridSearchEngine
from src.scraper import WebScraper


async def demo():
    settings = load_settings()

    print("=" * 70)
    print("  Advanced RAG 完整实例演示")
    print("=" * 70)

    # ============================================================
    # 阶段 1: 网页爬取
    # ============================================================
    print("\n" + "=" * 70)
    print("  阶段 1: 网页爬取 (httpx + trafilatura)")
    print("=" * 70)

    scraper = WebScraper(ScraperConfig())
    urls = [
        "https://www.runoob.com/ai-agent/retrieval-augmented-generation.html",
        "https://www.cnblogs.com/yupi/p/19914426",
    ]
    docs = await scraper.scrape_urls(urls)

    for i, doc in enumerate(docs, 1):
        print(f"\n  [{i}] {doc.title}")
        print(f"      URL: {doc.url}")
        print(f"      正文长度: {len(doc.content):,} 字符")
        print(f"      内容预览:")
        for line in doc.content[:200].split("\n"):
            line = line.strip()
            if line:
                print(f"        {line}")

    # ============================================================
    # 阶段 2: 文档分块
    # ============================================================
    print("\n" + "=" * 70)
    print("  阶段 2: 文档分块 (RecursiveCharacterTextSplitter)")
    print("=" * 70)

    proc_config = DocumentProcessingConfig(chunk_size=512, chunk_overlap=64, splitter="recursive")
    processor = DocumentProcessor(proc_config)
    chunks = processor.process_batch(docs)

    print(f"\n  分块策略: 递归字符切割, chunk_size=512, overlap=64")
    print(f"  总分块数: {len(chunks)}")
    print(f"\n  前 5 个分块:")
    for i, c in enumerate(chunks[:5], 1):
        preview = c.content[:80].replace("\n", " ")
        print(f"    [{i}] doc={c.doc_id[:8]}  len={len(c.content):4d}  \"{preview}...\"")

    # ============================================================
    # 阶段 3: 向量化
    # ============================================================
    print("\n" + "=" * 70)
    print("  阶段 3: 向量化 (BGE-small-zh-v1.5, 512维)")
    print("=" * 70)

    embedder = EmbeddingService(settings.embedding)
    texts = [c.content for c in chunks]
    embeddings = embedder.embed_texts(texts)

    for chunk, emb in zip(chunks, embeddings):
        chunk.embedding = emb

    print(f"\n  模型: {settings.embedding.model_name}")
    print(f"  设备: {settings.embedding.device}")
    print(f"  向量维度: {embeddings.shape[1]}")
    print(f"  向量矩阵: {embeddings.shape}")
    print(f"\n  示例向量 (前 10 维):")
    print(f"    chunk[0]: {[round(x, 4) for x in embeddings[0][:10].tolist()]}")
    print(f"    chunk[1]: {[round(x, 4) for x in embeddings[1][:10].tolist()]}")

    # 计算余弦相似度
    sim_01 = float(np.dot(embeddings[0], embeddings[1]) / (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])))
    sim_0_last = float(np.dot(embeddings[0], embeddings[-1]) / (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[-1])))
    print(f"\n  余弦相似度:")
    print(f"    chunk[0] vs chunk[1]:   {sim_01:.4f} (相邻块, 应该较高)")
    print(f"    chunk[0] vs chunk[-1]:  {sim_0_last:.4f} (远距离块, 应该较低)")

    # ============================================================
    # 阶段 4: 构建索引
    # ============================================================
    print("\n" + "=" * 70)
    print("  阶段 4: 构建 FAISS + BM25 索引")
    print("=" * 70)

    faiss_store = FAISSVectorStore(settings.vector_store, embeddings.shape[1])
    faiss_store.add_chunks(chunks)

    bm25 = BM25Retriever()
    bm25.build_index(chunks)

    print(f"\n  FAISS 索引:")
    print(f"    类型: {settings.vector_store.faiss.index_type}")
    print(f"    向量数: {faiss_store.index.ntotal}")
    print(f"    维度: {faiss_store.index.d}")
    print(f"\n  BM25 索引:")
    print(f"    文档数: {len(bm25._chunks)}")
    print(f"    分词器: jieba 中文分词")

    # ============================================================
    # 阶段 5: 混合检索
    # ============================================================
    print("\n" + "=" * 70)
    print("  阶段 5: 混合检索 (FAISS Dense + BM25 Sparse + RRF Fusion)")
    print("=" * 70)

    hybrid = HybridSearchEngine(faiss_store, bm25, settings.hybrid_search)

    query = "什么是RAG？检索增强生成的原理是什么？"
    print(f"\n  查询: \"{query}\"")
    print(f"  融合策略: Dense(w={settings.hybrid_search.dense_weight}) + BM25(w={settings.hybrid_search.bm25_weight})")

    q_emb = embedder.embed_query(query)

    # Dense 结果
    dense_results = faiss_store.search(q_emb, top_k=5)
    print(f"\n  --- Dense 检索 (FAISS 向量检索) ---")
    for rank, (c, score) in enumerate(dense_results[:3], 1):
        preview = c.content[:60].replace("\n", " ")
        print(f"    [{rank}] score={score:.4f}  {preview}...")

    # BM25 结果
    bm25_results = bm25.search(query, top_k=5)
    print(f"\n  --- Sparse 检索 (BM25 关键词检索) ---")
    for rank, (c, score) in enumerate(bm25_results[:3], 1):
        preview = c.content[:60].replace("\n", " ")
        print(f"    [{rank}] score={score:.4f}  {preview}...")

    # 混合结果
    hybrid_results = hybrid.search(q_emb, query, top_k=5)
    print(f"\n  --- 混合检索 (RRF Fusion) ---")
    for rank, (c, score) in enumerate(hybrid_results[:3], 1):
        preview = c.content[:60].replace("\n", " ")
        print(f"    [{rank}] score={score:.6f}  {preview}...")

    # ============================================================
    # 阶段 6: LLM 生成
    # ============================================================
    print("\n" + "=" * 70)
    print("  阶段 6: LLM 生成 (mimo-v2.5-pro)")
    print("=" * 70)

    from openai import OpenAI
    import os

    client = OpenAI(
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
    )

    # 拼接检索结果作为上下文
    context_parts = []
    for i, (c, score) in enumerate(hybrid_results[:3], 1):
        context_parts.append(f"[文档{i}] {c.title}: {c.content}")
    context = "\n".join(context_parts)

    system_prompt = "你是基于知识库的问答助手。严格基于上下文回答，引用来源编号。用中文回答。"
    user_prompt = f"上下文：\n{context[:3000]}\n\n问题：{query}"

    print(f"\n  System Prompt: {system_prompt}")
    print(f"  检索到 {len(hybrid_results[:3])} 个文档作为上下文")
    print(f"  上下文长度: {len(context[:3000]):,} 字符")
    print(f"  调用 mimo-v2.5-pro 生成回答...")
    print(f"\n  {'─' * 60}")
    print(f"  LLM 回答:")
    print(f"  {'─' * 60}")

    resp = client.chat.completions.create(
        model="mimo-v2.5-pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=1000,
    )
    answer = resp.choices[0].message.content
    for line in answer.split("\n"):
        print(f"  {line}")

    # ============================================================
    # 总结
    # ============================================================
    print(f"\n{'=' * 70}")
    print(f"  流程完成！各阶段技术栈总结:")
    print(f"{'=' * 70}")
    print(f"  [1] 爬取:   httpx + trafilatura        -> {len(docs)} 个页面")
    print(f"  [2] 分块:   RecursiveTextSplitter       -> {len(chunks)} 个分块 (512字符)")
    print(f"  [3] 向量化: BGE-small-zh-v1.5           -> {embeddings.shape[1]}维 x {embeddings.shape[0]}个")
    print(f"  [4] 索引:   FAISS(Flat) + BM25(jieba)   -> 双路索引")
    print(f"  [5] 检索:   Dense + Sparse + RRF Fusion -> 混合排序")
    print(f"  [6] 生成:   mimo-v2.5-pro               -> RAG 回答")


if __name__ == "__main__":
    asyncio.run(demo())
