"""演示脚本: 爬取真实网页 → 分块 → 向量化 → 检索 → LLM 生成。"""

import asyncio
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from src.config import load_settings
from src.rag_pipeline import RAGPipeline


async def main():
    settings = load_settings()
    pipeline = RAGPipeline(settings)

    print("=" * 60)
    print("  Advanced RAG Demo")
    print(f"  LLM: {settings.llm.model}")
    print(f"  Embedding: {settings.embedding.model_name}")
    print("=" * 60)

    # ── 1. 爬取网页 ──────────────────────────────────────────
    urls = [
        "https://www.runoob.com/ai-agent/retrieval-augmented-generation.html",
        "https://www.cnblogs.com/yupi/p/19914426",
    ]
    print(f"\n[1] 爬取 {len(urls)} 个网页...")
    count = await pipeline.ingest_urls(urls)
    print(f"    -> 索引了 {count} 个分块")

    # ── 2. 保存索引 ──────────────────────────────────────────
    pipeline.save()
    print("[2] 索引已保存到磁盘")

    # ── 3. 问答 ──────────────────────────────────────────────
    questions = [
        "什么是检索增强生成(RAG)？它有哪些优势？",
        "向量数据库在RAG中起什么作用？",
        "RAG有哪些主流的优化方法？",
    ]

    for q in questions:
        print(f"\n{'─' * 60}")
        print(f"Q: {q}")
        print(f"{'─' * 60}")
        result = await pipeline.query_async(q, top_k=3)
        print(f"\nA: {result.answer}")
        print(f"\nSources: {len(result.sources)} docs")

    # ── 4. 统计 ──────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("Stats:")
    for k, v in pipeline.stats().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
