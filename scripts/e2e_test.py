"""端到端测试: 爬取 → 分块 → 向量化 → 检索 → LLM 生成。"""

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
    # 关闭 KG 抽取以加速测试
    settings.knowledge_graph.enabled = False
    pipeline = RAGPipeline(settings)

    print("=" * 65)
    print("  End-to-End RAG Test")
    print(f"  LLM: {settings.llm.model} @ {settings.llm.base_url}")
    print("=" * 65)

    # 1. 爬取
    urls = [
        "https://www.runoob.com/ai-agent/retrieval-augmented-generation.html",
        "https://www.cnblogs.com/yupi/p/19914426",
    ]
    print(f"\n[1] 爬取 {len(urls)} 个页面...")
    count = await pipeline.ingest_urls(urls)
    print(f"    索引了 {count} 个分块")

    # 2. 查询（含 LLM 生成）
    questions = [
        "什么是RAG？请用简单的话解释。",
        "RAG有哪些主流的优化方法？",
    ]

    for q in questions:
        print(f"\n{'─' * 65}")
        print(f"Q: {q}")
        print(f"{'─' * 65}")

        result = await pipeline.query_async(q, top_k=3)
        print(f"\nA: {result.answer}")
        print(f"\n参考来源: {len(result.sources)} 个文档")
        for i, src in enumerate(result.sources, 1):
            print(f"  [{i}] {src.title or src.source}")

    # 3. 保存
    pipeline.save()
    print(f"\n{'=' * 65}")
    print("  Done!")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    asyncio.run(main())
