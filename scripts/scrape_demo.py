"""
独立爬取演示脚本 —— 不依赖任何 LLM/Embedding，只测试爬虫效果。
运行: python scripts/scrape_demo.py
"""

import asyncio
import sys
from pathlib import Path

# 把项目根目录加入 path
sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
import trafilatura
from bs4 import BeautifulSoup


# ── 爬取目标（真实可访问的中文技术页面）─────────────────────

TARGETS = [
    # 维基百科
    "https://zh.wikipedia.org/wiki/检索增强生成",
    "https://zh.wikipedia.org/wiki/向量数据库",
    "https://zh.wikipedia.org/wiki/知识图谱",
    # 百度百科
    "https://baike.baidu.com/item/Transformer模型",
    # Hugging Face 文档
    "https://huggingface.co/docs/transformers/main/en/model_doc/bge",
    # 技术博客
    "https://www.langchain.com/what-is-rag",
]


async def scrape_one(client: httpx.AsyncClient, url: str) -> dict:
    """爬取单个 URL，返回结构化结果。"""
    try:
        resp = await client.get(url, follow_redirects=True)
        if resp.status_code != 200:
            return {"url": url, "error": f"HTTP {resp.status_code}", "status": "fail"}

        html = resp.text

        # 方法 1: trafilatura（主力，擅长提取正文、去广告/导航）
        text_trafilatura = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_precision=True,
        )

        # 方法 2: BeautifulSoup（后备，通用 HTML 解析）
        soup = BeautifulSoup(html, "html.parser")
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # 去噪
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        text_bs4 = soup.get_text(separator="\n", strip=True)

        # 取最佳结果
        content = text_trafilatura if text_trafilatura and len(text_trafilatura) > 200 else text_bs4

        return {
            "url": url,
            "title": title,
            "content_length": len(content),
            "content_preview": content[:500],
            "method": "trafilatura" if text_trafilatura and len(text_trafilatura) > 200 else "bs4",
            "html_size": len(html),
            "status": "ok",
        }
    except Exception as e:
        return {"url": url, "error": str(e), "status": "fail"}


async def main():
    print("=" * 70)
    print("  Advanced RAG — 爬取演示")
    print("  仅测试爬虫，不调用 LLM / Embedding")
    print("=" * 70)

    headers = {"User-Agent": "AdvancedRAG/1.0 (Research Bot)"}
    async with httpx.AsyncClient(timeout=30, headers=headers) as client:
        tasks = [scrape_one(client, url) for url in TARGETS]
        results = await asyncio.gather(*tasks)

    success = 0
    fail = 0
    for i, r in enumerate(results, 1):
        print(f"\n{'─' * 70}")
        print(f"[{i}] {r['url']}")
        print(f"{'─' * 70}")

        if r["status"] == "fail":
            print(f"  ❌ 失败: {r.get('error', 'unknown')}")
            fail += 1
            continue

        success += 1
        print(f"  标题: {r['title']}")
        print(f"  HTML大小: {r['html_size']:,} 字节")
        print(f"  提取正文: {r['content_length']:,} 字符")
        print(f"  提取方法: {r['method']}")
        print(f"  内容预览:")
        preview = r["content_preview"].replace("\n", "\n    ")
        print(f"    {preview}...")

    print(f"\n{'=' * 70}")
    print(f"  结果: {success} 成功 / {fail} 失败 / {len(TARGETS)} 总计")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    asyncio.run(main())
