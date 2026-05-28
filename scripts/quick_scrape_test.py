"""
最简爬取测试 —— 只需 httpx + trafilatura，无需其他依赖。
运行: python scripts/quick_scrape_test.py
"""

import asyncio
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import httpx
import trafilatura
from bs4 import BeautifulSoup


# 国内可访问的 RAG/向量数据库/知识图谱相关文章
URLS = [
    "https://www.runoob.com/ai-agent/retrieval-augmented-generation.html",
    "https://www.cnblogs.com/yupi/p/19914426",
]


async def scrape_one(client, url):
    """爬取单个 URL，返回结果字典。"""
    try:
        resp = await client.get(url, follow_redirects=True)
        html = resp.text

        # trafilatura 提取正文 (url 必须是 str 类型)
        content = trafilatura.extract(
            html, url=str(resp.url),
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )

        # BeautifulSoup 提取标题
        soup = BeautifulSoup(html, "html.parser")
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # 如果 trafilatura 提取失败，用 BS4 后备
        if not content or len(content) < 100:
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
                tag.decompose()
            content = soup.get_text(separator="\n", strip=True)
            method = "bs4"
        else:
            method = "trafilatura"

        return {
            "url": url,
            "title": title,
            "html_size": len(html),
            "content_len": len(content) if content else 0,
            "content": content or "",
            "method": method,
            "ok": bool(content and len(content) > 100),
        }
    except Exception as e:
        return {"url": url, "ok": False, "error": str(e), "content": "", "content_len": 0, "html_size": 0, "title": "", "method": "none"}


async def main():
    print("=" * 65)
    print("  Advanced RAG — 爬取效果演示")
    print("=" * 65)
    print(f"\n目标 URL ({len(URLS)} 个):")
    for u in URLS:
        print(f"  - {u}")

    async with httpx.AsyncClient(
        timeout=30,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    ) as client:
        results = await asyncio.gather(*[scrape_one(client, u) for u in URLS])

    ok_count = 0
    for i, r in enumerate(results, 1):
        print(f"\n{'=' * 65}")
        print(f"[{i}] {r['url']}")
        print(f"{'=' * 65}")

        if not r["ok"]:
            print(f"  FAIL: {r.get('error', 'content too short')}")
            continue

        ok_count += 1
        print(f"  Title : {r['title']}")
        print(f"  HTML  : {r['html_size']:,} bytes")
        print(f"  Text  : {r['content_len']:,} chars")
        print(f"  Method: {r['method']}")
        print(f"  Preview (first 500 chars):")
        print(f"  +{'-' * 60}+")
        for line in r["content"][:500].split("\n"):
            line = line.strip()
            if line:
                print(f"  | {line[:58]:<58} |")
        print(f"  +{'-' * 60}+")

    print(f"\n{'=' * 65}")
    print(f"  Result: {ok_count}/{len(URLS)} succeeded")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    asyncio.run(main())
