"""Web scraping: crawl4ai + httpx + trafilatura for content extraction."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from loguru import logger

from src.config import ScraperConfig
from src.document_processor import Document


@dataclass
class ScrapedPage:
    url: str
    title: str
    content: str
    html: str = ""
    status_code: int = 200
    links: list[str] | None = None


class WebScraper:
    """Async web scraper with robots.txt compliance and content extraction."""

    def __init__(self, config: ScraperConfig):
        self.config = config
        self._visited: set[str] = set()
        self._robots_cache: dict[str, RobotFileParser] = {}

    # ── Public API ──────────────────────────────────────────

    async def scrape_urls(self, urls: list[str]) -> list[Document]:
        """Scrape a list of URLs and return Documents."""
        sem = asyncio.Semaphore(self.config.concurrency)
        async with httpx.AsyncClient(
            timeout=self.config.timeout,
            headers={"User-Agent": self.config.user_agent},
            follow_redirects=True,
        ) as client:
            tasks = [self._scrape_one(client, url, sem) for url in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        docs: list[Document] = []
        for r in results:
            if isinstance(r, Exception):
                logger.warning(f"Scrape error: {r}")
                continue
            if isinstance(r, ScrapedPage):
                docs.append(self._to_document(r))
        logger.info(f"Scraped {len(docs)}/{len(urls)} pages")
        return docs

    async def crawl(self, seed_urls: list[str], max_pages: int | None = None) -> list[Document]:
        """BFS crawl starting from seed URLs."""
        max_pages = max_pages or self.config.max_pages
        queue: asyncio.Queue[str] = asyncio.Queue()
        for u in seed_urls:
            await queue.put(u)

        docs: list[Document] = []
        sem = asyncio.Semaphore(self.config.concurrency)
        async with httpx.AsyncClient(
            timeout=self.config.timeout,
            headers={"User-Agent": self.config.user_agent},
            follow_redirects=True,
        ) as client:
            while not queue.empty() and len(self._visited) < max_pages:
                batch: list[str] = []
                while not queue.empty() and len(batch) < self.config.concurrency:
                    url = await queue.get()
                    if url not in self._visited:
                        batch.append(url)
                        self._visited.add(url)

                tasks = [self._scrape_one(client, u, sem) for u in batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for r in results:
                    if isinstance(r, ScrapedPage):
                        docs.append(self._to_document(r))
                        # Enqueue discovered links
                        if r.links:
                            for link in r.links[:10]:  # limit per-page links
                                if link not in self._visited:
                                    await queue.put(link)

        logger.info(f"Crawl complete: {len(docs)} pages from {len(self._visited)} visited")
        return docs

    # ── Internal ────────────────────────────────────────────

    async def _scrape_one(
        self, client: httpx.AsyncClient, url: str, sem: asyncio.Semaphore
    ) -> ScrapedPage | None:
        async with sem:
            if self.config.respect_robots and not await self._allowed(client, url):
                logger.debug(f"Blocked by robots.txt: {url}")
                return None
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    logger.warning(f"HTTP {resp.status_code}: {url}")
                    return None

                html = resp.text
                content = self._extract_content(html, url)
                title = self._extract_title(html)
                links = self._extract_links(html, url) if self.config.respect_robots else None

                return ScrapedPage(
                    url=url,
                    title=title,
                    content=content,
                    html=html,
                    status_code=resp.status_code,
                    links=links,
                )
            except Exception as e:
                logger.warning(f"Failed to scrape {url}: {e}")
                return None

    def _extract_content(self, html: str, url: str) -> str:
        """Extract main text content from HTML using trafilatura."""
        import trafilatura

        text = trafilatura.extract(
            html,
            url=str(url),
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_precision=True,
        )
        if text and len(text) > 100:
            return text

        # Fallback: BeautifulSoup
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)

    def _extract_title(self, html: str) -> str:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            return soup.title.string.strip()
        h1 = soup.find("h1")
        return h1.get_text(strip=True) if h1 else ""

    def _extract_links(self, html: str, base_url: str) -> list[str]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        links: list[str] = []
        for a in soup.find_all("a", href=True):
            href = urljoin(base_url, a["href"])
            parsed = urlparse(href)
            if parsed.scheme in ("http", "https") and parsed.netloc:
                # Same-domain only
                if parsed.netloc == urlparse(base_url).netloc:
                    links.append(href.split("#")[0])
        return list(set(links))

    async def _allowed(self, client: httpx.AsyncClient, url: str) -> bool:
        """Check robots.txt."""
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            rp = RobotFileParser()
            try:
                resp = await client.get(f"{origin}/robots.txt", timeout=5)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                else:
                    rp.allow_all = True
            except Exception:
                rp.allow_all = True
            self._robots_cache[origin] = rp
        return self._robots_cache[origin].can_fetch(self.config.user_agent, url)

    def _to_document(self, page: ScrapedPage) -> Document:
        return Document(
            content=page.content,
            source="web",
            title=page.title,
            url=page.url,
            metadata={"status_code": page.status_code},
        )


class Crawl4AIScraper:
    """Alternative scraper using crawl4ai library (async-first, JS-rendered pages)."""

    def __init__(self, config: ScraperConfig):
        self.config = config

    async def scrape(self, urls: list[str]) -> list[Document]:
        from crawl4ai import AsyncWebCrawler, CrawlerRunConfig

        run_config = CrawlerRunConfig(
            word_count_threshold=100,
            exclude_external_links=True,
        )

        docs: list[Document] = []
        async with AsyncWebCrawler() as crawler:
            for url in urls:
                try:
                    result = await crawler.arun(url=url, config=run_config)
                    if result.success:
                        doc = Document(
                            content=result.markdown,
                            source="crawl4ai",
                            title=result.metadata.get("title", "") if result.metadata else "",
                            url=url,
                            metadata={"method": "crawl4ai"},
                        )
                        docs.append(doc)
                    else:
                        logger.warning(f"crawl4ai failed: {url}")
                except Exception as e:
                    logger.warning(f"crawl4ai error for {url}: {e}")

        logger.info(f"Crawl4AI scraped {len(docs)}/{len(urls)} pages")
        return docs
