"""Parallel web search pinned to the simulation date with Parallel Lookback."""

import json
from datetime import date
from typing import Any, Callable, Dict, List, Optional
from urllib import error, parse, request

from .base import Article, BaseSearchTool, SearchResult


class ParallelSearchTool(BaseSearchTool):
    """Parallel /v1/search backend with SearchResult-compatible output.

    Every request sets ``advanced_settings.fetch_policy.as_of``, so each page's
    title, date and excerpts come from the newest copy Parallel captured at or
    before the cutoff, and pages with no such copy are left out. Parallel rounds
    the cutoff down to the start of the UTC hour, so the 23:59:59Z sent here
    (the same string as Exa and Perplexity) acts as 23:00Z. Ranking still uses
    Parallel's current signals. Docs: https://docs.parallel.ai/search/lookback
    """

    ENDPOINT = "https://api.parallel.ai/v1/search"
    # Every search fetches the API maximum, drops results after the cutoff or
    # before from_date, and keeps the first max_results, as Exa and Perplexity do.
    MAX_RESULTS = 20
    # Total excerpt budget across the 20 results: Exa's 2000 characters each.
    # Parallel splits it itself (about 0.4-4K per result, median ~2K, Dec 2026);
    # without it the total depends on the query and the mode.
    SNIPPET_CHARS = 2000
    # Parallel's default mode. turbo/fast cost $1 and basic/advanced $5 per
    # 1,000 requests, plus $1 per 1,000 for each result past the 10th.
    MODE = "advanced"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        urlopen: Optional[Callable[..., Any]] = None,
    ):
        self._api_key = api_key or self._load_api_key()
        self._timeout = timeout
        self._urlopen = urlopen or request.urlopen
        self._articles: Dict[str, Article] = {}

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    @property
    def chunk_tokens(self) -> Optional[int]:
        return None

    def search(
        self,
        query: str,
        max_results: int = 10,
        max_date: Optional[date] = None,
        search_type: str = "hybrid",
        min_date: Optional[date] = None,
    ) -> List[SearchResult]:
        if max_date is None:
            raise ValueError("Parallel search needs max_date; without an as_of cutoff it returns today's web")

        # search_queries is required (keyword queries, cut to 200 characters by
        # the API with a warning); objective carries the full query.
        body: Dict[str, Any] = {
            "mode": self.MODE,
            "objective": query,
            "search_queries": [query],
            "max_chars_total": self.MAX_RESULTS * self.SNIPPET_CHARS,
            "advanced_settings": {
                "max_results": self.MAX_RESULTS,
                "fetch_policy": {"as_of": f"{max_date.isoformat()}T23:59:59Z"},
            },
        }

        req = request.Request(
            self.ENDPOINT,
            data=json.dumps(body).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key or "",
                "User-Agent": "forecast-sim",
            },
        )
        try:
            with self._urlopen(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read())
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"Parallel API HTTP {exc.code}: {detail}") from exc

        results: List[SearchResult] = []
        for rank, item in enumerate(payload.get("results") or [], 1):
            if len(results) >= max_results:
                break
            published = item.get("publish_date")
            pub_date = date.fromisoformat(published[:10]) if published else None
            # Page contents are pinned, but Parallel's estimated publish date
            # can fall after the cutoff. Undated pages are kept.
            if pub_date and pub_date > max_date:
                continue
            # from_date is applied here rather than with source_policy.after_date,
            # matching Exa and Perplexity; undated pages cannot satisfy it.
            if min_date and (pub_date is None or pub_date < min_date):
                continue
            snippet = "\n\n".join(e for e in item.get("excerpts") or [] if e)
            if not snippet:
                continue

            url = str(item.get("url") or "")
            title = str(item.get("title") or "")
            source = parse.urlsplit(url).netloc.removeprefix("www.")
            article_id = url or f"parallel:{rank}"
            self._articles[article_id] = Article(
                id=article_id,
                title=title,
                source=source,
                date=pub_date,
                content=snippet,
                url=url,
                description=snippet[:500],
            )
            results.append(
                SearchResult(
                    article_id=article_id,
                    title=title,
                    source=source,
                    date=pub_date,
                    date_publish=pub_date,
                    snippet=snippet,
                    score=float(self.MAX_RESULTS - rank + 1),
                    url=url,
                )
            )
        return results

    def get_article(self, article_id: str) -> Optional[Article]:
        return self._articles.get(article_id)

    @staticmethod
    def _load_api_key() -> str:
        # File only: harness subprocesses inherit the driver's environment, so a
        # key in an env var would be readable from inside the sandbox.
        try:
            from configs.parallel_search_api import PARALLEL_SEARCH_API_KEY
        except ImportError:
            return ""
        return PARALLEL_SEARCH_API_KEY
