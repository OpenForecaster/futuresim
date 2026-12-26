"""Perplexity web search pinned to the simulation date with Time Machine."""

import json
import random
import time
from datetime import date
from typing import Any, Callable, Dict, List, Optional
from urllib import error, parse, request

from .base import Article, BaseSearchTool, SearchResult


class PerplexitySearchTool(BaseSearchTool):
    """Perplexity /search backend with SearchResult-compatible output.

    Every request sets ``snapshot_as_of``, so Perplexity only searches pages it
    saved by the cutoff, and each result's title, snippet and date come from the
    newest copy saved at or before it. The cutoff is compared with when a copy
    was saved, not with a date shown on the page, and may be at most 365 days
    back. Docs: https://docs.perplexity.ai/docs/search/time-machine
    """

    ENDPOINT = "https://api.perplexity.ai/search"
    # Every search fetches the API maximum, drops results after the cutoff or
    # before from_date, and keeps the first max_results.
    MAX_RESULTS = 20
    # Search allows 50 requests/s (x-ratelimit-limit header; about 47/s
    # sustained on Time Machine, measured Nov 30 2026; it was 1/s a few days
    # earlier). Bursts above that get 429s, so each retry waits for a later 1 s
    # window, with jitter so waiting callers spread out; 20 attempts wait about
    # 30 s in total.
    MAX_ATTEMPTS = 20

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
            raise ValueError("Perplexity search needs max_date; without a snapshot date it returns today's web")

        body: Dict[str, Any] = {
            "query": query,
            "max_results": self.MAX_RESULTS,
            "snapshot_as_of": f"{max_date.isoformat()}T23:59:59Z",
        }
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            # A fresh Request per attempt: behind an HTTPS proxy, urllib rewrites
            # the Request it sends, and the third send of one object fails with
            # "Tunnel connection failed: 403".
            req = request.Request(
                self.ENDPOINT,
                data=json.dumps(body).encode(),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key or ''}",
                    "User-Agent": "forecast-sim",
                },
            )
            try:
                with self._urlopen(req, timeout=self._timeout) as resp:
                    payload = json.loads(resp.read())
                break
            except error.HTTPError as exc:
                if exc.code == 429 and attempt < self.MAX_ATTEMPTS:
                    time.sleep(1 + random.random())
                    continue
                detail = exc.read().decode("utf-8", "replace")[:300]
                raise RuntimeError(f"Perplexity API HTTP {exc.code}: {detail}") from exc

        results: List[SearchResult] = []
        for rank, item in enumerate(payload.get("results") or [], 1):
            if len(results) >= max_results:
                break
            published = item.get("date")
            pub_date = date.fromisoformat(published[:10]) if published else None
            # Only copies saved by the cutoff are searched, but a page can carry a
            # later date (e.g. a scheduled event). Undated pages are kept.
            if pub_date and pub_date > max_date:
                continue
            # Time Machine cannot be combined with Perplexity's date filters, so
            # from_date is applied here; undated pages cannot satisfy it.
            if min_date and (pub_date is None or pub_date < min_date):
                continue
            snippet = str(item.get("snippet") or "")
            if not snippet:
                continue

            url = str(item.get("url") or "")
            title = str(item.get("title") or "")
            source = parse.urlsplit(url).netloc.removeprefix("www.")
            article_id = url or f"perplexity:{rank}"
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
                    score=float(body["max_results"] - rank + 1),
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
            from configs.perplexity_search_api import PERPLEXITY_SEARCH_API_KEY
        except ImportError:
            return ""
        return PERPLEXITY_SEARCH_API_KEY
