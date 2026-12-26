"""Brave LLM Context search implementation."""

import json
import os
from datetime import date
from typing import Any, Callable, Dict, List, Optional
from urllib import error, parse, request

from .base import Article, BaseSearchTool, SearchResult


class BraveSearchTool(BaseSearchTool):
    """Brave LLM Context API backend with SearchResult-compatible output."""

    ENDPOINT = "https://api.search.brave.com/res/v1/llm/context"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        default_start_date: date = date(2000, 1, 1),
        urlopen: Optional[Callable[..., Any]] = None,
    ):
        self._api_key = api_key or self._load_api_key()
        self._timeout = timeout
        self._default_start_date = default_start_date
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
        if not self.is_available:
            return []

        max_results = max(1, min(int(max_results), 50))
        params: Dict[str, Any] = {
            "q": query,
            "country": "us",
            "search_lang": "en",
            "count": min(50, max(5, max_results * 3)),
            "maximum_number_of_urls": max_results,
            "maximum_number_of_tokens": min(32768, max(2048, max_results * 2048)),
            "maximum_number_of_snippets": min(100, max_results * 3),
            "maximum_number_of_snippets_per_url": 3,
            "context_threshold_mode": "balanced",
        }
        if min_date or max_date:
            start = min_date or self._default_start_date
            end = max_date or date.today()
            if start > end:
                return []
            params["freshness"] = f"{start.isoformat()}to{end.isoformat()}"

        req = request.Request(
            f"{self.ENDPOINT}?{parse.urlencode(params)}",
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": self._api_key or "",
            },
        )
        try:
            with self._urlopen(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read())
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"Brave API HTTP {exc.code}: {body}") from exc

        return self._to_results(payload, max_results=max_results, min_date=min_date, max_date=max_date)

    def get_article(self, article_id: str) -> Optional[Article]:
        return self._articles.get(article_id)

    @staticmethod
    def _load_api_key() -> str:
        for name in (
            "BRAVE_SEARCH_API_KEY",
            "BRAVE_API_KEY",
            "BRAVE_SUBSCRIPTION_TOKEN",
            "BRAVE_SEARCH_TOKEN",
            "BRAVE_SEARCH_SUBSCRIPTION_TOKEN",
        ):
            value = os.environ.get(name)
            if value:
                return value
        try:
            from configs.brave_search_api import BRAVE_SEARCH_API_KEY

            return BRAVE_SEARCH_API_KEY
        except (ImportError, AttributeError):
            return ""

    @staticmethod
    def _source_date(meta: Dict[str, Any]) -> Optional[date]:
        age = meta.get("age")
        if isinstance(age, list) and len(age) > 1:
            try:
                return date.fromisoformat(str(age[1]))
            except ValueError:
                return None
        return None

    def _to_results(
        self,
        payload: Dict[str, Any],
        *,
        max_results: int,
        min_date: Optional[date],
        max_date: Optional[date],
    ) -> List[SearchResult]:
        sources = payload.get("sources", {}) or {}
        generic = (payload.get("grounding", {}) or {}).get("generic", []) or []
        results: List[SearchResult] = []

        for rank, item in enumerate(generic, 1):
            url = str(item.get("url") or "")
            meta = sources.get(url, {}) or {}
            source_date = self._source_date(meta)
            if (min_date or max_date) and source_date is None:
                continue
            if min_date and source_date and source_date < min_date:
                continue
            if max_date and source_date and source_date > max_date:
                continue

            snippets = [str(s) for s in item.get("snippets", []) if s]
            snippet = "\n\n".join(snippets)
            title = str(item.get("title") or meta.get("title") or "")
            source = str(meta.get("hostname") or "")
            article_id = url or f"brave:{rank}"

            self._articles[article_id] = Article(
                id=article_id,
                title=title,
                source=source,
                date=source_date,
                content=snippet,
                url=url,
                description=snippet[:500],
            )
            results.append(
                SearchResult(
                    article_id=article_id,
                    title=title,
                    source=source,
                    date=source_date,
                    date_publish=source_date,
                    snippet=snippet,
                    score=float(max_results - rank + 1),
                    url=url,
                )
            )
            if len(results) >= max_results:
                break

        return results
