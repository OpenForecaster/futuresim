"""Exa web search pinned to the simulation date with Exa Snapshot."""

import json
from datetime import date
from typing import Any, Callable, Dict, List, Optional
from urllib import error, parse, request

from .base import Article, BaseSearchTool, SearchResult


class ExaSearchTool(BaseSearchTool):
    """Exa /search backend with SearchResult-compatible output.

    Every request sets ``contents.snapshotAsOf``, so each page's title, date and
    highlights come from the newest version Exa stored at or before the cutoff.
    Ranking still uses Exa's current signals. Docs: https://exa.ai/docs/search/snapshot
    """

    ENDPOINT = "https://api.exa.ai/search"
    # Every search fetches this many, drops results after the cutoff or before
    # from_date, and keeps the first max_results. Snapshot pins all 20 (checked
    # Nov 2026, although its docs said 10).
    MAX_RESULTS = 20
    SNIPPET_CHARS = 2000  # About the 512-token chunk the search prompt describes.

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
            raise ValueError("Exa search needs max_date; without a snapshot date it returns today's web")

        body: Dict[str, Any] = {
            "query": query,
            "numResults": self.MAX_RESULTS,
            "type": "auto",
            "contents": {
                "snapshotAsOf": f"{max_date.isoformat()}T23:59:59Z",
                "highlights": {"maxCharacters": self.SNIPPET_CHARS},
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
            raise RuntimeError(f"Exa API HTTP {exc.code}: {detail}") from exc

        results: List[SearchResult] = []
        for rank, item in enumerate(payload.get("results") or [], 1):
            if len(results) >= max_results:
                break
            published = item.get("publishedDate")
            pub_date = date.fromisoformat(published[:10]) if published else None
            # Page contents are pinned, but a date read from the URL can still
            # fall after the cutoff. Undated pages are kept.
            if pub_date and pub_date > max_date:
                continue
            # Exa ignores startPublishedDate under Snapshot, so from_date is
            # applied here; undated pages cannot satisfy it.
            if min_date and (pub_date is None or pub_date < min_date):
                continue
            snippet = "\n\n".join(h for h in item.get("highlights") or [] if h)
            if not snippet:  # No stored version before the cutoff.
                continue

            url = str(item.get("url") or "")
            title = str(item.get("title") or "")
            source = parse.urlsplit(url).netloc.removeprefix("www.")
            article_id = url or f"exa:{rank}"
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
                    score=float(body["numResults"] - rank + 1),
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
            from configs.exa_search_api import EXA_API_KEY
        except ImportError:
            return ""
        return EXA_API_KEY
