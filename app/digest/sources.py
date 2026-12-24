import asyncio
import hashlib
import html
import logging
import re
import time
from datetime import datetime, timezone
from time import mktime

import feedparser
import httpx

log = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|head)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")
_BLOCK_BREAK_RE = re.compile(
    r"</(p|div|section|article|li|h[1-6]|br)\s*>|<br\s*/?>",
    re.IGNORECASE,
)
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
# Full browser-like header set. Cloudflare-fronted sites (e.g. anthropic.com) challenge/block a
# bare `python-httpx` UA from datacenter IPs (Render) while letting residential IPs through — which
# is why scraping worked locally but dead-fed in prod. Send these on the scrape requests.
_BROWSER_HEADERS = {
    "User-Agent": _BROWSER_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
}


def _html_to_text(raw: str) -> str:
    raw = _SCRIPT_STYLE_RE.sub(" ", raw)
    raw = _BLOCK_BREAK_RE.sub("\n", raw)
    text = _TAG_RE.sub(" ", raw)
    text = html.unescape(text)
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    out: list[str] = []
    for ln in lines:
        out.append(_WS_RE.sub(" ", ln))
    return "\n".join(out)


async def fetch_article_text(url: str, max_chars: int = 12000) -> str:
    """Fetch a URL and return readable plain text, or '' on failure."""
    headers = {"User-Agent": _BROWSER_UA, "Accept": "text/html,application/xhtml+xml"}
    try:
        async with httpx.AsyncClient(
            timeout=25.0, follow_redirects=True, headers=headers
        ) as http:
            r = await http.get(url)
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
            if "html" not in ctype and "xml" not in ctype and "text" not in ctype:
                log.info("article %s is non-text (%s); skipping body fetch", url, ctype)
                return ""
            text = _html_to_text(r.text)
            return text[:max_chars]
    except Exception as e:
        log.warning("fetch_article_text failed for %s: %s", url, e)
        return ""


_REDDIT_POST_RE = re.compile(r"reddit\.com(/r/[^/]+/comments/[a-z0-9]+)", re.I)
_HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.I)


def is_reddit_post(url: str) -> bool:
    return bool(_REDDIT_POST_RE.search(url))


async def fetch_reddit_post(url: str) -> tuple[str, str | None]:
    """Read a Reddit post via its per-post .rss (datacenter IPs are 403'd on
    the HTML/.json endpoints). Returns (text, external_url):
      - text: the post's self-text body if present
      - external_url: the linked URL if it's a link post to a non-Reddit site
    Either may be empty/None; a pure discussion thread yields both empty."""
    m = _REDDIT_POST_RE.search(url)
    if not m:
        return "", None
    rss_url = f"https://www.reddit.com{m.group(1)}.rss"
    headers = {"User-Agent": _BROWSER_UA}
    try:
        async with httpx.AsyncClient(
            timeout=25.0, follow_redirects=True, headers=headers
        ) as http:
            r = await http.get(rss_url)
            r.raise_for_status()
        feed = await asyncio.to_thread(feedparser.parse, r.text)
    except Exception as e:
        log.warning("fetch_reddit_post failed for %s: %s", url, e)
        return "", None

    if not feed.entries:
        return "", None
    entry = feed.entries[0]
    summary_html = getattr(entry, "summary", "") or ""

    # Find a [link] anchor pointing to a non-Reddit external URL.
    external_url = None
    for href in _HREF_RE.findall(summary_html):
        if href.startswith("http") and "reddit.com" not in href and "redd.it" not in href:
            external_url = href
            break

    # Self-text body: strip the boilerplate table/anchors, keep prose.
    body = _html_to_text(summary_html)
    title = _clean(getattr(entry, "title", ""))
    # The RSS boilerplate for link posts is just "title / submitted by / [link] [comments]".
    text = ""
    if len(body) > len(title) + 60:  # there's real prose beyond the scaffold
        text = f"{title}\n\n{body}"

    return text, external_url


def _hash_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def _parse_published(entry) -> datetime | None:
    tm = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if not tm:
        return None
    try:
        return datetime.fromtimestamp(mktime(tm), tz=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _clean(text: str) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", text).strip()


def _truncate(text: str, n: int = 800) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n]


def _parse_rss_blocking(content: bytes | str, name: str, limit: int | None) -> list[dict]:
    parsed = feedparser.parse(content)
    items: list[dict] = []
    entries = parsed.entries[:limit] if limit else parsed.entries
    for entry in entries:
        link = getattr(entry, "link", None)
        if not link:
            continue
        title = _clean(getattr(entry, "title", "") or "")
        summary = _truncate(_clean(getattr(entry, "summary", "") or ""))
        items.append(
            {
                "_id": _hash_id(link),
                "url": link,
                "title": title,
                "summary": summary,
                "published": _parse_published(entry),
                "source": name,
            }
        )
    return items


async def fetch_rss(url: str, name: str, limit: int | None = None) -> list[dict]:
    # Fetch bytes ourselves (httpx has a real timeout + a browser UA some feeds
    # require, e.g. Reddit's .rss) then hand the content to feedparser. Calling
    # feedparser.parse(url) directly would do its own urllib fetch with NO
    # timeout, so one hung host could stall the whole morning run.
    headers = {"User-Agent": _BROWSER_UA}
    try:
        async with httpx.AsyncClient(
            timeout=20.0, follow_redirects=True, headers=headers
        ) as http:
            r = await http.get(url)
            r.raise_for_status()
        return await asyncio.to_thread(_parse_rss_blocking, r.content, name, limit)
    except Exception as e:
        log.warning("RSS fetch failed for %s (%s): %s", name, url, e)
        # Re-raise (don't swallow into a bare []) so _fetch_with_timeout's except clause sees
        # it and records the source as TRANSIENT. Swallowing it here made a 403/429/5xx look
        # identical to "fetched fine, feed is just empty" — which is exactly what feeds a false
        # dead-feed streak: /r/LocalLLaMA, MIT Tech Review AI and VentureBeat AI all built up
        # zero_streak from ordinary blocked/rate-limited fetches, not from an actually dead feed.
        raise


def _parse_arxiv_blocking(text: str, category: str, limit: int | None) -> list[dict]:
    parsed = feedparser.parse(text)
    items: list[dict] = []
    entries = parsed.entries[:limit] if limit else parsed.entries
    source = f"arXiv {category}"
    for entry in entries:
        link = getattr(entry, "link", None)
        if not link:
            continue
        title = _clean(getattr(entry, "title", "") or "")
        summary = _truncate(_clean(getattr(entry, "summary", "") or ""))
        items.append(
            {
                "_id": _hash_id(link),
                "url": link,
                "title": title,
                "summary": summary,
                "published": _parse_published(entry),
                "source": source,
            }
        )
    return items


async def fetch_arxiv(category: str, limit: int | None = None) -> list[dict]:
    params = {
        "search_query": f"cat:{category}",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": str(limit) if limit else "30",
    }
    url = "https://export.arxiv.org/api/query"
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as http:
            r = await http.get(url, params=params)
            r.raise_for_status()
        return await asyncio.to_thread(_parse_arxiv_blocking, r.text, category, limit)
    except Exception as e:
        log.warning("arXiv fetch failed for %s: %s", category, e)
        raise  # let _fetch_with_timeout classify this as transient — see fetch_rss's comment


async def fetch_medium_tag(tag: str, limit: int | None = None) -> list[dict]:
    items = await fetch_rss(f"https://medium.com/feed/tag/{tag}", f"Medium #{tag}", limit)
    return items


_TITLE_RE = re.compile(r"<title[^>]*>([^<]+)</title>", re.IGNORECASE)
_OG_DESC_RE = re.compile(
    r'<meta[^>]*property=["\']og:description["\'][^>]*content=["\']([^"\']*)["\']',
    re.IGNORECASE,
)
_TITLE_SUFFIX_RE = re.compile(r"\s+[|\\—]\s+[^|\\—]+$")

# Best-effort publish-date extraction for scraped (feed-less) sources. Many such
# sites (e.g. mistral.ai/news) are JS SPAs with NO meta/JSON-LD/sitemap dates — but
# the rendered article page carries a human date like "December 2, 2025". Parsing it
# lets the per-source recency filter actually gate these items; without it, every
# scraped item is date-less and anchors recency on first-seen (fetched_at), so a
# source's entire back-catalogue floods the digest the first time it's scraped.
_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}
_DATE_TEXT_RE = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),\s+(20\d{2})\b")


def _extract_published(html: str) -> datetime | None:
    """Parse the first 'Month D, YYYY' date in the page (the article's publish date
    on the sites we scrape). Returns a tz-aware UTC datetime, or None if absent/bad —
    in which case the caller leaves published=None and recency falls back to
    fetched_at, the prior behavior."""
    m = _DATE_TEXT_RE.search(html or "")
    if not m:
        return None
    try:
        return datetime(int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2)),
                        tzinfo=timezone.utc)
    except ValueError:
        return None


def _strip_title_suffix(title: str) -> str:
    while True:
        new = _TITLE_SUFFIX_RE.sub("", title).rstrip()
        if new == title:
            return title
        title = new


# Scrape meta-enrichment tuning. The per-source SOURCE_FETCH_TIMEOUT is 25s; keep
# (listing fetch + META_BUDGET) well under it so a slow/blocked article-page fetch can never
# blow the whole source's budget and zero it out (→ false "dead feed" — bit us on Anthropic's
# Cloudflare-fronted pages from Render, where each page is slower than locally).
SCRAPE_META_CONCURRENCY = 6
SCRAPE_META_PER_ARTICLE_TIMEOUT = 6.0   # per article-page meta fetch
SCRAPE_META_BUDGET = 12.0               # max enrichment time when the listing was fast
SCRAPE_META_MAX = 8                     # only enrich the N newest articles (rest stay slug-titled)
SCRAPE_LISTING_TIMEOUT = 18.0           # listing-page fetch timeout (close to the total budget so a
#                                         slow Cloudflare listing still returns slug-titled items)
SCRAPE_TOTAL_BUDGET = 20.0              # hard ceiling for the whole scrape, safely < the 25s
#                                         per-source fetch timeout, so slow pages can never let the
#                                         outer timeout cancel us mid-enrichment and lose the items


async def _fetch_article_meta(
    http: httpx.AsyncClient, url: str
) -> tuple[str, str, datetime | None]:
    try:
        r = await http.get(url, timeout=SCRAPE_META_PER_ARTICLE_TIMEOUT)
        r.raise_for_status()
    except Exception as e:
        log.debug("article meta fetch failed for %s: %s", url, e)
        return "", "", None
    text = r.text
    title = ""
    m = _TITLE_RE.search(text)
    if m:
        title = _strip_title_suffix(_clean(m.group(1)))
    desc = ""
    m = _OG_DESC_RE.search(text)
    if m:
        desc = _truncate(_clean(m.group(1)))
    return title, desc, _extract_published(text)


async def fetch_scrape(
    name: str,
    listing_url: str,
    link_pattern: str,
    base_url: str,
    limit: int | None = None,
) -> list[dict]:
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True,
                                     headers=_BROWSER_HEADERS) as http:
            r = await http.get(listing_url, timeout=SCRAPE_LISTING_TIMEOUT)
            r.raise_for_status()
            raw_paths = re.findall(link_pattern, r.text)
            seen: set[str] = set()
            paths: list[str] = []
            for p in raw_paths:
                if p not in seen:
                    seen.add(p)
                    paths.append(p)
            if limit:
                paths = paths[:limit]

            # Build base items from the LISTING first — title from the slug, no date. These are
            # guaranteed the moment the listing fetch succeeds, so the source can never return 0
            # just because the per-article meta pages are slow or blocked.
            def _base(path: str) -> dict:
                full_url = base_url.rstrip("/") + path
                slug = path.rstrip("/").rsplit("/", 1)[-1]
                return {
                    "_id": _hash_id(full_url),
                    "url": full_url,
                    "title": slug.replace("-", " ").replace("_", " ").title(),
                    "summary": "",
                    "published": None,
                    "source": name,
                }

            items = {p: _base(p) for p in paths}

            # Enrich each item (real title / description / publish date) concurrently, but under a
            # bounded TOTAL budget. If enrichment overruns (slow/Cloudflare-fronted pages, esp. from
            # a datacenter host), we return whatever enriched + slug fallbacks — never 0, never over
            # the source timeout. Article pages are independent; gather preserves order.
            sem = asyncio.Semaphore(SCRAPE_META_CONCURRENCY)

            async def _enrich(path: str) -> None:
                async with sem:
                    title, desc, published = await _fetch_article_meta(http, items[path]["url"])
                it = items[path]
                if title:
                    it["title"] = title
                if desc:
                    it["summary"] = desc
                it["published"] = published

            # Only enrich the newest N (the listing is newest-first); the rest keep readable
            # slug titles. This caps request volume so slow/Cloudflare-fronted sources (and the
            # shared event loop) stay well inside budget. The enrichment budget is whatever time
            # remains under SCRAPE_TOTAL_BUDGET after the listing fetch — so a slow listing shrinks
            # enrichment instead of letting the outer 25s timeout cancel us and zero the source.
            enrich_paths = paths[:SCRAPE_META_MAX]
            budget = min(SCRAPE_META_BUDGET, SCRAPE_TOTAL_BUDGET - (time.monotonic() - t0))
            if enrich_paths and budget > 0.5:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*(_enrich(p) for p in enrich_paths)),
                        timeout=budget,
                    )
                except asyncio.TimeoutError:
                    enriched = sum(1 for it in items.values() if it["published"] or it["summary"])
                    log.warning("scrape %s: meta enrichment hit %.1fs budget; returning %d items "
                                "(%d enriched, rest slug-titled)", name, budget,
                                len(items), enriched)
            else:
                log.warning("scrape %s: listing took %.1fs; skipping enrichment, returning %d "
                            "slug-titled items", name, time.monotonic() - t0, len(items))
            return [items[p] for p in paths]
    except Exception as e:
        log.warning("Scrape failed for %s (%s): %s", name, listing_url, e)
        raise  # let _fetch_with_timeout classify this as transient — see fetch_rss's comment


async def fetch_hn(limit: int = 50) -> list[dict]:
    # Algolia's `query` param is plain free-text search, NOT boolean — it does not parse "OR".
    # The old query 'AI OR LLM OR "language model" OR "machine learning"' was matched almost
    # literally and returned 2 hits in HN's ENTIRE history (verified directly against the API,
    # 2026-09-12) — this source had contributed close to nothing since it was added. A single
    # broad term plus the points filter gets real, current volume (18k+ matches); the LLM scoring
    # rubric — not a pre-filter — is what separates the AI-relevant hits from the noise, exactly
    # as it already does for every other high-volume source (RSS, arXiv, Reddit).
    params = {
        "query": "AI",
        "tags": "story",
        "hitsPerPage": str(limit),
        "numericFilters": "points>30",
    }
    url = "https://hn.algolia.com/api/v1/search_by_date"
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as http:
            r = await http.get(url, params=params)
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        log.warning("HN fetch failed: %s", e)
        raise  # let _fetch_with_timeout classify this as transient — see fetch_rss's comment

    items: list[dict] = []
    for hit in data.get("hits", []):
        link = hit.get("url")
        if not link:
            continue
        title = _clean(hit.get("title") or "")
        points = hit.get("points", 0)
        comments = hit.get("num_comments", 0)
        created = hit.get("created_at")
        published: datetime | None = None
        if created:
            try:
                published = datetime.fromisoformat(created.replace("Z", "+00:00"))
            except ValueError:
                published = None
        items.append(
            {
                "_id": _hash_id(link),
                "url": link,
                "title": title,
                "summary": f"{points} points, {comments} comments",
                "published": published,
                "source": "Hacker News",
            }
        )
    return items
