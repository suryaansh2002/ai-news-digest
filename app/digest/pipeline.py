import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone

import yaml
from openai import AsyncOpenAI
from pymongo import UpdateOne
from pymongo.errors import DuplicateKeyError

from app.bot import telegram
from app.config import CONFIG_DIR, local_now, local_today, settings
from app.db import articles, digests, llm_usage, provider_usage, runs, source_health
from app.digest.sources import (
    fetch_article_text,
    fetch_arxiv,
    fetch_hn,
    fetch_medium_tag,
    fetch_reddit_post,
    fetch_rss,
    fetch_scrape,
    is_reddit_post,
)

log = logging.getLogger(__name__)


class PipelineAbort(Exception):
    """Raised to ABORT a run rather than ship a broken digest — e.g. scoring or
    summarization broadly failed (an API outage), as opposed to the model
    legitimately judging items as low-quality. The run wrapper catches it,
    alerts the admin, and does NOT broadcast or write an empty digest."""


# --- resilience tuning -------------------------------------------------------
SOURCE_FETCH_TIMEOUT = 25       # seconds; one hung feed can't stall the run
MIN_SCORE_COVERAGE = 0.5        # below this fraction of items scored -> abort (API failure)
RUN_LOCK_LEASE_SECONDS = 1800   # a run holds its (edition, date) lock this long
DEAD_FEED_DAYS = 3              # alert when a source returns 0 items this many runs running

INTERESTS = """You are curating for ONE reader: an engineer building AI products. What matters is
whether an item changes what they should BUILD, how they should build it, or how they should think
about where this is heading.

- Model & capability releases — what is newly possible, and what it lets you actually build
- Research that bears on an engineering choice: training methods, inference/serving, evaluation,
  agents, retrieval, interpretability — especially with reproducible results or real numbers
- Applied AI engineering: agent frameworks, RAG, inference optimization, serving infra, tooling, evals
- Notable open-source releases, especially with code, weights, or benchmarks
- Strategic moves by the labs (OpenAI, Anthropic, Google DeepMind, Meta, Mistral, xAI, DeepSeek,
  Nvidia) that change the competitive board, pricing, or availability
- Policy, regulation and safety work that actually constrains or changes what can be shipped
- Sharp analysis that reframes a live debate about where AI is going

DOWNWEIGHT: prompt-tip listicles, hype and clickbait, celebrity or pundit takes, funding news with
no strategic consequence, beginner tutorials, tool-comparison spam, generic productivity content,
and stories already covered to death."""

# Both source lists feed the one digest. They overlap (the labs appear in both), so rss/scrape
# entries are deduped by name — otherwise a shared source would be fetched twice.
SOURCES_FILES = (CONFIG_DIR / "sources.yaml", CONFIG_DIR / "sources_business.yaml")


def _load_sources() -> dict:
    """Union of every configured source across SOURCES_FILES."""
    merged: dict = {"rss": [], "scrape": [], "arxiv": [], "medium_tags": [], "hn": False}
    seen_names: set[str] = set()
    for path in SOURCES_FILES:
        if not path.exists():
            log.warning("sources file missing: %s", path)
            continue
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        for key in ("rss", "scrape"):
            for entry in cfg.get(key) or []:
                name = entry.get("name")
                if name and name not in seen_names:
                    seen_names.add(name)
                    merged[key].append(entry)
        for key in ("arxiv", "medium_tags"):
            for value in cfg.get(key) or []:
                if value not in merged[key]:
                    merged[key].append(value)
        merged["hn"] = merged["hn"] or bool(cfg.get("hn"))
    return merged


# --- Free multi-provider LLM fallback -----------------------------------------
# Groq's key stopped working 2026-10-28. Replaced with three free OpenAI-compatible
# providers, tried in order: NVIDIA -> OpenRouter -> Gemini. All three are free; no paid key
# is configured and nothing falls back to one, so usage is logged at $0 cost. NVIDIA has no
# daily cap; OpenRouter (50/day) and Gemini (500/day) are limited by the `daily_cap` below.
# Fallback rule: never retry the SAME
# provider, since a failure usually means the next 1-2 calls to it fail too — move on at once.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# name, base_url, settings attr holding the key, model, extra_body (disables "thinking" so
# the reasoning models don't burn their whole budget on it), wall-clock timeout (s, enforced
# with asyncio.wait_for — SDK timeouts alone don't catch OpenRouter's keep-alive whitespace),
# daily_cap (None = uncapped).
_PROVIDERS: list[tuple[str, str, str, str, dict, int, int | None]] = [
    ("nvidia", "https://integrate.api.nvidia.com/v1", "nvidia_api_key",
     "nvidia/nemotron-3.5-super-vl-120b-a12b",
     {"chat_template_kwargs": {"enable_thinking": False}}, 75, None),
    ("openrouter", "https://openrouter.ai/api/v1", "openrouter_api_key",
     "nvidia/nemotron-3.5-super-vl:free",
     {"reasoning": {"enabled": False}}, 120, 5),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key",
     "gemini-3.5-flash-lite", {}, 90, 400),
]


def _reasoning_model() -> str:
    """Vestigial: the free providers have one fixed model each, so there is no
    bigger/reasoning-vs-default split to choose between any more. Kept so the two
    `/ask` and `/summarisemath` call sites don't need their own special-casing;
    `_chat` accepts (and ignores) the `model` kwarg they pass."""
    return settings.groq_model_reasoning or settings.groq_model


async def _record_usage(task: str, model: str, usage, user=None) -> None:
    if not usage:
        return
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    tt = getattr(usage, "total_tokens", 0) or (pt + ct)
    try:
        await llm_usage.insert_one(
            {
                "ts": datetime.now(timezone.utc),
                "task": task,
                "model": model,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": tt,
                "est_cost_usd": 0.0,   # all current providers are free tiers
                # chat_id of the user who triggered this call, for interactive commands
                # (/ask, /summarise…) — the one unbounded per-user cost. None for system tasks.
                "user": user,
            }
        )
    except Exception as e:
        log.warning("usage log failed for %s: %s", task, e)


async def _provider_calls_today(name: str) -> int:
    key = f"{name}:{datetime.now(timezone.utc).date().isoformat()}"
    doc = await provider_usage.find_one({"_id": key})
    return (doc or {}).get("count", 0)


async def _record_provider_call(name: str) -> None:
    key = f"{name}:{datetime.now(timezone.utc).date().isoformat()}"
    try:
        await provider_usage.update_one({"_id": key}, {"$inc": {"count": 1}}, upsert=True)
    except Exception as e:
        log.warning("provider usage counter failed for %s: %s", name, e)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> str:
    """Best-effort: return the JSON object inside `text` (it may be fenced or wrapped in prose).
    Falls back to the outermost {...} span, then to the raw text so callers still see a parse
    error rather than a silent empty result."""
    if not text:
        return text
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    if text.startswith("{"):
        return text
    i, j = text.find("{"), text.rfind("}")
    return text[i:j + 1] if 0 <= i < j else text


async def _call_provider(base_url: str, api_key: str, model: str, extra_body: dict,
                          timeout: int, messages: list[dict], call_kwargs: dict):
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
    kwargs = {"model": model, "messages": messages, **call_kwargs}
    if extra_body:
        kwargs["extra_body"] = extra_body
    return await asyncio.wait_for(client.chat.completions.create(**kwargs), timeout=timeout)


async def _chat(
    messages: list[dict],
    *,
    task: str,
    model: str | None = None,
    response_format: dict | None = None,
    temperature: float = 0.3,
    user=None,
) -> str:
    """Single entry point for all LLM chat calls. Tries each configured free provider
    in order (NVIDIA -> OpenRouter -> Gemini), moving on immediately on any failure —
    including a timeout — rather than retrying the same provider (failures cluster).
    Records usage, strips <think> blocks, and extracts JSON defensively since not every
    provider's `response_format` support is as strict as Groq's was."""
    call_kwargs: dict = {"temperature": temperature}
    if response_format:
        call_kwargs["response_format"] = response_format

    errors: list[str] = []
    for name, base_url, key_attr, prov_model, extra_body, timeout, cap in _PROVIDERS:
        api_key = getattr(settings, key_attr, None)
        if not api_key:
            continue
        if cap is not None and await _provider_calls_today(name) >= cap:
            log.info("skipping %s for %s: daily cap (%d) reached", name, task, cap)
            continue

        await _record_provider_call(name)
        try:
            resp = await _call_provider(base_url, api_key, prov_model, extra_body,
                                        timeout, messages, call_kwargs)
        except Exception as e:
            # One deterministic extra attempt, same provider, WITHOUT response_format —
            # some of these providers reject the whole response rather than degrading
            # gracefully when the model runs out of budget mid-object (Groq used to do
            # this too). Anything else moves on to the next provider immediately.
            if response_format and "json" in str(e).lower():
                try:
                    retry_kwargs = {k: v for k, v in call_kwargs.items()
                                     if k != "response_format"}
                    resp = await _call_provider(base_url, api_key, prov_model, extra_body,
                                                timeout, messages, retry_kwargs)
                except Exception as e2:
                    errors.append(f"{name}: {e2}")
                    continue
            else:
                errors.append(f"{name}: {e}")
                continue

        content = (resp.choices[0].message.content or "").strip()
        if not content:
            errors.append(f"{name}: empty response")
            continue
        model_label = prov_model if prov_model.startswith(f"{name}/") else f"{name}/{prov_model}"
        await _record_usage(task, model_label, getattr(resp, "usage", None), user=user)
        content = _THINK_RE.sub("", content).strip()
        return _extract_json(content) if response_format else content

    raise RuntimeError(f"all LLM providers failed for {task}: " + "; ".join(errors))


async def _fetch_with_timeout(coro, label: str, errored: set | None = None) -> list[dict]:
    """Run one source fetch under a hard timeout so a single slow/hung feed can't
    stall the whole run. Returns [] on timeout or error (logged). A timeout/error is a
    TRANSIENT failure — recorded in `errored` (if given) so dead-feed detection won't count
    it as a source that genuinely returned nothing (a slow fetch is not a dead feed)."""
    try:
        return await asyncio.wait_for(coro, timeout=SOURCE_FETCH_TIMEOUT)
    except asyncio.TimeoutError:
        log.warning("source fetch timed out after %ss: %s", SOURCE_FETCH_TIMEOUT, label)
        if errored is not None:
            errored.add(label)
        return []
    except Exception as e:
        log.warning("source fetch failed: %s: %s", label, e)
        if errored is not None:
            errored.add(label)
        return []


def _source_names(cfg: dict) -> list[str]:
    """The source names gather_all is expected to produce — used for dead-feed
    detection (a configured source that returns 0 items won't appear in results)."""
    names = [e["name"] for e in cfg.get("rss") or []]
    names += [e["name"] for e in cfg.get("scrape") or []]
    names += [f"arXiv {c}" for c in cfg.get("arxiv") or []]
    names += [f"Medium #{t}" for t in cfg.get("medium_tags") or []]
    if cfg.get("hn"):
        names.append("Hacker News")
    return names


async def gather_all(errored: set | None = None) -> list[dict]:
    cfg = _load_sources()
    limit = settings.max_per_source
    tasks: list[asyncio.Task] = []

    for entry in cfg.get("rss") or []:
        tasks.append(asyncio.create_task(
            _fetch_with_timeout(fetch_rss(entry["url"], entry["name"], limit), entry["name"], errored)))
    for entry in cfg.get("scrape") or []:
        tasks.append(asyncio.create_task(_fetch_with_timeout(
            fetch_scrape(
                name=entry["name"],
                listing_url=entry["url"],
                link_pattern=entry["pattern"],
                base_url=entry["base"],
                limit=entry.get("limit", 10),
            ),
            entry["name"], errored,
        )))
    for category in cfg.get("arxiv") or []:
        tasks.append(asyncio.create_task(
            _fetch_with_timeout(fetch_arxiv(category, limit), f"arXiv {category}", errored)))
    for tag in cfg.get("medium_tags") or []:
        tasks.append(asyncio.create_task(
            _fetch_with_timeout(fetch_medium_tag(tag, limit), f"Medium #{tag}", errored)))
    if cfg.get("hn"):
        tasks.append(asyncio.create_task(_fetch_with_timeout(fetch_hn(50), "Hacker News", errored)))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    seen: dict[str, dict] = {}
    for batch in results:
        if isinstance(batch, Exception):
            log.warning("source fetch raised: %s", batch)
            continue
        for item in batch:
            if item["_id"] not in seen:
                seen[item["_id"]] = item
    return list(seen.values())


async def dedupe_against_db(items: list[dict]) -> list[dict]:
    """Drop items already DELIVERED in a digest (sent=True). Items that were
    stored but never sent — they missed the top_n cut, scored just under the bar,
    or a run was interrupted — stay eligible so nothing important is lost; the
    recency filter ages out stale unsent items."""
    if not items:
        return []
    ids = [it["_id"] for it in items]
    cursor = articles.find({"_id": {"$in": ids}, "sent": True}, {"_id": 1})
    sent = {doc["_id"] async for doc in cursor}
    return [it for it in items if it["_id"] not in sent]


# --- run lock / alerting / dead-feed tracking -------------------------------
async def _acquire_run_lock(key: str) -> bool:
    """Atomically take a per-(edition, date) lease so overlapping scheduled +
    manual runs can't double-broadcast. Returns False if another run holds it.
    The lease auto-expires (RUN_LOCK_LEASE_SECONDS) so a crashed run self-heals."""
    now = datetime.now(timezone.utc)
    lease_until = now + timedelta(seconds=RUN_LOCK_LEASE_SECONDS)
    try:
        await runs.find_one_and_update(
            {"_id": key, "locked_until": {"$lte": now}},  # matches only if free/expired
            {"$set": {"locked_until": lease_until, "started_at": now}},
            upsert=True,
        )
        return True
    except DuplicateKeyError:
        # Doc exists and is still locked: the conditional query didn't match, so the
        # upsert tried to insert and collided on _id -> another run holds the lease.
        return False


async def _release_run_lock(key: str) -> None:
    now = datetime.now(timezone.utc)
    try:
        await runs.update_one(
            {"_id": key}, {"$set": {"locked_until": now, "finished_at": now}}
        )
    except Exception as e:
        log.warning("release run lock %s failed: %s", key, e)


async def _alert_admin(text: str) -> None:
    """Best-effort anomaly alert to the admin chat. Never raises.

    Sends as PLAIN TEXT, not HTML. Alert bodies interpolate error strings that routinely contain
    '<' (e.g. "only 0/295 items scored (0% < 50%)"), and Telegram rejected the whole message with
    "can't parse entities" — so the alert about a broken run was itself silently lost."""
    try:
        await telegram.send(text, chat_id=settings.telegram_chat_id, parse_mode="")
    except Exception as e:
        log.warning("admin alert failed: %s", e)


async def _check_source_health(
    edition: str, configured: list[str], present: set[str], transient: set[str] | None = None
) -> list[str]:
    """Track per-source zero-streaks across runs; return sources that have returned
    0 items for >= DEAD_FEED_DAYS consecutive runs (a likely dead/moved feed).

    Sources in `transient` (this run's fetch timed out or errored) are SKIPPED — a slow or
    momentarily-failed fetch is not a dead feed, so it neither resets nor advances the streak.
    Only a source whose fetch SUCCEEDED but returned 0 items counts toward the streak.

    `settings.dead_feed_alert_muted` sources still get their streak tracked (so the data is
    there when the mute is lifted) but are never added to `dead` — i.e. they never trigger the
    admin alert. Use this for a source that's suspected of a false-positive cause (e.g. Render's
    IP being challenge-blocked by the site's CDN — checked 2026-09-16: Anthropic/Meta AI/Mistral
    all fetch fine from a residential IP with zero code changes, so the alert is almost certainly
    an infra artifact, not a dead feed) while that's confirmed one way or the other. Muting does
    NOT stop the fetch attempt — only the alert."""
    transient = transient or set()
    muted = {m.lower() for m in settings.dead_feed_alert_muted}
    dead: list[str] = []
    ops: list[UpdateOne] = []
    for name in configured:
        key = f"{edition}:{name}"
        if name in transient and name not in present:
            continue  # transient failure — don't judge the feed's health on it
        if name in present:
            ops.append(UpdateOne({"_id": key},
                                 {"$set": {"zero_streak": 0, "source": name}}, upsert=True))
        else:
            doc = await source_health.find_one({"_id": key}, {"zero_streak": 1})
            streak = (doc.get("zero_streak", 0) if doc else 0) + 1
            ops.append(UpdateOne({"_id": key},
                                 {"$set": {"zero_streak": streak, "source": name}}, upsert=True))
            if streak >= DEAD_FEED_DAYS and name.lower() not in muted:
                dead.append(f"{name} ({streak}x)")
    if ops:
        try:
            await source_health.bulk_write(ops, ordered=False)
        except Exception as e:
            log.warning("source_health update failed: %s", e)
    return dead


def _source_weight(source: str) -> float:
    s = (source or "").lower()
    for tier in settings.source_weights:
        for m in tier.get("match", []):
            if m.lower() in s:
                return float(tier.get("weight", 0))
    return 0.0


def _source_penalty(source: str) -> float:
    s = (source or "").lower()
    for tier in settings.source_quality_penalties:
        for m in tier.get("match", []):
            if m.lower() in s:
                return float(tier.get("penalty", 0))
    return 0.0


def _lookback_hours_for(source: str) -> int:
    """Recency window for a source — wider for low-cadence quality sources."""
    s = (source or "").lower()
    for tier in settings.lookback_overrides:
        for m in tier.get("match", []):
            if m.lower() in s:
                return int(tier.get("hours", settings.lookback_hours))
    return settings.lookback_hours


def _recency_boost(published, now: datetime) -> float:
    if not published:
        return 0.0
    pub = published if published.tzinfo else published.replace(tzinfo=timezone.utc)
    age_hours = (now - pub).total_seconds() / 3600
    if age_hours <= 0:
        return float(settings.recency_boost_max)
    frac = max(0.0, 1.0 - age_hours / max(1, settings.lookback_hours))
    return float(settings.recency_boost_max) * frac


def _rank_score(it: dict, now: datetime) -> float:
    """Ordering score: LLM relevance (0-100) + source authority + recency."""
    return (
        it.get("llm_score", 50)
        + _source_weight(it.get("source", ""))
        + _recency_boost(it.get("published"), now)
    )


def _dedupe_clusters(
    items: list[dict], groups: list[list[int]], now: datetime
) -> tuple[list[dict], int]:
    """Collapse same-story groups to one representative (highest rank_score). The
    survivor inherits the best LLM score in its cluster so the quality threshold
    judges the story by its strongest report, not whichever source we kept."""
    drop: set[int] = set()
    for g in groups:
        members = [i for i in g if i not in drop]
        if len(members) < 2:
            continue
        rep = max(members, key=lambda i: items[i].get("rank_score", 0))
        best_quality = max(items[i].get("llm_score", 0) for i in members)
        items[rep]["llm_score"] = max(items[rep].get("llm_score", 0), best_quality)
        items[rep]["rank_score"] = _rank_score(items[rep], now)
        for i in members:
            if i != rep:
                drop.add(i)
    kept = [it for idx, it in enumerate(items) if idx not in drop]
    return kept, len(drop)


def _source_group(source: str) -> str:
    """Normalize a source for diversity capping: all arXiv categories collapse to
    'arXiv', all Medium tags to 'Medium'; everything else is its own group."""
    s = source or ""
    if s.startswith("arXiv"):
        return "arXiv"
    if s.startswith("Medium"):
        return "Medium"
    return s


def _cap_fill(
    items: list[dict], n: int, cap: int, counts: dict[str, int] | None = None
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """Pick up to `n` items (already sorted best-first), at most `cap` per source
    group. Returns (chosen, leftover, counts). `counts` seeds already-used per-group
    counts (so a second call continues the same budget). cap<=0 disables capping."""
    counts = dict(counts or {})
    chosen: list[dict] = []
    leftover: list[dict] = []
    for it in items:
        if len(chosen) >= n:
            leftover.append(it)
            continue
        g = _source_group(it.get("source", ""))
        if cap <= 0 or counts.get(g, 0) < cap:
            chosen.append(it)
            counts[g] = counts.get(g, 0) + 1
        else:
            leftover.append(it)
    return chosen, leftover, counts


RANK_BATCH = 20          # items per scoring call. 40 made gpt-oss-20b fail JSON
                         # validation on a whole batch; 20 scores finely and holds.
DEDUP_CANDIDATES = 30    # only the top-scored items are checked for duplicates

_SCORE_RUBRIC = (
    "You are scoring AI/ML news items for a personal daily digest read by ONE person: an "
    "engineer building AI products.\n\n"
    "Score each item 0-100 by ONE question: how much does this change what this reader should "
    "BUILD, how they should build it, or how they should think about where AI is heading? Judge "
    "consequence and importance — NOT mere topical relevance. Being about AI is not enough. Use "
    "the FULL range and spread scores out; do NOT cluster many items at 100 or at round "
    "numbers.\n\n"
    "Research and product news compete on the SAME scale. A paper and a launch are judged by the "
    "same question, so do not privilege either kind of source — judge each by what it changes. "
    "Judge on substance, not how verbose the title is: a major release with a terse title still "
    "rates highly if it matters.\n\n"
    "HARD CAP at 30 (however polished the writing): 'N tips/prompts/tools' listicles, beginner "
    "tutorials and explainers of long-known concepts, prompt-engineering tips, hype and 'the "
    "first AI that...' clickbait, celebrity or pundit hot takes, marketing/career/SEO content, "
    "tool-comparison spam, and personal musings with no new result. Be ruthless here.\n\n"
    "Calibration examples (guides, not exact targets):\n"
    "- A frontier lab ships a model or agent capability that changes what products can do -> ~90\n"
    "- A result that changes a real engineering choice (training, inference, serving, evaluation), "
    "with reproducible numbers -> ~85\n"
    "- A major open-source release with code, weights, or benchmarks -> ~80\n"
    "- A strategic move that redraws the competitive board (M&A, pricing, availability, a pivot) -> ~75\n"
    "- Analysis that genuinely reframes a live debate -> ~70\n"
    "- A deployment write-up with concrete outcomes and real numbers -> ~65\n"
    "- An incremental feature tweak, or a story already covered to death this week -> ~45\n"
    "- A dense paper with no bearing on anything this reader would build -> ~40\n"
    "- A '10 ChatGPT prompts to 10x your productivity' listicle -> ~20\n\n"
)


async def _score_batch(batch: list[dict]) -> dict[int, int]:
    """Score one batch (local indices 0..len-1) at temperature 0."""
    lines = []
    for i, it in enumerate(batch):
        title = (it.get("title") or "").replace("\n", " ").strip()
        excerpt = (it.get("summary") or "").replace("\n", " ").strip()
        line = f"[{i}] ({it['source']}) {title}"
        if excerpt:
            line += f"\n    {excerpt[:300]}"
        lines.append(line)
    prompt = (
        _SCORE_RUBRIC
        + f"INTERESTS:\n{INTERESTS}\n\nITEMS:\n" + "\n".join(lines) + "\n\n"
        'Respond as JSON: {"scores": [{"i": 0, "score": 73}, ...]} with an entry for every item.'
    )
    try:
        raw = await _chat(
            [{"role": "user", "content": prompt}],
            task="rank",
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        data = json.loads(raw or "{}")
        return {int(s["i"]): int(s["score"]) for s in data.get("scores", [])}
    except Exception as e:
        log.warning("_score_batch failed: %s", e)
        return {}


async def _detect_duplicates(items: list[dict], idxs: list[int]) -> list[list[int]]:
    """Group same-story items among the given candidate indices (one call, temp 0)."""
    if len(idxs) < 2:
        return []
    lines = []
    for local, gi in enumerate(idxs):
        it = items[gi]
        title = (it.get("title") or "").replace("\n", " ").strip()
        excerpt = (it.get("summary") or "").replace("\n", " ").strip()
        line = f"[{local}] ({it['source']}) {title}"
        if excerpt:
            line += f"\n    {excerpt[:200]}"
        lines.append(line)
    prompt = (
        "Group the AI/ML news items below that cover the SAME underlying story, release, paper, "
        "or announcement — even when titles differ (a launch post, a commentary on it, and a "
        "tooling/library release that adds support for it are the same story; recaps/reviews of "
        "one paper belong with that paper). Use the excerpts, not just titles.\n\n"
        "ITEMS:\n" + "\n".join(lines) + "\n\n"
        'Respond as JSON: {"duplicate_groups": [[0, 3], [5, 7, 9]]} listing only groups of 2+ '
        "items about the same story; empty list if none."
    )
    groups: list[list[int]] = []
    try:
        raw = await _chat(
            [{"role": "user", "content": prompt}],
            task="dedup",
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        data = json.loads(raw or "{}")
        for g in data.get("duplicate_groups", []) or []:
            mapped = []
            for x in g:
                try:
                    li = int(x)
                except (TypeError, ValueError):
                    continue
                if 0 <= li < len(idxs):
                    mapped.append(idxs[li])          # local -> global index
            if len(set(mapped)) >= 2:
                groups.append(sorted(set(mapped)))
    except Exception as e:
        log.warning("_detect_duplicates failed: %s", e)
    return groups


async def rank(items: list[dict]) -> list[list[int]]:
    """Set it['llm_score'] (0-100) on each item via BATCHED scoring (so the model
    discriminates instead of saturating at 100 on a big list), then detect
    duplicate groups among the top candidates. Returns the duplicate groups."""
    if not items:
        return []

    # Score in parallel batches (local indices per batch, mapped back to global).
    batches = [items[s : s + RANK_BATCH] for s in range(0, len(items), RANK_BATCH)]
    results = await asyncio.gather(*[_score_batch(b) for b in batches])
    # Retry batches that came back completely empty — a sign of a transient API/
    # parse failure rather than genuinely low-scoring content.
    empty = [i for i, r in enumerate(results) if not r]
    if empty:
        log.warning("rank(): %d/%d batches empty; retrying once", len(empty), len(batches))
        retried = await asyncio.gather(*[_score_batch(batches[i]) for i in empty])
        for j, i in enumerate(empty):
            results[i] = retried[j]

    scores: dict[int, int] = {}
    for bi, res in enumerate(results):
        base = bi * RANK_BATCH
        for local, sc in res.items():
            scores[base + local] = sc

    # Distinguish "API failed" (abort) from "model says low" (proceed): if too few
    # items received a real score, scoring broadly failed — abort rather than ship
    # a digest where everything defaulted to 50 and silently fell below the bar.
    coverage = len(scores) / len(items)
    if coverage < MIN_SCORE_COVERAGE:
        raise PipelineAbort(
            f"scoring failed: only {len(scores)}/{len(items)} items scored "
            f"({coverage:.0%} < {MIN_SCORE_COVERAGE:.0%})"
        )

    missing = len(items) - len(scores)
    if missing > 0:
        log.warning("rank(): %d/%d items unscored, default 50", missing, len(items))
    for i, it in enumerate(items):
        it["llm_score"] = max(0, min(100, scores.get(i, 50)))

    # Duplicate detection only over the strongest candidates (focused & reliable).
    top_idx = sorted(range(len(items)), key=lambda i: items[i]["llm_score"], reverse=True)
    return await _detect_duplicates(items, top_idx[:DEDUP_CANDIDATES])


async def _fetch_article_bodies(items: list[dict]) -> dict[int, str]:
    """Fetch full article text per item, concurrently and bounded. Returns
    {index: body} only for usable bodies (>= 400 chars)."""
    async def one(i: int, url: str) -> tuple[int, str]:
        if not url:
            return i, ""
        try:
            body = await asyncio.wait_for(fetch_article_text(url), timeout=15)
        except Exception:
            body = ""
        return i, (body or "")

    res = await asyncio.gather(*[one(i, it.get("url", "")) for i, it in enumerate(items)])
    return {i: b for i, b in res if len(b) >= 400}


# Items per summarize call. Small on purpose: one call covering all 10 items exhausts the
# model's output budget and Groq rejects the whole response with json_validate_failed (an
# empty failed_generation), losing EVERY brief at once. Small chunks run concurrently, and a
# chunk that fails costs only its own items — and _retry_missing_briefs then re-runs those
# items ONE at a time, which is the size that reliably completes.
SUMMARIZE_CHUNK = 2

_SUMMARIZE_PROMPT = (
    "Write a 4-sentence brief (70-95 words) for each AI/ML item, for an engineer building AI "
    "products. Be substantive and specific — you have the article text, so use it.\n"
    "Sentence 1: the concrete substance — lead with the specific result, number, method, "
    "model, or claim (e.g. '34% fewer KV-cache reads', 'a 4B MoE that runs on 16GB').\n"
    "Sentence 2: how it works or what's genuinely new — the mechanism, approach, or design.\n"
    "Sentence 3: the scale, benchmark, or concrete result that backs it up.\n"
    "Sentence 4: the so-what for someone BUILDING with this — what it changes about what you "
    "could build, how you'd build it, or where things are heading.\n"
    "Write all four sentences fully; a 2-sentence brief is too thin and fails.\n"
    "Also classify each item into exactly ONE category:\n"
    "  Research  — papers, studies, empirical findings\n"
    "  Release   — model / dataset / product / tool releases\n"
    "  Safety    — alignment, interpretability, evals, AI safety\n"
    "  Tooling   — libraries, frameworks, inference/serving infra, eng tooling\n"
    "  Industry  — funding, M&A, lab strategy, adoption, policy, regulation\n"
    "  Analysis  — argument or synthesis that reframes how to think about something\n\n"
    "RULES:\n"
    "- Be specific and factual; pull real details from the text. No vague filler.\n"
    "- BANNED phrasing: 'This matters to...', 'is notable for...', 'interests researchers', "
    "'demonstrates the potential of', 'highlights the importance of'. Write like a sharp "
    "colleague, not a press release.\n"
    "- Don't restate the title. Don't hedge with 'could'/'may' unless genuinely uncertain.\n"
    "- If the text is thin, say what's known plainly rather than padding.\n\n"
)


async def _summarize_chunk(chunk: list[tuple[int, dict]]) -> dict[int, tuple[str, str]]:
    """Summarize a few items in one call, returning {original index: (brief, category)}.

    Items are numbered 0..n-1 LOCALLY in the prompt and mapped back through `chunk`. Numbering
    them by their global index instead looked tidier but the model returned local numbers anyway,
    so every brief landed on the wrong item or was dropped. If the model omits `i` entirely we
    fall back to response order, which is right far more often than it is wrong.
    """
    listing = "\n".join(
        f"[{k}] ({it['source']}) {(it.get('title') or '').strip()}\n"
        f"    text: {(it.get('_src_text') or '')[:1800]}"
        for k, (_, it) in enumerate(chunk)
    )
    prompt = (
        _SUMMARIZE_PROMPT
        + f"ITEMS:\n{listing}\n\n"
        + 'Respond as JSON: {"summaries": [{"i": 0, "text": "...", "category": "Research"}, ...]} '
        "with one entry per item, where i is the item's number in square brackets."
    )
    try:
        raw = await _chat(
            [{"role": "user", "content": prompt}],
            task="summarize",
            response_format={"type": "json_object"},
            temperature=0.3,
        )
        data = json.loads(raw or "{}")
        out: dict[int, tuple[str, str]] = {}
        for pos, entry in enumerate(data.get("summaries", [])):
            try:
                local = int(entry.get("i", pos))
            except (TypeError, ValueError):
                local = pos
            if not 0 <= local < len(chunk):
                local = pos
            if 0 <= local < len(chunk):
                out[chunk[local][0]] = (entry.get("text", ""), entry.get("category", ""))
        return out
    except Exception as e:
        log.warning("summarize chunk %s failed: %s", [i for i, _ in chunk], e)
        return {}


async def summarize(items: list[dict]) -> list[dict]:
    if not items:
        return []

    bodies = await _fetch_article_bodies(items)
    for i, it in enumerate(items):
        # Prefer the full article body; fall back to the RSS excerpt. Kept on the item so
        # _validate_and_fix can check the brief against its source. Not persisted — the
        # article/digest writes list their fields explicitly.
        it["_src_text"] = (bodies.get(i) or it.get("summary") or "").replace("\n", " ").strip()

    indexed = list(enumerate(items))
    chunks = [indexed[i:i + SUMMARIZE_CHUNK] for i in range(0, len(indexed), SUMMARIZE_CHUNK)]
    results = await asyncio.gather(*[_summarize_chunk(c) for c in chunks])
    merged: dict[int, tuple[str, str]] = {}
    for r in results:
        merged.update(r)

    # A chunk whose output was truncated returns nothing, and its items would otherwise ship
    # brief-less: the abort guard only trips when EVERY brief is empty, so a partial failure
    # sails through. Re-run the stragglers one at a time — the smallest prompt that completes.
    missing = [(i, it) for i, it in indexed if not (merged.get(i, ("", ""))[0] or "").strip()]
    if missing:
        log.info("summarize: retrying %d item(s) individually", len(missing))
        retries = await asyncio.gather(*[_summarize_chunk([pair]) for pair in missing])
        for r in retries:
            merged.update(r)

    for i, it in enumerate(items):
        text, cat = merged.get(i, ("", ""))
        it["brief"] = text or ""
        cat = (cat or "").strip().capitalize()
        it["category"] = cat if cat in VALID_CATEGORIES else ""
    got = sum(1 for it in items if (it.get("brief") or "").strip())
    log.info("summarize: %d/%d briefs (%d chunks, %d single retries)",
             got, len(items), len(chunks), len(missing))
    return await _validate_and_fix(items)


VALID_CATEGORIES = {"Research", "Release", "Safety", "Tooling", "Industry", "Analysis"}

# --- brief validation: voice + grounding, with ONE targeted regeneration ------
# The sharp models occasionally invent a specific (a number, a product name). These checks
# catch that cheaply and deterministically before it reaches the digest.
VALIDATE_BRIEFS = True

_BANNED_PHRASES = [
    "matters because", "you should", "consider how", "stay up to date",
    "keep an eye", "explore how ai", "game-changer", "game changer",
    "revolutionary", "groundbreaking", "unprecedented", "seismic",
    "in today's fast-paced world",
]
_SECOND_PERSON = re.compile(r"\b(you|your|you're|yours|yourself)\b", re.I)
_IMPERATIVE_START = re.compile(
    r"^(evaluate|assess|consider|reflect|review|watch|explore|remember|think|"
    r"leverage|adopt|prepare)\b", re.I)
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PROPER_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,2}\b")


def _voice_violations(text: str) -> list[str]:
    issues = []
    low = text.lower()
    for b in _BANNED_PHRASES:
        if b in low:
            issues.append(f"phrase:{b}")
    if _SECOND_PERSON.search(text):
        issues.append("second-person")
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]
    if sents and _IMPERATIVE_START.match(sents[-1]):
        issues.append("imperative-closer")
    wc = len(text.split())
    if wc < 60 or wc > 100:
        issues.append(f"wordcount:{wc}")
    return issues


def _grounding_issues(text: str, src: str) -> list[str]:
    """Conservative: flag specific numbers / multi-word proper nouns in the brief that don't
    appear in the source text. Skips entirely if the source is too thin to verify against."""
    if not src or len(src) < 200:
        return []
    issues = []
    src_nums = {n.replace(",", "").rstrip(".") for n in _NUM_RE.findall(src)}
    for n in _NUM_RE.findall(text):
        nn = n.replace(",", "").rstrip(".")
        if len(nn.replace(".", "")) < 2:   # ignore tiny numbers to avoid noise
            continue
        if nn not in src_nums:
            issues.append(f"number:{n}")
    src_low = src.lower()
    for phrase in _PROPER_RE.findall(text):
        words = [w for w in phrase.split() if len(w) >= 4]
        if words and not any(w.lower() in src_low for w in words):
            issues.append(f"name:{phrase}")
    return issues


async def _regenerate_one(it: dict, reasons: list[str]) -> tuple[str, str]:
    """Re-write ONE brief, telling the model exactly which checks the last draft failed."""
    src = (it.get("_src_text") or "").strip()
    prompt = (
        "Rewrite the 4-sentence brief (70-95 words) for this AI/ML item, for an engineer "
        "building AI products. Be specific and factual; use only details present in the text.\n"
        "The previous draft failed these checks: " + "; ".join(reasons) + ".\n"
        "BANNED phrasing: 'This matters to...', 'is notable for...', 'demonstrates the potential "
        "of', 'highlights the importance of'. No second person. Don't close with an instruction.\n"
        f"Classify it into exactly ONE of: {', '.join(sorted(VALID_CATEGORIES))}.\n\n"
        f"({it['source']}) {it.get('title', '')}\n    text: {src[:1800]}\n\n"
        'Respond as JSON: {"text": "...", "category": "..."}'
    )
    try:
        raw = await _chat(
            [{"role": "user", "content": prompt}],
            task="summarize_repair",
            response_format={"type": "json_object"},
            temperature=0.3,
        )
        data = json.loads(raw or "{}")
        return (data.get("text") or ""), (data.get("category") or "").strip().capitalize()
    except Exception as e:
        log.warning("brief regeneration failed: %s", e)
        return "", ""


async def _validate_and_fix(items: list[dict]) -> list[dict]:
    """Flag briefs that break voice/format or grounding, attempt ONE regeneration each, and keep
    whichever version has fewer issues. Never loops, never raises."""
    if not VALIDATE_BRIEFS:
        return items
    to_fix = []
    for it in items:
        brief = (it.get("brief") or "").strip()
        if not brief:
            continue
        issues = _voice_violations(brief) + _grounding_issues(brief, it.get("_src_text", ""))
        if issues:
            to_fix.append((it, issues))
    if not to_fix:
        return items

    async def fix(it: dict, issues: list[str]) -> bool:
        new_text, new_cat = await _regenerate_one(it, issues)
        if not new_text:
            return False
        new_issues = _voice_violations(new_text) + _grounding_issues(new_text, it.get("_src_text", ""))
        if len(new_issues) < len(issues):           # keep the better of the two
            it["brief"] = new_text
            if new_cat in VALID_CATEGORIES:
                it["category"] = new_cat
            return True
        return False

    results = await asyncio.gather(*[fix(it, iss) for it, iss in to_fix], return_exceptions=True)
    improved = sum(1 for r in results if r is True)
    log.info("brief validation: %d flagged, %d improved", len(to_fix), improved)
    return items


def _html_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _md_to_tg_html(text: str) -> str:
    """Convert the light markdown LLMs emit (**bold**, * / - bullets, ## headings) into
    Telegram-safe HTML. Telegram uses parse_mode=HTML, so raw markdown renders as literal `**`
    asterisks (this bit /ask). Escape &<> first, THEN re-introduce tags so the result is valid."""
    out = _html_escape(text)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)          # **bold**
    out = re.sub(r"__(.+?)__", r"<b>\1</b>", out)              # __bold__
    out = re.sub(r"(?m)^\s{0,3}#{1,6}\s*(.+?)\s*$", r"<b>\1</b>", out)  # # heading -> bold line
    out = re.sub(r"(?m)^(\s*)[*\-]\s+", r"\1• ", out)          # * / - bullets -> •
    return out


def _freshness(published) -> str:
    """Relative recency label for the meta line (empty if no date)."""
    if not published:
        return ""
    now = local_now()
    pub = published if published.tzinfo else published.replace(tzinfo=timezone.utc)
    days = (now.date() - pub.astimezone(now.tzinfo).date()).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days}d ago"


def render_md(items: list[dict], title_suffix: str = "") -> str:
    today = local_today().isoformat()
    if not items:
        return f"<b>AI Digest — {today}{title_suffix}</b>\n\n<i>Quiet morning.</i>"

    out = [f"<b>AI Digest — {today}{title_suffix}</b>", ""]
    for idx, it in enumerate(items, 1):
        title = (it.get("title") or "").strip() or it["url"]
        meta = []
        if it.get("category"):
            meta.append(_html_escape(it["category"]))
        meta.append(_html_escape(it["source"]))
        meta.append(f"{it.get('score', '?')}/10")
        fresh = _freshness(it.get("published"))
        if fresh:
            meta.append(fresh)
        out.append(f"{idx}. <b>{_html_escape(title)}</b>")
        out.append(it["url"])
        out.append("<i>" + " · ".join(meta) + "</i>")
        brief = (it.get("brief") or "").strip()
        if brief:
            out.append(_html_escape(brief))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


async def _run_pipeline(title_suffix: str = "", preview: bool = False) -> dict:
    """preview=True is the safe admin-only mode: NO DB writes, recency anchored
    in-memory, and the digest is sent ONLY to the admin chat with a TEST header
    Used to test without delivering for real.
    Wrapped by run_pipeline(), which adds the run lock + abort handling."""
    errored: set[str] = set()
    raw_items = await gather_all(errored=errored)
    log.info("gathered %d items (preview=%s)", len(raw_items), preview)

    if not preview:
        present = {it.get("source") for it in raw_items}
        alerts: list[str] = []
        if not raw_items:
            alerts.append("0 items gathered (all sources failed?)")
        dead = await _check_source_health("digest", _source_names(_load_sources()), present, errored)
        if dead:
            alerts.append("dead feeds: " + ", ".join(dead))
        if alerts:
            await _alert_admin("⚠️ Digest\n" + "\n".join(alerts))

    new_items = await dedupe_against_db(raw_items)
    log.info("%d new after dedupe", len(new_items))
    if not new_items:
        return {"status": "no_new", "preview": preview}

    now = datetime.now(timezone.utc)
    if not preview:
        # new_items may include already-stored-but-unsent items; only insert the
        # genuinely new ones so we don't reset their fetched_at or error on dup _id.
        existing_cursor = articles.find(
            {"_id": {"$in": [it["_id"] for it in new_items]}}, {"_id": 1}
        )
        already_stored = {doc["_id"] async for doc in existing_cursor}
        docs = [
            {
                "_id": it["_id"],
                "url": it["url"],
                "title": it["title"],
                "summary": it["summary"],
                "published": it.get("published"),
                "source": it["source"],
                "fetched_at": now,
                "score": None,
                "brief": None,
                "sent": False,
            }
            for it in new_items
            if it["_id"] not in already_stored
        ]
        if docs:
            try:
                await articles.insert_many(docs, ordered=False)
            except Exception as e:
                log.warning("insert_many partial failure (likely dupes): %s", e)

        # Date-less items (scraped lab pages expose no publish date) fall back to
        # fetched_at — when we FIRST saw them — as the recency anchor. Pull stored
        # fetched_at for every candidate so previously-seen items age out properly.
        fetched_map: dict[str, datetime] = {}
        async for doc in articles.find(
            {"_id": {"$in": [it["_id"] for it in new_items]}}, {"fetched_at": 1}
        ):
            fetched_map[doc["_id"]] = doc.get("fetched_at")
    else:
        fetched_map = {}  # no DB writes/reads in preview; anchor recency in-memory

    def _recent(it: dict) -> bool:
        eff = it.get("published") or fetched_map.get(it["_id"]) or (now if preview else None)
        if eff is None:
            return False
        if eff.tzinfo is None:
            eff = eff.replace(tzinfo=timezone.utc)
        # Per-source window: wider for low-cadence quality sources.
        cutoff = now - timedelta(hours=_lookback_hours_for(it.get("source", "")))
        return eff >= cutoff

    recent = [it for it in new_items if _recent(it)]
    log.info("%d items in lookback window", len(recent))

    # 1) LLM relevance (0-100) + same-story duplicate groups.
    dup_groups = await rank(recent)
    # 1a) Discount sources the model systematically over-scores (e.g. Medium),
    #     applied before the quality bar so it affects qualifying, not just order.
    for it in recent:
        pen = _source_penalty(it.get("source", ""))
        if pen:
            it["llm_score"] = max(0, it.get("llm_score", 50) - pen)
    # 2) Ordering score = relevance + source authority + recency.
    for it in recent:
        it["rank_score"] = _rank_score(it, now)
    # 3) Collapse same-story duplicates to their best representative.
    deduped, merged = _dedupe_clusters(recent, dup_groups, now)
    # 4) Two-tier selection on the (cluster-best) LLM score, ordered by rank_score.
    #    Strong items always make it (diversity preferred, but the cap relaxes so we
    #    never discard strong content). Weak items only pad toward top_n when there
    #    aren't enough strong ones, and stay under a HARD cap so mediocre filler
    #    from one source can't dominate.
    floor = settings.min_score * 10
    strong_bar = settings.strong_score * 10
    deduped.sort(key=lambda x: x.get("rank_score", 0), reverse=True)
    strong = [it for it in deduped if it.get("llm_score", 0) >= strong_bar]
    weak = [it for it in deduped if floor <= it.get("llm_score", 0) < strong_bar]
    cap = settings.max_per_source_digest
    top_n = settings.top_n

    chosen, leftover_strong, counts = _cap_fill(strong, top_n, cap)
    if len(chosen) < top_n:                       # relax cap: strong content is all worth showing
        chosen += leftover_strong[: top_n - len(chosen)]
    if len(chosen) < top_n and len(strong) < settings.min_strong:
        pad, _, _ = _cap_fill(weak, top_n - len(chosen), cap, counts)  # hard cap on weak padding
        chosen += pad
    top = chosen[:top_n]
    dropped_tail = max(0, (len(strong) + len(weak)) - len(top))
    # Display relevance as /10 from the 0-100 LLM score.
    for it in top:
        it["score"] = round(it.get("llm_score", 50) / 10)
    log.info(
        "scoring: recent=%d, dup_merged=%d, strong=%d, weak=%d, kept=%d, dropped_tail=%d",
        len(recent), merged, len(strong), len(weak), len(top), dropped_tail,
    )

    today_iso = local_today().isoformat()
    stats = {
        "gathered": len(raw_items),
        "new_after_dedupe": len(new_items),
        "in_lookback": len(recent),
        "duplicates_merged": merged,
        "strong": len(strong),
        "weak": len(weak),
        "kept": len(top),
        "dropped_tail": dropped_tail,
        "min_score": settings.min_score,
        "strong_score": settings.strong_score,
        "top_n": settings.top_n,
    }

    # Nothing cleared the bar: don't spam users and don't clobber an existing
    # digest. Only record an empty "Quiet morning" digest if today has none yet.
    if not top:
        if preview:
            await telegram.send_long(
                "🧪 TEST (admin only)\n\n" + render_md([], title_suffix),
                chat_id=settings.telegram_chat_id,
            )
            return {"status": "no_qualifying", "count": 0, "preview": True, "stats": stats}
        existing = await digests.find_one({"_id": today_iso})
        if not existing:
            await digests.update_one(
                {"_id": today_iso},
                {"$set": {
                    "date": today_iso,
                    "article_ids": [],
                    "markdown": render_md([], title_suffix),
                    "created_at": now,
                    "stats": stats,
                }},
                upsert=True,
            )
        log.info("no qualifying items; skipped broadcast")
        return {"status": "no_qualifying", "count": 0, "stats": stats}

    top = await summarize(top)
    # If summarization produced no briefs at all, the LLM call broadly failed —
    # don't ship a brief-less digest; abort so the admin is alerted and items stay
    # eligible for the next run.
    if all(not (it.get("brief") or "").strip() for it in top):
        raise PipelineAbort("summarize returned no briefs for any item")
    md = render_md(top, title_suffix)

    if preview:  # admin-only, no DB writes
        await telegram.send_long("🧪 TEST (admin only)\n\n" + md,
                                 chat_id=settings.telegram_chat_id)
        return {"status": "sent", "count": len(top), "preview": True,
                "delivered_to": 0, "stats": stats}

    # Deliver FIRST, then persist + mark sent. Marking sent before a failed send
    # would lose these items forever (sent-based dedup never resurfaces them);
    # the accepted tradeoff is a small re-send risk over a silent-loss risk.
    # Personal tool: delivery is the owner's chat (TELEGRAM_CHAT_ID) + deep-read buttons.
    delivered = await telegram.deliver_daily(md, date=today_iso, n_items=len(top))
    if delivered == 0:
        log.error("delivery failed; NOT marking sent "
                  "(items stay eligible for the next run)")
        await _alert_admin("⚠️ Digest: delivery failed; items kept eligible.")
        return {"status": "delivery_failed", "count": len(top),
                "delivered_to": 0, "stats": stats}

    ops = [
        UpdateOne(
            {"_id": it["_id"]},
            {"$set": {
                "score": it.get("score"),
                "llm_score": it.get("llm_score"),
                "rank_score": round(it.get("rank_score", 0), 2),
                "brief": it.get("brief"),
                "category": it.get("category"),   # Research/Release/Safety/Tooling/Industry
                "sent": True,
            }},
        )
        for it in top
    ]
    await articles.bulk_write(ops, ordered=False)

    await digests.update_one(
        {"_id": today_iso},
        {
            "$set": {
                "date": today_iso,
                "article_ids": [it["_id"] for it in top],
                "markdown": md,
                "created_at": now,
                "stats": stats,
            }
        },
        upsert=True,
    )

    return {
        "status": "sent",
        "count": len(top),
        "delivered_to": delivered,
        "stats": stats,
    }


async def run_pipeline(title_suffix: str = "", preview: bool = False) -> dict:
    """Public entry point. Wraps _run_pipeline with a per-(edition, date) run lock
    (so overlapping scheduled + manual runs can't double-broadcast) and turns a
    PipelineAbort into an admin alert + 'aborted' status instead of a broadcast.
    Preview runs skip the lock (they never broadcast or write)."""
    if preview:
        try:
            return await _run_pipeline(title_suffix, preview=True)
        except PipelineAbort as e:
            log.error("preview aborted: %s", e)
            await _alert_admin(f"⚠️ PREVIEW aborted: {e}")
            return {"status": "aborted", "reason": str(e), "preview": True}

    key = f"digest:{local_today().isoformat()}"
    if not await _acquire_run_lock(key):
        log.warning("run_pipeline: lock held for %s; skipping to avoid double-broadcast", key)
        return {"status": "locked", "key": key}
    try:
        return await _run_pipeline(title_suffix, preview=False)
    except PipelineAbort as e:
        log.error("tech digest aborted: %s", e)
        await _alert_admin(f"⚠️ Digest ABORTED (nothing delivered): {e}")
        return {"status": "aborted", "reason": str(e)}
    finally:
        await _release_run_lock(key)


async def _latest_digest() -> dict | None:
    cursor = digests.find({}).sort("date", -1).limit(1)
    docs = [d async for d in cursor]
    return docs[0] if docs else None


def _looks_like_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def _header(title: str, source: str, url: str) -> str:
    src = f"<i>{_html_escape(source)}</i>\n" if source else ""
    return f"<b>{_html_escape(title)}</b>\n{src}{_html_escape(url)}"


async def _resolve_target(arg: str | int) -> tuple[str, str, str] | str:
    """Resolve a digest item number or a URL to (title, source, url).
    Returns an error string (HTML) if it can't be resolved."""
    if isinstance(arg, str) and _looks_like_url(arg):
        return ("", "", arg.strip())

    try:
        n = int(arg)
    except (TypeError, ValueError):
        return "<i>Give an item number (e.g. 3) or a URL.</i>"

    digest = await _latest_digest()
    if not digest:
        return "<i>No digest available yet. Run /run first.</i>"
    ids = digest.get("article_ids") or []
    if not ids:
        return "<i>The latest digest has no items.</i>"
    if n < 1 or n > len(ids):
        return (
            f"<i>Item {n} is out of range — the latest digest "
            f"({digest['_id']}) has {len(ids)} items. Pick 1–{len(ids)}.</i>"
        )
    art = await articles.find_one({"_id": ids[n - 1]})
    if not art:
        return "<i>That article is no longer in the database.</i>"
    return (art.get("title") or art["url"], art.get("source", ""), art["url"])


_ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]+\.[0-9]+(?:v[0-9]+)?)", re.I)


def _arxiv_html_url(url: str) -> str | None:
    """For an arXiv abs/pdf URL, return the full-text HTML URL, else None."""
    m = _ARXIV_RE.search(url)
    if not m:
        return None
    return f"https://arxiv.org/html/{m.group(1)}"


async def _read_body(url: str, fallback_art: dict | None = None) -> str | None:
    # Reddit blocks HTML/.json from datacenter IPs; read via the per-post .rss.
    # Self-text posts give a body; link posts point to a readable external URL.
    if is_reddit_post(url):
        text, external_url = await fetch_reddit_post(url)
        if text and len(text) >= 200:
            return text
        if external_url:
            log.info("following Reddit link post to %s", external_url)
            ext = await _read_body(external_url)
            if ext:
                return ext
        # Fall through to stored excerpt if available.
        if fallback_art:
            body = ((fallback_art.get("summary") or "") + "\n\n"
                    + (fallback_art.get("brief") or "")).strip()
            return body or None
        return None

    # For arXiv, prefer the full-text HTML page (has equations) over the abstract.
    html_url = _arxiv_html_url(url)
    if html_url and "/html/" not in url:
        html_body = await fetch_article_text(html_url)
        # Full papers are long; the abstract page is short. Require real length so a
        # "no HTML available" stub falls through to the abstract.
        if html_body and len(html_body) >= 2000:
            log.info("using arXiv HTML full text for %s", url)
            return html_body

    body = await fetch_article_text(url)
    if body and len(body) >= 200:
        return body
    if fallback_art:
        body = ((fallback_art.get("summary") or "") + "\n\n"
                + (fallback_art.get("brief") or "")).strip()
        return body or None
    return None


async def _llm_breakdown(
    title: str, source: str, url: str, prompt: str, *, task: str,
    model: str | None = None, user=None,
) -> str:
    try:
        text = await _chat(
            [{"role": "user", "content": prompt}], task=task, model=model,
            temperature=0.3, user=user,
        )
    except Exception as e:
        log.warning("LLM breakdown failed for %s: %s", url, e)
        return f"{_header(title or url, source, url)}\n\n<i>Failed — try again in a moment.</i>"
    return f"{_header(title or url, source, url)}\n\n{_md_to_tg_html(text)}"


_SUMMARY_PROMPT = (
    "You are briefing a technical reader (AI/ML researcher & engineer) on one article.\n"
    "Write a DETAILED breakdown of the content below. Use these plain-text sections, "
    "each on its own line, no markdown and no HTML tags:\n"
    "Overview: 1-2 sentences on what this is.\n"
    "Key points: 3-6 dash-prefixed lines with the concrete substance "
    "(techniques, numbers, results, claims).\n"
    "Why it matters: 1-2 sentences on the significance for LLM research, "
    "applied AI engineering, or AI safety.\n"
    "Caveats: optional 1-2 lines on limitations, hype, or missing detail.\n\n"
    "Be specific and faithful to the text. Do not invent facts not present.\n\n"
)

_MATH_PROMPT = (
    "You are a maths tutor explaining the mathematical content of the text below to a "
    "technical reader who wants the intuition AND the detail.\n"
    "FIRST decide whether the text contains substantive mathematics — equations, "
    "derivations, proofs, algorithms with formal complexity, loss functions, statistical "
    "methods, etc.\n"
    "If it does NOT, reply with exactly this single line and nothing else:\n"
    "No substantive maths to explain in this source.\n\n"
    "If it DOES, write a detailed but simple breakdown using these plain-text sections, "
    "each on its own line, no markdown and no HTML tags:\n"
    "The setup: what problem the maths is solving, in plain words.\n"
    "The key equations: for each important formula, state it in words (and simple inline "
    "notation like x^2, sum, integral), then explain every term.\n"
    "Step by step: walk through the derivation or algorithm in numbered dash lines, simply.\n"
    "Intuition: the 'why it works' in plain language.\n"
    "Be faithful to the source; do not invent maths that isn't there.\n\n"
)


async def summarise_digest_item(n: int = 1, user=None) -> str:
    """Read item N of the latest digest and return a detailed HTML breakdown."""
    target = await _resolve_target(n)
    if isinstance(target, str):
        return target
    title, source, url = target
    art = await articles.find_one({"url": url})
    body = await _read_body(url, fallback_art=art)
    if not body:
        return (f"{_header(title or url, source, url)}\n\n"
                "<i>Couldn't read the full article and no excerpt is available.</i>")
    prompt = f"{_SUMMARY_PROMPT}TITLE: {title}\nSOURCE: {source}\nARTICLE TEXT:\n{body}"
    return await _llm_breakdown(title, source, url, prompt, task="summarise", user=user)


async def deepread_digest_item(date: str, n: int, user=None) -> str:
    """Deep-read (the 🔎 button callback): item `n` of the digest dated `date`. Returns a cached
    breakdown if one exists for that article, otherwise fetches the full article + one LLM call
    and caches the result so repeat taps are instant and free."""
    from app.db import deepreads
    d = await digests.find_one({"_id": date})
    ids = (d or {}).get("article_ids") or []
    if not ids:
        return "<i>That digest is no longer available.</i>"
    if n < 1 or n > len(ids):
        return f"<i>Item {n} is out of range — that digest has {len(ids)} items.</i>"
    aid = ids[n - 1]
    art = await articles.find_one({"_id": aid})
    if not art:
        return "<i>That article is no longer in the database.</i>"

    cached = await deepreads.find_one({"_id": aid})
    if cached and cached.get("html"):
        return cached["html"]

    title = art.get("title") or art["url"]
    source, url = art.get("source", ""), art["url"]
    body = await _read_body(url, fallback_art=art)
    if not body:
        return f"{_header(title, source, url)}\n\n<i>Couldn't read the full article.</i>"
    prompt = f"{_SUMMARY_PROMPT}TITLE: {title}\nSOURCE: {source}\nARTICLE TEXT:\n{body}"
    result = await _llm_breakdown(title, source, url, prompt, task="summarise", user=user)
    if "Failed — try again" not in result:   # don't cache a transient LLM failure
        try:
            await deepreads.update_one(
                {"_id": aid},
                {"$set": {"url": url, "html": result, "created_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
        except Exception as e:
            log.warning("deepread cache store failed for %s: %s", aid, e)
    return result


_BLOCKED_HINT_DOMAINS = ("medium.com", "towardsdatascience.com", "x.com", "twitter.com")


def _unreadable_msg(url: str) -> str:
    note = (
        "the site blocks automated reading (Medium, X and some paywalled sites do)"
        if any(d in url for d in _BLOCKED_HINT_DOMAINS)
        else "the page couldn't be fetched (paywall, login, or non-article page)"
    )
    return (
        f"{_header(url, '', url)}\n\n"
        f"<i>Couldn't read that page — {note}. "
        "arXiv links and most blogs work well.</i>"
    )


async def summarise_url(url: str, user=None) -> str:
    """Deep-read an arbitrary URL and return a detailed HTML breakdown."""
    if not _looks_like_url(url):
        return "<i>That doesn't look like a URL. Usage: /summariseurl https://…</i>"
    body = await _read_body(url)
    if not body:
        return _unreadable_msg(url)
    prompt = f"{_SUMMARY_PROMPT}URL: {url}\nARTICLE TEXT:\n{body}"
    return await _llm_breakdown("", "", url, prompt, task="summariseurl", user=user)


async def summarise_math(arg: str | int, user=None) -> str:
    """Explain the mathematical content of a digest item (by N) or a URL."""
    target = await _resolve_target(arg)
    if isinstance(target, str):
        return target
    title, source, url = target
    art = await articles.find_one({"url": url})
    body = await _read_body(url, fallback_art=art)
    if not body:
        return f"{_header(title or url, source, url)}\n\n<i>Couldn't read that source.</i>"
    prompt = f"{_MATH_PROMPT}TITLE: {title}\nSOURCE: {source}\nTEXT:\n{body}"
    return await _llm_breakdown(
        title, source, url, prompt, task="summarisemath", model=_reasoning_model(), user=user
    )


_STOPWORDS = {
    "the", "and", "for", "with", "what", "whats", "which", "that", "this", "from",
    "are", "was", "were", "did", "does", "has", "have", "had", "any", "new", "about",
    "into", "how", "why", "who", "when", "where", "their", "they", "them", "out",
    "latest", "recent", "tell", "show", "give", "list", "find", "you",
}


def _keywords(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9.\-]{2,}", text.lower())
    return [w for w in dict.fromkeys(words) if w not in _STOPWORDS][:8]


async def search_articles(query: str, limit: int = 10) -> str:
    """Keyword search over stored articles; returns a numbered HTML list."""
    query = (query or "").strip()
    if not query:
        return "<i>Usage: /search &lt;keywords&gt;</i>"
    regex = re.escape(query)
    cursor = (
        articles.find(
            {"$or": [
                {"title": {"$regex": regex, "$options": "i"}},
                {"summary": {"$regex": regex, "$options": "i"}},
            ]},
            {"title": 1, "url": 1, "source": 1, "score": 1},
        )
        .sort([("score", -1), ("fetched_at", -1)])
        .limit(limit)
    )
    rows = [d async for d in cursor]
    if not rows:
        return f"<i>No articles match “{_html_escape(query)}”.</i>"
    out = [f"<b>Results for “{_html_escape(query)}”</b>", ""]
    for i, d in enumerate(rows, 1):
        score = d.get("score")
        sc = f" · {score}/10" if score is not None else ""
        out.append(f"{i}. <b>{_html_escape(d.get('title') or d['url'])}</b>")
        out.append(f"<i>{_html_escape(d.get('source',''))}{sc}</i>")
        out.append(_html_escape(d["url"]))
        out.append("")
    return "\n".join(out).rstrip()


async def _ask_retrieve(query: dict, sort: list) -> list[dict]:
    """Search the live archive AND the legacy `articles_business` archive (kept read-only after
    the editions merged, so months of scored items stay answerable), merge, dedupe by _id, and
    return the top items by score."""
    from app.db import articles_business
    rows: list[dict] = []
    for coll in (articles, articles_business):
        rows += [d async for d in coll.find(query).sort(sort).limit(12)]
    seen: set[str] = set()
    uniq: list[dict] = []
    for d in sorted(rows, key=lambda x: (x.get("score") or 0), reverse=True):
        if d["_id"] not in seen:
            seen.add(d["_id"])
            uniq.append(d)
    return uniq[:15]


async def answer_question(question: str, user=None) -> str:
    """RAG over stored articles (both editions): retrieve relevant ones, answer with citations."""
    question = (question or "").strip()
    if not question:
        return "<i>Usage: /ask &lt;your question&gt;</i>"

    kws = _keywords(question)
    rows: list[dict] = []
    if kws:
        regexes = [{"title": {"$regex": re.escape(k), "$options": "i"}} for k in kws]
        regexes += [{"summary": {"$regex": re.escape(k), "$options": "i"}} for k in kws]
        rows = await _ask_retrieve({"$or": regexes}, [("score", -1), ("fetched_at", -1)])
    if not rows:
        # Fall back to recent high-scoring items so /ask still has context.
        rows = await _ask_retrieve({"score": {"$ne": None}}, [("fetched_at", -1)])
    if not rows:
        return "<i>No articles in the database yet to answer from.</i>"

    ctx_lines = []
    for i, d in enumerate(rows, 1):
        excerpt = (d.get("brief") or d.get("summary") or "").strip()
        ctx_lines.append(
            f"[{i}] {d.get('title','')} ({d.get('source','')})\n"
            f"    {excerpt[:300]}\n    {d.get('url','')}"
        )
    context = "\n".join(ctx_lines)

    prompt = (
        "Answer the user's question using ONLY the article context below. "
        "Cite sources inline as [1], [2] matching the numbered list. "
        "If the context doesn't contain the answer, say so plainly — do not invent. "
        "Plain text only, no markdown or HTML tags.\n\n"
        f"QUESTION: {question}\n\n"
        f"ARTICLES:\n{context}"
    )

    try:
        answer = await _chat(
            [{"role": "user", "content": prompt}],
            task="ask",
            model=_reasoning_model(),
            temperature=0.3,
            user=user,
        )
    except Exception as e:
        log.warning("answer_question LLM call failed: %s", e)
        return "<i>Couldn't answer right now — try again in a moment.</i>"

    # Append a compact source list for the citations.
    srcs = "\n".join(
        f"[{i}] {_html_escape(d['url'])}" for i, d in enumerate(rows, 1)
    )
    return f"{_md_to_tg_html(answer)}\n\n<b>Sources</b>\n{srcs}"


async def usage_summary(days: int = 7) -> dict:
    """Aggregate llm_usage over the last N days: totals + per-task + per-model."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    match = {"$match": {"ts": {"$gte": since}}}

    by_task = [
        d async for d in llm_usage.aggregate([
            match,
            {"$group": {
                "_id": "$task",
                "calls": {"$sum": 1},
                "tokens": {"$sum": "$total_tokens"},
                "cost": {"$sum": "$est_cost_usd"},
            }},
            {"$sort": {"cost": -1}},
        ])
    ]
    by_model = [
        d async for d in llm_usage.aggregate([
            match,
            {"$group": {
                "_id": "$model",
                "calls": {"$sum": 1},
                "tokens": {"$sum": "$total_tokens"},
                "cost": {"$sum": "$est_cost_usd"},
            }},
            {"$sort": {"cost": -1}},
        ])
    ]
    return {
        "days": days,
        "total_calls": sum(d["calls"] for d in by_task),
        "total_tokens": sum(d["tokens"] for d in by_task),
        "total_cost_usd": round(sum(d["cost"] for d in by_task), 6),
        "by_task": by_task,
        "by_model": by_model,
    }
