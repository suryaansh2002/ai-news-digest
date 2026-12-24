# AI Digest

A personal AI/ML news digest. Fetches from a curated source list, scores every item with an LLM,
ranks and dedupes them, stores everything in MongoDB, and delivers a short digest to Telegram.
The same archive backs an on-demand bot: ask questions of recent news, deep-read any item or URL,
and get the maths in a paper explained.

Owner-run by design: `TELEGRAM_CHAT_ID` drives everything (all bot commands, all decisions). A
short list of extra recipients can also get the daily push and tap 🔎 deep-read, but has no
other bot access.

---

## How it works

```
sources.yaml + sources_business.yaml ──► gather (RSS / arXiv / scrape / Reddit / HN)
                   │
                   ├─► dedupe against DB (sent-based)   ──► insert new articles
                   ├─► per-source recency filter
                   ├─► rank: batched LLM scoring @ temp 0  (batches of 20)
                   ├─► source penalty + weight + recency boost
                   ├─► duplicate clustering (top candidates)
                   ├─► two-tier select + per-source diversity cap
                   ├─► summarize into briefs
                   └─► deliver to Telegram ──► mark sent + store digest
```

**Deliver, then mark sent** — never the other way round. Dedup is sent-based, so marking before a
failed delivery would lose those items forever.

**One digest, two source files.** `config/sources.yaml` (research/deep-tech) and
`config/sources_business.yaml` (product, industry, analysis) are unioned into a single pool —
deduped by source name, since the labs appear in both — and everything is scored on ONE scale:
*how much does this change what I should build, how I should build it, or how I should think
about where this is heading?* A paper and a product launch compete directly.

---

## Quick start (local)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # fill in the secrets below
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Local runs default to `APP_ENV=dev` → the isolated `ai_digest_dev` database. The startup log
prints which DB is active. Tuning lives in `config/config.yaml`, already populated.

Preview a digest without sending or writing anything:

```python
from app.digest.pipeline import run_pipeline
await run_pipeline(preview=True)   # admin-only 🧪 TEST message, no DB writes
```

Tests: `.venv/bin/python -m pytest` (selection math + resilience/retry).

---

## Configuration

### Secrets (`.env`, gitignored)

| Var | Purpose |
|---|---|
| `NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` | scoring, summarizing, `/ask`, deep-read. Free tiers, tried in that order; set at least one ([details](docs/digest-llm-routing.md)) |
| `MONGO_URL` | MongoDB Atlas connection string |
| `TELEGRAM_BOT_TOKEN` | the bot |
| `TELEGRAM_CHAT_ID` | **the owner** — full bot access. Extra recipients also get the daily push (see `_extra_recipient_ids` in `app/bot/telegram.py`) but no other access |
| `TELEGRAM_WEBHOOK_SECRET` | verifies inbound webhook posts |
| `API_KEY` | guards `POST /run` (open if unset) |
| `APP_ENV` | `prod` selects the live DB; anything else uses `ai_digest_dev` |

### Tuning (`config/config.yaml`, committed)

Models, cron times, score thresholds, source weights, recency overrides, diversity caps.
**This file overrides env** — it's passed as init kwargs to `Settings`. Restart after editing.

`scheduler_enabled` is the master cron switch, **on since 2026-09-06** — the daily digest fires at
`cron_hour`:`cron_minute` UTC (23:00 UTC = 07:00 SGT). Set it to `false` and redeploy to stop
everything; startup then purges the persisted jobs so nothing can fire from a stale entry.

---

## Telegram bot commands

| Command | Does |
|---|---|
| `/today`, `/yesterday` | that day's digest(s), with 🔎 deep-read buttons |
| `/ask <question>` | answers from the stored archive with citations |
| `/summarise [N]` | deep-read item N of the latest digest |
| `/summariseurl <url>` | deep-read any link |
| `/summarisemath [N\|url]` | walk through the maths in a paper or article |
| `/help` | the list above |

Deep-read results are cached per article (`deepreads`, 14-day TTL), so a repeat tap is free.
Commands are owner-only: anyone else gets a short "this digest is paused" reply — except the
extra recipients, who get no reply at all (that message would be false for them, since
they do receive the digest).

---

## HTTP API

| Method | Path | Auth | Behavior |
|---|---|---|---|
| `GET` / `HEAD` | `/health` | none | `{ok: true, next_run: <iso\|null>}` |
| `POST` | `/run` | `x-api-key` | Runs the pipeline once; `{status, count, stats}` |
| `GET` | `/digests?limit=30` | none | Past digests (no markdown body), newest first |
| `GET` | `/digests/{date}` | none | Full digest for an ISO date; 404 if missing |
| `GET` | `/articles?q=&min_score=&source=&limit=50` | none | Search articles (`limit` capped at 200) |
| `GET` | `/usage?days=7` | none | LLM token usage + estimated cost by task and model |
| `POST` | `/telegram/webhook` | `x-telegram-bot-api-secret-token` | Telegram updates |

---

## Sources

Defined in [`config/sources.yaml`](config/sources.yaml) (and `sources_business.yaml`) — 32 sources
as of the 2026-09-12 quality review. Five kinds:

- **`rss`** — labs/research orgs (OpenAI, DeepMind, Hugging Face, Google Research, Microsoft
  Research), applied AI eng (Latent Space, Together AI), safety (AI Alignment Forum), curators
  (Simon Willison, Sebastian Raschka, Import AI, Exponential View, TLDR AI, Interconnects), Reddit
  via `.rss`, trade press (TechCrunch, The Verge, Wired, MIT Tech Review, Ars Technica, The
  Decoder, VentureBeat, The Guardian)
- **`arxiv`** — `cs.AI`, `cs.CL` via the export API
- **`medium_tags`** — kept lean; Medium is noisy and heavily penalized in scoring
- **`scrape`** — sites with no working feed (Anthropic, Meta AI, Mistral): article links scraped
  from the listing HTML by regex. Article metadata is fetched **concurrently** — a sequential loop
  blew the 25s per-source timeout on Cloudflare-fronted pages and caused false "dead feed" alerts
- **`hn: true`** — Hacker News AI stories above 30 points

Add or remove entries and restart; no code changes needed. Verify a feed URL when adding it — lab
blogs move or drop feeds (which is why Anthropic, Meta and Mistral are scraped). **Before adding a
new source, check it actually converts** — a source that's fetched but never selected for a week
or two is pure scoring overhead; `arXiv cs.LG` and 10 low-yield newsletters/subreddits were
dropped 2026-09-12 on exactly that evidence.

**Per-source recency.** Low-cadence sources get a 7-day window via `lookback_overrides`; the daily
firehose stays at `lookback_hours` (72h). Without this a weekly source would only surface ~3 days
out of 7.

---

## Scoring & prioritization

The biggest quality lever is the `INTERESTS` rubric and `_SCORE_RUBRIC` in
[`app/digest/pipeline.py`](app/digest/pipeline.py) — one scale, anchored on what changes what you
would build. On top of that:

1. **Relevance (0–100), batched** at 20 items per call, temperature 0. One giant call made the
   model saturate at 100; batching restores discrimination (and 40-item batches made the current
   model fail JSON validation on a whole batch). Low-substance content (listicles,
   tutorials, prompt tips, hype) is hard-capped at 30.
2. **Source quality penalty**, subtracted *before* the bar (Medium −30 → padding-only).
3. **Two-tier quality bar.** Strong items (≥ `strong_score × 10`) always qualify; weak items only
   pad toward `top_n` when fewer than `min_strong` strong ones exist. `top_n` is still a ceiling,
   not a guarantee — a day with fewer qualifying items than `min_strong` + padding ships fewer.
4. **Ordering score** = relevance + source weight + recency boost.
5. **Duplicate clustering** over the top candidates — a launch plus its commentary counts once,
   keeping the strongest representative.
6. **Diversity cap** — at most `max_per_source_digest` per source group; relaxes for strong items,
   stays hard for weak padding.

Each digest stores a `stats` block (`gathered`, `new_after_dedupe`, `in_lookback`,
`duplicates_merged`, `strong`, `weak`, `kept`) for tuning.

| Symptom | Knob |
|---|---|
| Too noisy | raise `min_score` / `strong_score` |
| Too sparse | lower `strong_score`, raise `min_strong` to allow more padding, or widen `lookback_hours` |
| A source class never appears | give it a wider window in `lookback_overrides` |
| One source dominates | lower `max_per_source_digest` |
| A source consistently over/under-rated | adjust `source_weights` / `source_quality_penalties` |
| Wrong things scoring high | edit the `INTERESTS` rubric |

---

## MongoDB collections

| Collection | Holds |
|---|---|
| `articles` | every fetched item: `_id` (URL hash), title, url, source, `published`, `fetched_at`, `score` (0–10), `llm_score` (0–100), `rank_score`, `brief`, `category`, `sent` |
| `digests` | one doc per date: `_id` = ISO date, rendered `markdown`, `article_ids`, `stats` |
| `articles_business` | legacy, read-only: the old business edition's archive, still searched by `/ask` |
| `llm_usage` | one doc per LLM call: task, model, tokens |
| `runs` | per-`(edition, date)` run locks — stops overlapping scheduled + manual runs double-sending |
| `source_health` | per-source zero-streaks, for dead-feed alerting |
| `messages` | full per-chat Telegram transcript |
| `deepreads` | deep-read cache, 14-day TTL |
| `apscheduler_jobs` | the cron jobstore (empty while `scheduler_enabled` is false) |

`accounts` is optional: docs with `{status: "active", comp: true}` are extra delivery recipients.

---

## Cost

A digest is ~20 LLM calls (scoring in batches of 20, dedup, then summarising in small chunks), all on
free provider tiers, so the running cost is **$0**. Token usage: `GET /usage?days=30`.

---

## Deployment

Render (Docker, free) + MongoDB Atlas (free) + an uptime pinger for the free-tier spin-down.
**Changes go live only on redeploy.** Secrets are set in the Render dashboard (`sync: false` in
`render.yaml`); tuning is committed in `config/config.yaml`. Register the webhook after deploying:

```bash
.venv/bin/python scripts/set_webhooks.py
```

Render blocks outbound SMTP ports (25/465/587) — relevant only if email is ever reintroduced.

---

## Project layout

```
app/
  main.py                    FastAPI entry, routes, lifespan
  config.py                  settings (.env secrets + config/config.yaml tuning)
  db.py                      Mongo collections + indexes
  scheduler.py               APScheduler cron (Mongo jobstore), gated by scheduler_enabled
  digest/
    pipeline.py              the whole digest + all on-demand bot commands
    sources.py               RSS / scrape / arXiv / Reddit / HN fetchers
  bot/telegram.py            send helpers, deliver_daily, webhook dispatch, deep-read buttons
docs/digest-llm-routing.md   the free-provider fallback
config/                      config.yaml, sources.yaml, sources_business.yaml
tests/                       selection math + resilience + the dev-cron guard
scripts/set_webhooks.py      register the Telegram webhook
```

## Licence

[MIT](LICENSE)
