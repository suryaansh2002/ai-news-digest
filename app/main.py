import logging
from contextlib import asynccontextmanager
from datetime import date as date_cls

from fastapi import FastAPI, Header, HTTPException, Query, Request

from app.config import crons_allowed_here, settings
from app.db import articles, digests, init_indexes
from app.digest.pipeline import run_pipeline, usage_summary
from app.scheduler import make_scheduler, prune_unknown_jobs, purge_persisted_jobs
from app.bot.telegram import handle_update, set_my_commands

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# httpx logs every request URL at INFO, and Telegram Bot API URLs embed the bot token
# (api.telegram.org/bot<TOKEN>/...): the token was showing up in Render's logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

scheduler = make_scheduler()


def _next_run_iso(job_id: str = "daily_digest") -> str | None:
    """Next fire time for a job, or None when there isn't one.

    With scheduling disabled the scheduler is never started, so its jobs are still
    "pending" and have no ``next_run_time`` attribute at all (accessing it raises).
    Short-circuit on a stopped scheduler so /health keeps answering.
    """
    if not scheduler.running:
        return None
    job = scheduler.get_job(job_id)
    next_run = getattr(job, "next_run_time", None) if job else None
    return next_run.isoformat() if next_run else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(
        "[startup] APP_ENV=%s -> MongoDB=%r%s",
        settings.app_env,
        settings.effective_mongo_db,
        "" if settings.is_prod else "  (dev DB; prod is isolated)",
    )
    await init_indexes()
    await set_my_commands()
    if not crons_allowed_here():
        log.warning("[startup] scheduler NOT started: dev run (APP_ENV=%s) — no digest cron. "
                    "Set DEV_RUN_SCHEDULERS=1 to run crons locally on purpose.", settings.app_env)
    elif settings.scheduler_enabled:
        scheduler.start()
        prune_unknown_jobs(scheduler)   # drop jobs from builds that defined more than this one
        log.info("[startup] scheduler running; next digest %s", _next_run_iso())
    else:
        # Cron is off (config/config.yaml: scheduler_enabled).
        # The scheduler object still exists (so /health and _next_run_iso keep working,
        # reporting no next run) but is never started, and the persisted jobs are dropped
        # so nothing can fire from the jobstore. Webhooks + on-demand runs are unaffected.
        purge_persisted_jobs()
        log.warning("[startup] scheduler DISABLED (scheduler_enabled=false) — "
                    "no daily digest cron will run")
    try:
        yield
    finally:
        if scheduler.running:
            scheduler.shutdown(wait=False)


app = FastAPI(title="AI News Digest", lifespan=lifespan)


def _require_api_key(x_api_key: str | None) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="invalid api key")


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"ok": True, "next_run": _next_run_iso()}


@app.post("/run")
async def run(x_api_key: str | None = Header(default=None, alias="x-api-key")):
    _require_api_key(x_api_key)
    result = await run_pipeline()
    return result


@app.get("/digests")
async def list_digests(limit: int = Query(default=30, ge=1, le=200)):
    cursor = (
        digests.find({}, {"markdown": 0})
        .sort("date", -1)
        .limit(limit)
    )
    return [doc async for doc in cursor]


@app.get("/digests/{date}")
async def get_digest(date: str):
    doc = await digests.find_one({"_id": date})
    if not doc:
        raise HTTPException(status_code=404, detail="not found")
    return doc


@app.get("/digest/{date}")
async def get_digest_json(
    date: str,
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
):
    """Structured (non-markdown) JSON view of one day's prepared digest, gated by
    the same static x-api-key as POST /run. Unlike GET /digests/{date} (the raw
    Mongo doc, unauthenticated), this resolves article_ids into the actual items,
    in digest order."""
    _require_api_key(x_api_key)
    try:
        date_cls.fromisoformat(date)
    except ValueError:
        raise HTTPException(status_code=400, detail="date must be YYYY-MM-DD")

    doc = await digests.find_one({"_id": date})
    if not doc:
        raise HTTPException(status_code=404, detail="no digest for that date")

    article_ids = doc.get("article_ids", [])
    cursor = articles.find(
        {"_id": {"$in": article_ids}},
        {"title": 1, "url": 1, "source": 1, "category": 1, "score": 1,
         "brief": 1, "published": 1},
    )
    by_id = {a["_id"]: a async for a in cursor}
    items = [
        {
            "rank": idx,
            "title": a.get("title"),
            "url": a.get("url"),
            "source": a.get("source"),
            "category": a.get("category") or None,
            "score": a.get("score"),
            "brief": a.get("brief"),
            "published": a.get("published"),
        }
        for idx, aid in enumerate(article_ids, 1)
        if (a := by_id.get(aid)) is not None
    ]

    return {
        "date": doc.get("date", date),
        "created_at": doc.get("created_at"),
        "count": len(items),
        "stats": doc.get("stats", {}),
        "items": items,
    }


@app.get("/articles")
async def list_articles(
    q: str | None = None,
    min_score: int | None = None,
    source: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
):
    query: dict = {}
    if q:
        query["$or"] = [
            {"title": {"$regex": q, "$options": "i"}},
            {"summary": {"$regex": q, "$options": "i"}},
        ]
    if min_score is not None:
        query["score"] = {"$gte": min_score}
    if source:
        query["source"] = source

    cursor = (
        articles.find(query)
        .sort([("score", -1), ("fetched_at", -1)])
        .limit(limit)
    )
    return [doc async for doc in cursor]


@app.get("/usage")
async def usage(days: int = Query(default=7, ge=1, le=365)):
    return await usage_summary(days)


@app.post("/telegram/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(
        default=None, alias="x-telegram-bot-api-secret-token"
    ),
):
    if (
        settings.telegram_webhook_secret
        and x_telegram_bot_api_secret_token != settings.telegram_webhook_secret
    ):
        raise HTTPException(status_code=401, detail="invalid webhook secret")
    update = await request.json()
    return await handle_update(update)
