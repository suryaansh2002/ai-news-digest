from motor.motor_asyncio import AsyncIOMotorClient

from app.config import settings

client = AsyncIOMotorClient(settings.mongo_url)
db = client[settings.effective_mongo_db]

articles = db["articles"]
digests = db["digests"]
llm_usage = db["llm_usage"]

# Daily call counters for the free LLM providers (`_PROVIDERS` in app/digest/pipeline.py),
# keyed by "<provider>:<YYYY-MM-DD UTC>" so this project stays inside the free-tier
# daily quotas. No extra indexes needed (keyed by _id).
provider_usage = db["provider_usage"]

# Legacy: the "AI for Professionals" edition had its own collections until the two dailies
# merged (2026-09-05). Nothing writes these any more — `articles_business` is still READ by
# /ask and search so months of already-scored items stay answerable.
articles_business = db["articles_business"]

# Per-(edition, date) run locks (idempotency: stop overlapping scheduled + manual
# runs from double-broadcasting) and per-source zero-streak tracking (dead-feed
# alerting). Keyed by _id, so no extra indexes are needed.
runs = db["runs"]
source_health = db["source_health"]

# Full per-chat message transcript (inbound + outbound). One doc per message; indexed by
# (chat_id, ts) for chronological per-chat reads.
messages = db["messages"]

# Deep-read cache, keyed by article _id: the first tap generates the breakdown (live fetch + one
# LLM call) and stores it here; later taps get the identical cached HTML for free. Shared across
# editions (article _id derives from the URL). TTL-expired so stale pages refresh.
deepreads = db["deepreads"]
DEEPREAD_TTL_DAYS = 14

# Extra recipients of the daily digest: docs with {status: "active", comp: true}. Read-only here;
# edit them directly in Mongo. See `_extra_recipient_ids` in app/bot/telegram.py.
accounts = db["accounts"]


async def init_indexes() -> None:
    await articles.create_index("fetched_at")
    await articles.create_index([("score", -1), ("fetched_at", -1)])
    await articles.create_index("source")
    await digests.create_index("date")
    await llm_usage.create_index("ts")
    await llm_usage.create_index("task")
    await messages.create_index([("chat_id", 1), ("ts", 1)])
    await deepreads.create_index("created_at", expireAfterSeconds=DEEPREAD_TTL_DAYS * 86400)
