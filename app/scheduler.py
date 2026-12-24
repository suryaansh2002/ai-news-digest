import logging

from apscheduler.jobstores.mongodb import MongoDBJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from pymongo import MongoClient

from app.config import settings
from app.digest.pipeline import run_pipeline

log = logging.getLogger(__name__)


def make_scheduler() -> AsyncIOScheduler:
    jobstores = {
        "default": MongoDBJobStore(
            database=settings.effective_mongo_db,
            collection="apscheduler_jobs",
            host=settings.mongo_url,
        )
    }
    scheduler = AsyncIOScheduler(jobstores=jobstores, timezone="UTC")
    # The daily digest — one edition, delivered to the owner only.
    scheduler.add_job(
        run_pipeline,
        CronTrigger(hour=settings.cron_hour, minute=settings.cron_minute, timezone="UTC"),
        id="daily_digest",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
        replace_existing=True,
    )
    return scheduler


JOBSTORE_COLLECTION = "apscheduler_jobs"

# Every job id this build defines. Anything else found in the jobstore is stale.
EXPECTED_JOB_IDS = {"daily_digest"}


def prune_unknown_jobs(scheduler: AsyncIOScheduler) -> list[str]:
    """Remove persisted jobs this build no longer defines. Returns the ids dropped.

    The Mongo jobstore outlives the code. A job whose callable was deleted — `weekly_business`
    and `renewals` both were, in the 2026-09 strip — is happily reloaded on the next enabled
    boot and then blows up at fire time with an import error, which is a miserable way to find
    out. `replace_existing=True` only covers ids we still register, so sweep the rest.
    Best-effort: a failure here must never stop the scheduler.
    """
    removed: list[str] = []
    for job in scheduler.get_jobs():
        if job.id in EXPECTED_JOB_IDS:
            continue
        try:
            job.remove()
            removed.append(job.id)
        except Exception:
            log.warning("[scheduler] could not remove stale job %s", job.id, exc_info=True)
    if removed:
        log.warning("[scheduler] removed %d stale persisted job(s): %s",
                    len(removed), ", ".join(removed))
    return removed


def purge_persisted_jobs() -> int:
    """Delete every job doc from this app's APScheduler jobstore. Returns the count.

    Called at startup when ``settings.scheduler_enabled`` is off. The scheduler is
    never started in that case so nothing fires regardless, but a leftover job doc
    would be picked straight back up (and, within its misfire grace window, could
    fire once) the moment scheduling is re-enabled. Best-effort: startup must never
    fail because the purge did.
    """
    client = None
    try:
        client = MongoClient(settings.mongo_url)
        deleted = client[settings.effective_mongo_db][JOBSTORE_COLLECTION].delete_many({}).deleted_count
        log.info("[scheduler] purged %d persisted job(s) from %s.%s",
                 deleted, settings.effective_mongo_db, JOBSTORE_COLLECTION)
        return deleted
    except Exception:
        log.warning("[scheduler] could not purge persisted jobs", exc_info=True)
        return 0
    finally:
        if client is not None:
            client.close()
