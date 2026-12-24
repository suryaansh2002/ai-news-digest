import logging
import os
from datetime import date, datetime, timezone as _tz
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)

# Repo root (config.py lives at app/config.py, so parent.parent is the root) and the committed
# config dir. Other modules MUST resolve config/source files via CONFIG_DIR, not their own
# `__file__` (which moves when a module is relocated — that bit us in the 2026-06 reorg).
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
CONFIG_FILE = CONFIG_DIR / "config.yaml"


def _load_config() -> dict:
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


class Settings(BaseSettings):
    """Secrets are read from the environment / .env. All non-secret tuning is
    read from config.yaml (passed in at construction, which takes priority over
    env so behavioural config lives in one committed file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- secrets: environment / .env only ---
    # Free OpenAI-compatible providers the LLM calls fall back through (NVIDIA ->
    # OpenRouter -> Gemini). See
    # app/digest/pipeline.py's _PROVIDERS for the daily caps. Optional so the app still starts before
    # they're configured; _chat() just has fewer providers to try.
    nvidia_api_key: str | None = None
    openrouter_api_key: str | None = None
    gemini_api_key: str | None = None
    mongo_url: str = "mongodb://localhost:27017"
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    telegram_webhook_secret: str | None = None
    api_key: str | None = None

    # --- environment selector: ENV ONLY (deliberately NOT in config.yaml, which
    #     would override env and defeat the switch). Defaults to "dev" so any local
    #     run is isolated from prod; the Render deploy MUST set APP_ENV=prod. ---
    app_env: str = "dev"
    # Database used when app_env != "prod". Same Atlas cluster, separate namespace
    # (verified writable), so local development can never mutate the live DB.
    mongo_db_dev: str = "ai_digest_dev"
    # --- tuning: config.yaml (defaults here are the fallback if the file omits a key) ---
    groq_model: str = "openai/gpt-oss-20b"
    groq_model_reasoning: str | None = None
    mongo_db: str = "ai_digest"
    # Master cron switch for the whole process. OFF = nothing is scheduled.
    # Startup also purges the persisted APScheduler jobstore so a stale job can't fire
    # later. Flip to true here (config/config.yaml) + redeploy to bring the crons back.
    scheduler_enabled: bool = False
    cron_hour: int = 23
    cron_minute: int = 0
    business_cron_hour: int = 23
    business_cron_minute: int = 30
    lookback_hours: int = 30
    lookback_overrides: list[dict] = []
    top_n: int = 10
    min_score: int = 8
    strong_score: int = 8
    min_strong: int = 5
    max_per_source: int = 30
    timezone: str = "Asia/Singapore"
    source_weights: list[dict] = [
        {
            "match": [
                "Anthropic", "OpenAI", "DeepMind", "Google Research",
                "Microsoft Research", "Meta AI", "Mistral", "xAI",
                "DeepSeek", "Hugging Face",
            ],
            "weight": 12,
        },
        {"match": ["arXiv"], "weight": 6},
        {"match": ["Medium"], "weight": 3},
    ]
    recency_boost_max: float = 5
    max_per_source_digest: int = 3
    source_quality_penalties: list[dict] = [{"match": ["Medium"], "penalty": 20}]
    # Exact source names to track but never alert on via _check_source_health, even past
    # DEAD_FEED_DAYS. For a source suspected of a false-positive cause (e.g. an IP-based block
    # from the site's CDN) rather than genuinely being dead. See its docstring.
    dead_feed_alert_muted: list[str] = []

    @property
    def is_prod(self) -> bool:
        return self.app_env == "prod"

    @property
    def effective_mongo_db(self) -> str:
        """The database to actually use: the prod DB only when APP_ENV=prod,
        otherwise the isolated dev DB. Everything (collections + the APScheduler
        jobstore) keys off this, so a dev run cannot read or write prod state."""
        return self.mongo_db if self.is_prod else self.mongo_db_dev


_cfg = _load_config()
settings = Settings(**{k: v for k, v in _cfg.items() if k in Settings.model_fields})

if settings.app_env not in ("dev", "prod"):
    raise ValueError(
        f"APP_ENV must be 'dev' or 'prod', got {settings.app_env!r}. "
        "Refusing to start to avoid an ambiguous database target."
    )

# Deployment guard: in a hosted environment, APP_ENV must be set EXPLICITLY. Otherwise it
# defaults to "dev" and the service silently serves the dev DB — real users stop getting
# anything with no error (this exact outage happened once: APP_ENV was missing on Render, so
# prod ran against ai_digest_dev for days). Crash loudly instead of failing silent. Detected via
# Render's injected env vars; local runs (no RENDER*) keep defaulting to dev as intended.
_on_render = bool(os.environ.get("RENDER") or os.environ.get("RENDER_SERVICE_ID")
                  or os.environ.get("RENDER_SERVICE_NAME"))
if _on_render and not os.environ.get("APP_ENV"):
    raise RuntimeError(
        "APP_ENV is not set, but this looks like a Render deployment. Refusing to start on the "
        "dev database and silently stop serving real users. Set APP_ENV=prod in the Render "
        "environment (or APP_ENV=dev to intentionally run against ai_digest_dev)."
    )


def local_now() -> datetime:
    """Current time in the configured display timezone (falls back to UTC)."""
    try:
        tz = ZoneInfo(settings.timezone)
    except (ZoneInfoNotFoundError, ValueError):
        log.warning("unknown timezone %r; using UTC", settings.timezone)
        tz = _tz.utc
    return datetime.now(tz)


def local_today() -> date:
    """Today's date in the configured display timezone."""
    return local_now().date()


def crons_allowed_here() -> bool:
    """The digest cron runs only in prod, unless DEV_RUN_SCHEDULERS=1. A local run
    once inherited scheduler_enabled=true and delivered a duplicate digest through
    the production bot."""
    if settings.is_prod:
        return True
    return os.environ.get("DEV_RUN_SCHEDULERS", "").strip().lower() in ("1", "true", "yes")
