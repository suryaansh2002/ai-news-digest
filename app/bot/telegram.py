import html
import logging
from datetime import datetime, timedelta, timezone

import httpx

from app.config import local_today, settings

log = logging.getLogger(__name__)

TG_BASE = "https://api.telegram.org"
MAX_CHARS = 4096
SOFT_LIMIT = 3800
MIN_CHUNK = 1500


def _default_chat_id() -> str | None:
    return settings.telegram_chat_id


async def log_message(
    chat_id: int | str | None,
    direction: str,
    text: str,
    *,
    kind: str = "text",
    message_id: int | None = None,
) -> None:
    """Best-effort append to the per-chat transcript (`messages` collection). Never raises —
    transcript logging must not break a reply or a send."""
    if chat_id is None:
        return
    from app.db import messages
    try:
        await messages.insert_one({
            "chat_id": chat_id,
            "direction": direction,          # "in" | "out"
            "kind": kind,                    # "text" | "command" | "callback" | "document"
            "text": (text or "")[:8000],
            "message_id": message_id,
            "ts": datetime.now(timezone.utc),
        })
    except Exception as e:
        log.debug("log_message failed (%s): %s", chat_id, e)


async def send(
    text: str,
    chat_id: int | str | None = None,
    parse_mode: str = "HTML",
    reply_markup: dict | None = None,
) -> bool:
    """Send one message (optionally with an inline keyboard via `reply_markup`). Returns True only
    on a confirmed 2xx from Telegram so callers can tell real delivery from failure — the pipeline
    marks a digest's items `sent` only after delivery actually succeeds (see run_pipeline)."""
    if not settings.telegram_bot_token:
        log.info("Telegram not configured; skipping send")
        return False
    target = chat_id if chat_id is not None else _default_chat_id()
    if target is None:
        log.info("No chat_id to send to; skipping")
        return False
    url = f"{TG_BASE}/bot{settings.telegram_bot_token}/sendMessage"
    payload: dict = {
        "chat_id": target,
        "text": text,
        "disable_web_page_preview": True,
    }
    if parse_mode:   # falsy => send as plain text (alerts interpolate raw '<' from errors)
        payload["parse_mode"] = parse_mode
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        async with httpx.AsyncClient(timeout=20.0) as http:
            r = await http.post(url, json=payload)
            if r.status_code >= 400:
                log.warning(
                    "Telegram send to %s failed (%s): %s",
                    target,
                    r.status_code,
                    r.text,
                )
                return False
            await log_message(target, "out", text, kind="text")
            return True
    except Exception as e:
        log.warning("Telegram send to %s error: %s", target, e)
        return False


async def answer_callback_query(callback_query_id: str | None, text: str | None = None) -> None:
    """Acknowledge an inline-button tap so Telegram clears the button's loading spinner.
    Best-effort; never raises."""
    if not settings.telegram_bot_token or not callback_query_id:
        return
    url = f"{TG_BASE}/bot{settings.telegram_bot_token}/answerCallbackQuery"
    payload: dict = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text
    try:
        async with httpx.AsyncClient(timeout=20.0) as http:
            await http.post(url, json=payload)
    except Exception as e:
        log.debug("answerCallbackQuery failed: %s", e)


def _split_chunks(text: str) -> list[str]:
    """Split text into <=SOFT_LIMIT chunks, preferring paragraph boundaries."""
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= SOFT_LIMIT:
            chunks.append(remaining)
            break
        cut = remaining.rfind("\n\n", 0, SOFT_LIMIT)
        if cut < MIN_CHUNK:
            cut = SOFT_LIMIT
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    return chunks


async def send_long(text: str, chat_id: int | str | None = None,
                    reply_markup: dict | None = None) -> bool:
    """Send a (possibly chunked) message. Returns True only if every chunk was delivered.
    An optional inline keyboard is attached to the final chunk (e.g. the daily's deep-read row)."""
    chunks = _split_chunks(text)
    if len(chunks) <= 1:
        return await send(text, chat_id=chat_id, reply_markup=reply_markup)
    total = len(chunks)
    ok = True
    for i, chunk in enumerate(chunks, 1):
        rm = reply_markup if i == total else None   # keyboard on the last chunk only
        sent_ok = await send(f"<b>({i}/{total})</b>\n{chunk}", chat_id=chat_id, reply_markup=rm)
        ok = ok and sent_ok
    return ok


def _strip_command(text: str) -> str:
    cmd = text.split()[0]
    if "@" in cmd:
        cmd = cmd.split("@", 1)[0]
    return cmd.lower()


HELP_TEXT = (
    "<b>AI Digest</b>\n\n"
    "/today — today's digest\n"
    "/yesterday — yesterday's digest\n"
    "/ask &lt;question&gt; — ask about recent AI news\n"
    "/summarise [N] — deep-read item N of the latest digest\n"
    "/summariseurl &lt;url&gt; — deep-read any link\n"
    "/summarisemath [N|url] — explain the maths in a paper/article\n"
    "/help — this message"
)


def help_text() -> str:
    return HELP_TEXT


# The "/" autocomplete menu. Deep-read is via inline buttons, so /summarise is not listed.
PUBLIC_COMMANDS = [
    ("today", "Today's digest"),
    ("yesterday", "Yesterday's digest"),
    ("ask", "Ask about recent AI news"),
    ("help", "Show commands"),
]


async def set_my_commands() -> None:
    """Register the / autocomplete menu (user commands only)."""
    if not settings.telegram_bot_token:
        return
    base = f"{TG_BASE}/bot{settings.telegram_bot_token}/setMyCommands"
    payload = [{"command": c, "description": d} for c, d in PUBLIC_COMMANDS]
    try:
        async with httpx.AsyncClient(timeout=20.0) as http:
            r = await http.post(base, json={"commands": payload})
            if r.status_code >= 400:
                log.warning("setMyCommands failed (%s): %s", r.status_code, r.text)
    except Exception as e:
        log.warning("set_my_commands error: %s", e)


def _parse_int_arg(text: str, default: int) -> int:
    parts = text.split()
    if len(parts) < 2:
        return default
    try:
        return int(parts[1])
    except ValueError:
        return default


def _command_args(text: str) -> str:
    """Everything after the command word, trimmed."""
    parts = text.split(maxsplit=1)
    return parts[1].strip() if len(parts) > 1 else ""


def _parse_n_or_url(text: str, default: int = 1) -> str | int:
    """Return a URL string if the arg is a URL, else an int (default if absent/bad)."""
    arg = _command_args(text)
    if not arg:
        return default
    if arg.startswith("http://") or arg.startswith("https://"):
        return arg
    try:
        return int(arg.split()[0])
    except ValueError:
        return default


# --- digest access (personal tool: owner + optional extra recipients) -------
def _owner_chat_id() -> int | None:
    """The primary chat this bot serves. Accounts/entitlement were removed when the digest
    went back to being a personal tool — TELEGRAM_CHAT_ID is the owner's access, full stop
    (commands, buttons). `_extra_recipient_ids` below is the one narrow exception: extra
    recipients who get the daily push but no bot access."""
    try:
        return int(settings.telegram_chat_id)
    except (TypeError, ValueError):
        return None


async def _extra_recipient_ids() -> set[int]:
    """Extra recipients of the daily digest push. Reads the
    `accounts` collection — the accounts/entitlement SYSTEM was deleted, but these rows were
    kept deliberately (see app/db.py's note), so this re-uses them instead of introducing a
    second place to list the same people. Add/remove someone by editing their account doc's
    `status`/`comp` fields directly in Mongo — no redeploy needed. Delivery-only: they are NOT
    exempt from PAUSED_NOTICE below, so bot commands still only work for the owner."""
    from app.db import accounts
    owner = _owner_chat_id()
    return {
        a["_id"] async for a in accounts.find({"status": "active", "comp": True}, {"_id": 1})
        if a["_id"] != owner
    }


def deepread_kb(date: str | None, n_items: int) -> dict | None:
    """Inline deep-read row for a digest: one button per item labelled '🔎 N', callback
    `read:<date>:<idx>`. None if we lack a date or a count."""
    if not date or n_items <= 0:
        return None
    btns = [{"text": f"🔎 {i}", "callback_data": f"read:{date}:{i}"}
            for i in range(1, n_items + 1)]
    rows = [btns[i:i + 5] for i in range(0, len(btns), 5)]
    return {"inline_keyboard": rows}


async def deliver_daily(markdown: str, *, date: str | None = None, n_items: int = 0) -> int:
    """Deliver the daily digest to the owner + any extra recipients, each with the 🔎 deep-read
    keyboard. Returns the number of REAL confirmed sends — the pipeline's deliver-then-mark-sent
    guard depends on this being a real count (delivered==0 means nothing went out, so items must
    stay eligible), not an optimistic one."""
    owner = _owner_chat_id()
    if owner is None:
        log.warning("deliver_daily: TELEGRAM_CHAT_ID unset — nothing delivered")
        return 0
    kb = deepread_kb(date, n_items)
    delivered = 0
    if await send_long(markdown, chat_id=owner, reply_markup=kb):
        delivered += 1
    extras = await _extra_recipient_ids()
    for cid in extras:
        if await send_long(markdown, chat_id=cid, reply_markup=kb):
            delivered += 1
    log.info("deliver_daily: delivered=%d (owner + %d extra recipient(s))",
             delivered, len(extras))
    return delivered


async def _handle_deepread(chat_id: int, data: str) -> None:
    """🔎 Deep-read button: `read:<date>:<idx>` → deep-read of that item. Also accepts the old
    4-part `read:<edition>:<date>:<idx>` so buttons sent before the editions merged still work."""
    from app.digest.pipeline import deepread_digest_item
    parts = data.split(":")
    if len(parts) == 4:          # legacy: read:<edition>:<date>:<idx>
        _, _, date, idx = parts
    elif len(parts) == 3:
        _, date, idx = parts
    else:
        return
    try:
        n = int(idx)
    except ValueError:
        return
    await send("<i>Reading the article…</i>", chat_id=chat_id)
    await send_long(await deepread_digest_item(date, n, user=chat_id), chat_id=chat_id)


async def _latest_digest_date() -> str | None:
    """Date of the most-recent digest. Used by typed `/summarise N`, which carries no date."""
    from app.db import digests
    d = await digests.find_one({}, sort=[("date", -1)])
    return d["_id"] if d else None


async def _send_digest_for(chat_id: int, date: str, *, label: str) -> None:
    """Send the digest for `date` with its deep-read keyboard."""
    from app.db import digests
    doc = await digests.find_one({"_id": date})
    if doc and doc.get("markdown"):
        kb = deepread_kb(date, len(doc.get("article_ids", [])))
        await send_long(doc["markdown"], chat_id=chat_id, reply_markup=kb)
    else:
        await send(f"<i>No digest {label}.</i>", chat_id=chat_id)


async def _handle_callback(cq: dict) -> dict:
    """Handle an inline-button tap. Only the deep-read buttons remain; onboarding, account,
    preference and payment callbacks went with the product scaffolding.

    Extra recipients (see `_extra_recipient_ids`) are let through HERE — the 🔎 button rides
    along on the digest they were sent, so leaving it dead for them would look broken — but
    typed commands below stay owner-only."""
    data = cq.get("data") or ""
    msg = cq.get("message") or {}
    chat_id = (msg.get("chat") or {}).get("id")
    await log_message(chat_id, "in", data, kind="callback")
    await answer_callback_query(cq.get("id"))
    if chat_id != _owner_chat_id() and chat_id not in await _extra_recipient_ids():
        return {"ok": True}
    # Always return 200, even if a handler throws — otherwise Telegram retries the SAME
    # callback repeatedly (a handler bug once spammed "Thanks" in a loop). Log and move on.
    try:
        if data.startswith("read:"):
            await _handle_deepread(chat_id, data)
    except Exception:
        log.exception("callback handler failed for %r (chat %s)", data, chat_id)
    return {"ok": True}


# Anyone who is not the owner and not an extra recipient gets this once per command
# instead of silence — the digest had real subscribers before it went personal, and they
# deserve an explanation, not a dead bot. (Extra recipients DO receive the digest, so telling
# them it's "paused" would be false — they instead get no reply; see handle_update.)
PAUSED_NOTICE = "This digest is paused and is no longer sending. Sorry for the noise!"


async def handle_update(update: dict) -> dict:
    from app.digest.pipeline import (
        answer_question,
        deepread_digest_item,
        summarise_math,
        summarise_url,
    )

    # Inline-button taps arrive as callback_query, not message.
    cq = update.get("callback_query")
    if cq:
        return await _handle_callback(cq)

    msg = update.get("message") or update.get("channel_post") or {}
    chat = msg.get("chat") or {}
    sender_id = chat.get("id")
    if sender_id is None:
        return {"ok": True}

    text = (msg.get("text") or "").strip()
    # Log ALL inbound messages to the transcript (even non-commands), before the command filter.
    if text:
        await log_message(sender_id, "in", text,
                          kind="command" if text.startswith("/") else "text",
                          message_id=msg.get("message_id"))

    if not text.startswith("/"):
        return {"ok": True}

    if sender_id != _owner_chat_id():
        if sender_id not in await _extra_recipient_ids():
            await send(PAUSED_NOTICE, chat_id=sender_id)
        return {"ok": True}

    cmd = _strip_command(text)

    if cmd in ("/today", "/start"):
        await _send_digest_for(sender_id, local_today().isoformat(), label="yet today")
    elif cmd == "/yesterday":
        iso = (local_today() - timedelta(days=1)).isoformat()
        await _send_digest_for(sender_id, iso, label="for yesterday")
    elif cmd in ("/summarise", "/summarize"):
        n = _parse_int_arg(text, default=1)
        date = await _latest_digest_date()
        if not date:
            await send("<i>No digest available yet.</i>", chat_id=sender_id)
        else:
            await send("<i>Reading the article…</i>", chat_id=sender_id)
            result = await deepread_digest_item(date, n, user=sender_id)
            await send_long(result, chat_id=sender_id)
    elif cmd in ("/summariseurl", "/summarizeurl"):
        url = _command_args(text)
        await send("<i>Reading the article…</i>", chat_id=sender_id)
        result = await summarise_url(url, user=sender_id)
        await send_long(result, chat_id=sender_id)
    elif cmd in ("/summarisemath", "/summarizemath"):
        target = _parse_n_or_url(text, default=1)
        await send("<i>Working through the maths…</i>", chat_id=sender_id)
        result = await summarise_math(target, user=sender_id)
        await send_long(result, chat_id=sender_id)
    elif cmd == "/ask":
        question = _command_args(text)
        await send("<i>Thinking…</i>", chat_id=sender_id)
        result = await answer_question(question, user=sender_id)
        await send_long(result, chat_id=sender_id)
    elif cmd == "/help":
        await send(help_text(), chat_id=sender_id)
    else:
        await send("Unknown command. Try /help.", chat_id=sender_id)

    return {"ok": True}
