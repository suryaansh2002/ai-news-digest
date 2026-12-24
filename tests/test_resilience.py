"""Unit tests for _chat's free-provider fallback (NVIDIA -> OpenRouter -> Gemini).
Hermetic: _call_provider/_provider_calls_today/_record_provider_call/_record_usage
are all monkeypatched, so no network or real Mongo is ever touched."""
from types import SimpleNamespace

import pytest

from app.digest import pipeline as P


def _resp(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=None,
    )


def _provider_name(base_url: str) -> str:
    for name, url, *_ in P._PROVIDERS:
        if url == base_url:
            return name
    raise AssertionError(f"unknown base_url {base_url}")


@pytest.fixture(autouse=True)
def _fake_keys_and_db(monkeypatch):
    # Every provider "configured" by default; individual tests clear one if needed.
    monkeypatch.setattr(P.settings, "nvidia_api_key", "k", raising=False)
    monkeypatch.setattr(P.settings, "openrouter_api_key", "k", raising=False)
    monkeypatch.setattr(P.settings, "gemini_api_key", "k", raising=False)
    monkeypatch.setattr(P, "_provider_calls_today", _AsyncFn(lambda name: 0))
    monkeypatch.setattr(P, "_record_provider_call", _AsyncFn(lambda name: None))
    monkeypatch.setattr(P, "_record_usage", _AsyncFn(lambda *a, **k: None))


class _AsyncFn:
    """Wraps a plain callable so it can stand in for an `async def`."""
    def __init__(self, fn):
        self.fn = fn

    async def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


async def test_falls_through_to_next_provider_on_failure(monkeypatch):
    calls = []

    async def fake_call(base_url, api_key, model, extra_body, timeout, messages, call_kwargs):
        name = _provider_name(base_url)
        calls.append(name)
        if name == "nvidia":
            raise RuntimeError("connection reset")
        return _resp("hello from " + name)

    monkeypatch.setattr(P, "_call_provider", fake_call)
    out = await P._chat([{"role": "user", "content": "hi"}], task="t")
    assert out == "hello from openrouter"
    assert calls == ["nvidia", "openrouter"]   # no retry on nvidia, moved on at once


async def test_all_providers_fail_raises(monkeypatch):
    async def fake_call(base_url, api_key, model, extra_body, timeout, messages, call_kwargs):
        raise RuntimeError(f"down: {_provider_name(base_url)}")

    monkeypatch.setattr(P, "_call_provider", fake_call)
    with pytest.raises(RuntimeError, match="all LLM providers failed"):
        await P._chat([{"role": "user", "content": "hi"}], task="t")


async def test_skips_provider_over_daily_cap(monkeypatch):
    calls = []

    async def fake_call(base_url, api_key, model, extra_body, timeout, messages, call_kwargs):
        name = _provider_name(base_url)
        calls.append(name)
        if name == "nvidia":
            raise RuntimeError("down")
        return _resp("ok from " + name)

    monkeypatch.setattr(P, "_call_provider", fake_call)
    # openrouter's cap is 5 (see _PROVIDERS) — report it already at the cap.
    monkeypatch.setattr(P, "_provider_calls_today", _AsyncFn(lambda name: 5 if name == "openrouter" else 0))
    out = await P._chat([{"role": "user", "content": "hi"}], task="t")
    assert out == "ok from gemini"
    assert calls == ["nvidia", "gemini"]   # openrouter skipped without being called


async def test_no_configured_providers_raises(monkeypatch):
    for attr in ("nvidia_api_key", "openrouter_api_key", "gemini_api_key"):
        monkeypatch.setattr(P.settings, attr, None, raising=False)
    with pytest.raises(RuntimeError, match="all LLM providers failed"):
        await P._chat([{"role": "user", "content": "hi"}], task="t")


async def test_empty_response_treated_as_failure(monkeypatch):
    calls = []

    async def fake_call(base_url, api_key, model, extra_body, timeout, messages, call_kwargs):
        name = _provider_name(base_url)
        calls.append(name)
        if name == "nvidia":
            return _resp("")   # e.g. thinking ate the whole budget
        return _resp("ok from " + name)

    monkeypatch.setattr(P, "_call_provider", fake_call)
    out = await P._chat([{"role": "user", "content": "hi"}], task="t")
    assert out == "ok from openrouter"


async def test_json_mode_rejection_retries_same_provider_once(monkeypatch):
    attempts = []

    async def fake_call(base_url, api_key, model, extra_body, timeout, messages, call_kwargs):
        name = _provider_name(base_url)
        attempts.append((name, "response_format" in call_kwargs))
        if name == "nvidia" and "response_format" in call_kwargs:
            raise RuntimeError("json_validate_failed")
        return _resp('{"ok": true}')

    monkeypatch.setattr(P, "_call_provider", fake_call)
    out = await P._chat(
        [{"role": "user", "content": "hi"}], task="t",
        response_format={"type": "json_object"},
    )
    assert out == '{"ok": true}'
    # Same provider (nvidia) tried twice: once with response_format, once without.
    assert attempts == [("nvidia", True), ("nvidia", False)]
