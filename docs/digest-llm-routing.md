# Digest LLM routing — free multi-provider fallback

How the digest (`app/digest/`) talks to LLMs since **2026-10-28**, when the Groq key stopped working.
Every digest LLM call goes through one function, `_chat()` in
[app/digest/pipeline.py](../app/digest/pipeline.py), which tries three free providers in order and
returns the first usable answer.

## What goes through it

Everything the digest asks a model to do: scoring (`rank`), dedup clustering, summarising, the brief repair
pass, `/ask`, deep-read and `/summarisemath`. Nothing in the digest calls an LLM SDK directly. If you add a
new LLM call, use `_chat()`.

## The providers

All three speak the OpenAI `/chat/completions` protocol and are called with the `openai` package
(`AsyncOpenAI`, `max_retries=0`).

| # | Name | Base URL | Model | Key (`Settings` field) | Timeout | Daily cap (this project) |
|---|---|---|---|---|---|---|
| 1 | `nvidia` | `https://integrate.api.nvidia.com/v1` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `nvidia_api_key` | 75 s | none |
| 2 | `openrouter` | `https://openrouter.ai/api/v1` | `nvidia/nemotron-3.5-super-vl:free` | `openrouter_api_key` | 120 s | 5 |
| 3 | `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-3.5-flash-lite` | `gemini_api_key` | 90 s | 400 |

The list is `_PROVIDERS` in `pipeline.py`. Order is priority order. NVIDIA and OpenRouter serve the same
underlying model, so failing over between them doesn't change the answers. Gemini is a different model, which
is why it goes last.

Each entry also carries an `extra_body` that switches off "thinking" (`enable_thinking: false` for NVIDIA,
`reasoning.enabled: false` for OpenRouter). Without it a reasoning model can spend its whole output budget
thinking and return an empty answer.

## How a call flows

```
_chat(messages, task=..., response_format=...)
  for each provider in order:
    ├─ no API key set?            -> skip silently
    ├─ daily cap reached?         -> skip (logged at INFO)
    ├─ count this attempt in provider_usage        (BEFORE the call)
    ├─ call it under asyncio.wait_for(timeout)
    │    ├─ error / timeout       -> next provider immediately
    │    ├─ error mentions "json" and we asked for JSON mode
    │    │     -> ONE retry on the same provider without response_format
    │    └─ empty content         -> treated as failure, next provider
    └─ success: log usage, strip <think> blocks, extract JSON if JSON mode, return
  all providers exhausted -> RuntimeError("all LLM providers failed for <task>: ...")
```

### Design rules (the reasons, so nobody "fixes" them)

- **Never retry the same provider.** A provider's failures cluster: we measured 35-55% failure
  on the next call after a first failure. Any error, including a timeout, goes straight to the next provider.
- **The one exception is the JSON-mode retry.** Some providers reject the *whole* response when the model
  runs out of budget mid-object (Groq used to do this). If the error text mentions `json` and JSON mode was
  requested, the same provider gets one more try without `response_format`; the text is then run through
  `_extract_json`, which pulls the object out of a code fence or surrounding prose. That retry is not counted
  against the daily cap.
- **A hard wall-clock timeout, not just an SDK timeout.** OpenRouter sends keep-alive whitespace that defeats
  SDK timeouts (a call once ran 246 s), so each call is wrapped in `asyncio.wait_for`.
- **An empty completion is a failure.** It usually means thinking ate the budget. It does not return `""`.
- **The attempt is counted before it's made**, so a failing call still costs quota. That matches how the
  providers meter it.

## Daily caps

NVIDIA has no daily cap. OpenRouter allows 50 calls a day and Gemini 500; the `daily_cap` column above (5 and
400) stays under that on purpose.

Counting lives in the `provider_usage` collection, one document per provider per day:

```
_id: "openrouter:2026-12-03"   count: 3
```

- The day boundary is **UTC midnight** for both providers. Gemini's real reset is midnight Pacific, so
  there's a few hours of slop. Not worth modelling for a 5-400 call budget.
- The counter lives in this project's database (`ai_digest` in prod, `ai_digest_dev` locally), so it doesn't see
  calls another project makes with the same keys. Lower the caps if you share them.
- When a capped provider hits its cap it is skipped, and the next one is tried. If every configured provider
  is capped or failing, `_chat` raises.

## Usage logging

Each successful call writes a document to `llm_usage` with the task name, token counts and:

- `model` = `"<provider>/<model>"`, e.g. `nvidia/nemotron-3.5-super-vl-120b-a12b`, so a day's spend can be
  attributed per provider. (A model id that already starts with the provider name isn't prefixed twice.)
- `est_cost_usd` = `0.0`. There's no per-call pricing any more because every provider is on a free tier.
- `user` = the chat id for interactive commands (`/ask` etc.), `None` for system tasks.

Failed attempts are not written to `llm_usage`; they only increment `provider_usage`.

## What happens when everything fails

`_chat` raises `RuntimeError`. The existing pipeline guards turn that into a visible failure instead of a
silently bad digest:

- `rank()` retries empty batches and raises `PipelineAbort` when scoring coverage drops below 50%.
- `summarize` aborts if it produces zero briefs.
- A `PipelineAbort` posts a **plain-text** alert to the admin chat and the run ends as `aborted`. Nothing is
  delivered and nothing is marked `sent`, so the items stay eligible for the next run.

## Configuration

| Where | What |
|---|---|
| `.env` (local) | `NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` (see `.env.example`) |
| Render dashboard | the same three keys. They're declared in `render.yaml` as `sync:false`, so the values are set by hand |
| `app/config.py` | the three fields are optional. The app starts without them; `_chat` simply has fewer providers to try |
| Key values | live in `.env.shared-llm` (not in this repo). Never paste them into a prompt or commit them |

To run with fewer providers, leave a key unset. To change a model, timeout or cap, edit `_PROVIDERS`. It is
code, not `config.yaml`. To add a provider, append a tuple (name, base URL, `Settings` attr for the key, model,
`extra_body`, timeout, daily cap or `None`) and add the matching `Settings` field.

## Leftovers worth knowing about

- **The `model=` argument to `_chat()` is ignored.** `/ask` and `/summarisemath` still pass
  `_reasoning_model()`, but each provider has one fixed model, so there's no bigger/smaller choice to make.
  It's left in place to avoid touching both call sites for no behaviour change.
- **Output quality depends on a smaller model than the old Groq setup.** Briefs, scoring spread and the word
  band (60-100 words, `_voice_violations`) were tuned against the earlier models. Check a preview run after
  any provider or model change.

## Testing

`tests/test_resilience.py` covers fallback order, the cap logic, the JSON retry and the all-failed case with
`_call_provider` mocked, so no key or network is needed:

```
.venv/bin/python -m pytest tests/test_resilience.py
```

To exercise real providers, use a preview run (`run_pipeline(preview=True)`) against the dev DB. It sends only
to the admin chat and makes no digest or article writes. It does still consume provider quota and logs to
`llm_usage`.

To see which provider served a day's calls, group `llm_usage` by `model` for that date. To see how close
today is to the caps, read `provider_usage` for `<name>:<UTC date>`.
