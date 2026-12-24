"""Unit tests for the selection/ranking math — the pure functions that decide
what ships in a digest. No network, no DB. Cheap insurance against silently
shipping a bad digest (NEXT_STEPS §4)."""
from datetime import datetime, timedelta, timezone

from app.digest import pipeline as P

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _item(**kw):
    base = {"source": "Test", "llm_score": 50, "published": None}
    base.update(kw)
    return base


# --- markdown -> telegram html ----------------------------------------------
def test_md_to_tg_html_converts_bold_bullets_and_escapes():
    out = P._md_to_tg_html("* **OLMo 3** — a 12B model & a <tag>\n- second bullet")
    assert "<b>OLMo 3</b>" in out                    # **bold** -> <b>
    assert "• <b>OLMo 3</b>" in out                  # leading * bullet -> •
    assert "• second bullet" in out                  # leading - bullet -> •
    assert "&amp;" in out and "&lt;tag&gt;" in out    # HTML-escaped (parse_mode=HTML safe)
    assert "**" not in out and "<tag>" not in out     # no raw markdown / unescaped tag leaks


# --- _source_group ----------------------------------------------------------
def test_source_group_collapses_arxiv_and_medium():
    assert P._source_group("arXiv cs.AI") == "arXiv"
    assert P._source_group("arXiv cs.LG") == "arXiv"
    assert P._source_group("Medium #llm") == "Medium"
    assert P._source_group("OpenAI") == "OpenAI"
    assert P._source_group("") == ""


# --- _cap_fill (diversity cap) ----------------------------------------------
def test_cap_fill_caps_per_group():
    items = [_item(source="arXiv cs.AI", _id=i) for i in range(5)]
    chosen, leftover, counts = P._cap_fill(items, n=10, cap=3)
    assert len(chosen) == 3          # all collapse to one "arXiv" group, capped at 3
    assert len(leftover) == 2
    assert counts == {"arXiv": 3}


def test_cap_fill_distinct_sources_all_chosen():
    items = [_item(source=f"Src{i}") for i in range(5)]
    chosen, leftover, _ = P._cap_fill(items, n=10, cap=3)
    assert len(chosen) == 5 and leftover == []


def test_cap_fill_respects_n_limit():
    items = [_item(source=f"Src{i}") for i in range(5)]
    chosen, leftover, _ = P._cap_fill(items, n=3, cap=3)
    assert len(chosen) == 3 and len(leftover) == 2


def test_cap_fill_seeds_counts():
    items = [_item(source="OpenAI") for _ in range(3)]
    chosen, leftover, _ = P._cap_fill(items, n=10, cap=3, counts={"OpenAI": 3})
    assert chosen == [] and len(leftover) == 3   # group budget already exhausted


def test_cap_fill_cap_zero_disables():
    items = [_item(source="arXiv cs.AI") for _ in range(8)]
    chosen, leftover, _ = P._cap_fill(items, n=10, cap=0)
    assert len(chosen) == 8 and leftover == []


# --- _rank_score (additive: relevance + source weight + recency) ------------
def test_rank_score_unweighted_no_recency(monkeypatch):
    monkeypatch.setattr(P.settings, "source_weights", [])
    it = _item(llm_score=70, source="Nobody", published=None)
    assert P._rank_score(it, NOW) == 70


def test_rank_score_adds_source_weight(monkeypatch):
    monkeypatch.setattr(P.settings, "source_weights", [{"match": ["Lab"], "weight": 10}])
    it = _item(llm_score=70, source="Cool Lab", published=None)
    assert P._rank_score(it, NOW) == 80


def test_rank_score_adds_recency_boost(monkeypatch):
    monkeypatch.setattr(P.settings, "source_weights", [])
    monkeypatch.setattr(P.settings, "recency_boost_max", 5)
    monkeypatch.setattr(P.settings, "lookback_hours", 72)
    fresh = _item(llm_score=70, published=NOW)           # age 0 -> full boost
    assert P._rank_score(fresh, NOW) == 75
    half = _item(llm_score=70, published=NOW - timedelta(hours=36))  # halfway -> ~2.5
    assert abs(P._rank_score(half, NOW) - 72.5) < 1e-6


# --- _dedupe_clusters (collapse same-story to best representative) -----------
def test_dedupe_clusters_keeps_best_and_inherits_score(monkeypatch):
    monkeypatch.setattr(P.settings, "source_weights", [])
    items = [
        _item(llm_score=90, rank_score=90, source="A"),   # 0: highest rank_score -> rep
        _item(llm_score=50, rank_score=50, source="B"),   # 1: untouched
        _item(llm_score=95, rank_score=80, source="C"),   # 2: best quality, dropped
    ]
    kept, dropped = P._dedupe_clusters(items, [[0, 2]], NOW)
    assert dropped == 1
    assert len(kept) == 2
    rep = items[0]
    assert rep["llm_score"] == 95                          # survivor inherits best quality
    assert items[2] not in kept                            # weaker representative dropped


def test_dedupe_clusters_ignores_singletons():
    items = [_item(llm_score=80, rank_score=80), _item(llm_score=70, rank_score=70)]
    kept, dropped = P._dedupe_clusters(items, [[0]], NOW)
    assert dropped == 0 and len(kept) == 2


# --- merged source list ------------------------------------------------------
def test_load_sources_merges_both_files_and_dedupes_by_name():
    """One digest, two source files. The labs appear in BOTH, so a shared name must be
    fetched once — a duplicate entry would double-fetch that feed every run."""
    cfg = P._load_sources()
    names = [e["name"] for e in cfg["rss"]] + [e["name"] for e in cfg["scrape"]]
    assert len(names) == len(set(names)), "duplicate source names across the merged files"
    # sources.yaml contributes arXiv/HN; sources_business.yaml contributes the trade press.
    assert cfg["hn"] is True
    assert "cs.AI" in cfg["arxiv"]
    assert any("TechCrunch" in n for n in names)
    assert any("Anthropic" in n for n in names)


# --- brief validation (ported from the business edition) ---------------------
def test_voice_violations_flags_banned_phrasing_and_second_person():
    issues = P._voice_violations("You should consider how this game-changer works. " + "x " * 70)
    assert "second-person" in issues
    assert "phrase:you should" in issues
    assert "phrase:game-changer" in issues


def test_voice_violations_clean_brief_passes():
    text = " ".join(["word"] * 75)
    assert P._voice_violations(text) == []


def test_grounding_flags_numbers_absent_from_source():
    src = "a" * 200 + " the model reached 12 percent on the benchmark"
    assert "number:47" in P._grounding_issues("It hit 47 percent.", src)


def test_grounding_skips_when_source_too_thin_to_verify():
    """Better to let a brief through than to flag every specific against a stub of text."""
    assert P._grounding_issues("It hit 47 percent.", "short") == []
