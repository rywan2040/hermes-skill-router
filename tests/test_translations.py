"""CJK BM25 enrichment: translation cache, warmup and term-index invalidation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "tests"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from fake_endpoint import FakeEndpoint  # noqa: E402

from hermes_skill_router import bm25, library, translations
from hermes_skill_router.catalog import CatalogRows
from hermes_skill_router.config import load


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    translations.reset_cache()
    monkeypatch.setattr(library, "_MEMO", {})
    monkeypatch.setattr(library, "_TERM_MEMO", {})
    yield
    translations.reset_cache()


class CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def __call__(self, cfg, texts):
        self.calls += 1
        return [[float(len(text)), 1.0] for text in texts]


def make_cfg(tmp_path, **overrides):
    settings = {
        "cachePath": str(tmp_path / "index.json"),
        "translationCachePath": str(tmp_path / "translations.json"),
    }
    settings.update(overrides)
    return load(settings)


def test_warm_once_caches_translations_and_skips_known_rows(tmp_path):
    cfg = make_cfg(tmp_path, translationBaseUrl="http://127.0.0.1:3000")
    calls = []

    def fake(cfg, name, description):
        calls.append(name)
        return "审查代码改动" if name == "alpha" else ""

    rows = [("alpha", "Reviews code changes"), ("beta", "Builds deployment containers")]
    assert translations.warm_once(cfg, rows, fake) == 1
    assert calls == ["alpha", "beta"]
    assert translations.lookup(cfg, "alpha", "Reviews code changes") == "审查代码改动"
    data = json.loads((tmp_path / "translations.json").read_text(encoding="utf-8"))
    assert data["version"] == 1 and len(data["entries"]) == 1

    calls.clear()
    # beta failed before and is retried; alpha is served from the cache and not translated again.
    assert translations.warm_once(cfg, rows, lambda cfg, name, description: calls.append(name) or "") == 0
    assert calls == ["beta"]


def test_corrupt_translation_cache_reads_as_no_translation(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "translations.json").write_text("{not json", encoding="utf-8")
    translations.reset_cache()
    assert translations.lookup(cfg, "alpha", "Reviews code changes") == ""


def test_cjk_bigrams_rank_the_translated_document(tmp_path):
    cfg = make_cfg(tmp_path)
    rows = [("alpha", "Reviews code changes"), ("beta", "Builds deployment containers")]
    translations.remember(
        translations.cache_path(cfg), cfg.translation_model, "alpha", "Reviews code changes", "审查代码改动"
    )
    texts = library._text_rows(cfg, rows)
    assert "审查代码改动" in texts[0][1]
    index = bm25.build_term_index(texts)
    ranked = bm25.score_ranks(index, "代码审查", 10)
    assert ranked and ranked[0] == "alpha"


def test_vector_fingerprint_is_unchanged_by_translation_cache(tmp_path):
    cfg = make_cfg(tmp_path)
    rows = [("alpha", "Reviews code changes")]
    before = library.fingerprint(CatalogRows(("alpha",), ("Reviews code changes",)), cfg)
    translations.remember(
        translations.cache_path(cfg), cfg.translation_model, "alpha", "Reviews code changes", "审查代码改动"
    )
    after = library.fingerprint(CatalogRows(("alpha",), ("Reviews code changes",)), cfg)
    assert before == after, "translations enrich BM25 only; the embedding cache stays warm"


def test_warm_term_index_is_rebuilt_when_a_translation_appears(tmp_path):
    cfg = make_cfg(tmp_path)
    rows = CatalogRows(("alpha", "beta"), ("Reviews code changes", "Builds deployment containers"))
    embedder = CountingEmbedder()
    first = library.load_or_build(cfg, rows, embedder)
    assert first is not None and first.term_index is not None
    assert "代码" not in first.term_index.postings
    assert embedder.calls == 1

    translations.remember(
        translations.cache_path(cfg), cfg.translation_model, "alpha", "Reviews code changes", "审查代码改动"
    )

    second = library.load_or_build(cfg, rows, embedder)
    assert second is not None and second.term_index is not None
    assert "代码" in second.term_index.postings
    assert embedder.calls == 1, "the warm vector cache must not be rebuilt for a BM25-only change"


def test_default_translate_uses_openai_chat_shape_and_named_key(tmp_path, monkeypatch):
    fake = FakeEndpoint()
    try:
        fake.answer(body={"choices": [{"message": {"content": " 审查代码改动 "}}]})
        monkeypatch.setenv("HSR_TEST_TRANSLATE_KEY", "tr-token")
        cfg = make_cfg(
            tmp_path,
            translationBaseUrl=fake.base_url,
            translationApiKeyEnv="HSR_TEST_TRANSLATE_KEY",
            translationModel="mt-model",
        )
        rows = [("alpha", "Reviews code changes")]
        assert translations.warm_once(cfg, rows) == 1
        request = fake.requests[0]
        assert request.path == "/v1/chat/completions"
        assert request.header("Authorization") == "Bearer tr-token"
        body = request.json()
        assert body["model"] == "mt-model"
        assert "Reviews code changes" in body["messages"][0]["content"]
        assert translations.lookup(cfg, "alpha", "Reviews code changes") == "审查代码改动"
    finally:
        fake.close()
