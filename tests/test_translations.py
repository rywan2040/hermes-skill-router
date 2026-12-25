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


def test_translation_limit_counts_failed_requests(tmp_path):
    cfg = make_cfg(tmp_path, translationMaxPerTurn=1)
    rows = [(str(i), "description") for i in range(30)]
    calls = []

    def unavailable(cfg, name, description):
        calls.append(name)
        raise TimeoutError

    assert translations.warm_once(cfg, rows, unavailable) == 0
    assert calls == ["0"]
    assert translations.warm_once(cfg, rows, lambda *args: "") == 0
    disabled = make_cfg(tmp_path, translationBaseUrl="http://localhost", translationMaxPerTurn=0)
    assert not translations.trigger_warmup(disabled, rows, unavailable, background=False)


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


def test_switching_models_keeps_every_translation_after_restart(tmp_path):
    first = make_cfg(tmp_path, translationModel="model-a")
    second = make_cfg(tmp_path, translationModel="model-b")
    path = translations.cache_path(first)
    translations.remember(path, first.translation_model, "alpha", "desc", "first")
    translations.remember(path, second.translation_model, "alpha", "desc", "second")
    translations.remember(path, first.translation_model, "beta", "desc", "third")
    translations.reset_cache()
    translations.remember(path, second.translation_model, "beta", "desc", "fourth")
    translations.reset_cache()
    assert translations.lookup(first, "alpha", "desc") == "first"
    assert translations.lookup(second, "alpha", "desc") == "second"
    assert translations.lookup(first, "beta", "desc") == "third"
    assert translations.lookup(second, "beta", "desc") == "fourth"


def test_concurrent_remember_preserves_every_disk_entry(tmp_path, monkeypatch):
    import threading

    path = str(tmp_path / "translations.json")
    model = "test-model"
    first_save_started = threading.Event()
    second_save_started = threading.Event()
    release_first_save = threading.Event()
    original_save = translations._save
    save_calls = 0

    def controlled_save(save_path, entries):
        nonlocal save_calls
        save_calls += 1
        if save_calls == 1:
            first_save_started.set()
            assert release_first_save.wait(timeout=5)
        else:
            second_save_started.set()
        original_save(save_path, entries)

    monkeypatch.setattr(translations, "_save", controlled_save)
    first = threading.Thread(
        target=translations.remember,
        args=(path, model, "alpha", "Alpha description", "阿尔法"),
    )
    second = threading.Thread(
        target=translations.remember,
        args=(path, model, "beta", "Beta description", "贝塔"),
    )

    first.start()
    assert first_save_started.wait(timeout=5)
    second.start()
    second_save_started.wait(timeout=0.1)
    release_first_save.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert not first.is_alive() and not second.is_alive()
    saved = json.loads((tmp_path / "translations.json").read_text(encoding="utf-8"))
    assert set(saved["entries"]) == {
        translations.key_for(model, "alpha", "Alpha description"),
        translations.key_for(model, "beta", "Beta description"),
    }


def _remember_translation_process(path, name, entered):
    import time

    from hermes_skill_router import translations as module

    original = module._save

    def delayed_save(save_path, entries):
        entered.set()
        time.sleep(0.4)
        original(save_path, entries)

    module._save = delayed_save
    module.remember(path, "process-model", name, name, "??")


def test_concurrent_processes_merge_translation_entries(tmp_path):
    import multiprocessing

    path = str(tmp_path / "translations.json")
    context = multiprocessing.get_context("spawn")
    first_entered = context.Event()
    first = context.Process(target=_remember_translation_process, args=(path, "alpha", first_entered))
    second = context.Process(target=_remember_translation_process, args=(path, "beta", context.Event()))
    first.start()
    assert first_entered.wait(timeout=10)
    second.start()
    first.join(timeout=10)
    second.join(timeout=10)
    assert first.exitcode == 0 and second.exitcode == 0

    saved = json.loads((tmp_path / "translations.json").read_text(encoding="utf-8"))
    assert set(saved["entries"]) == {
        translations.key_for("process-model", "alpha", "alpha"),
        translations.key_for("process-model", "beta", "beta"),
    }


def test_lookup_answers_while_a_translation_save_is_in_flight(tmp_path, monkeypatch):
    import threading

    cfg = make_cfg(tmp_path)
    path = translations.cache_path(cfg)
    model = cfg.translation_model
    translations.remember(path, model, "alpha", "Alpha description", "阿尔法")
    save_started = threading.Event()
    release_save = threading.Event()
    original_save = translations._save

    def slow_save(save_path, entries):
        save_started.set()
        assert release_save.wait(timeout=5)
        original_save(save_path, entries)

    monkeypatch.setattr(translations, "_save", slow_save)
    writer = threading.Thread(
        target=translations.remember,
        args=(path, model, "beta", "Beta description", "贝塔"),
    )
    writer.start()
    assert save_started.wait(timeout=5)
    result = []
    reader = threading.Thread(
        target=lambda: result.append(translations.lookup(cfg, "alpha", "Alpha description"))
    )
    reader.start()
    reader.join(timeout=2)
    try:
        assert not reader.is_alive(), "lookup must not wait for the in-flight save"
        assert result == ["阿尔法"]
    finally:
        release_save.set()
        writer.join(timeout=5)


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
