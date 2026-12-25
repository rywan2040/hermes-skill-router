"""Writeback store concurrency regressions."""

from __future__ import annotations

import multiprocessing
from contextlib import contextmanager
from pathlib import Path

from hermes_skill_router import writeback


def _admit_blocks(store_path: str, worker_id: int, start, results) -> None:
    start.wait()
    outcomes = []
    for index in range(12):
        block = f"worker-{worker_id}-block-{index}"
        outcomes.append(
            writeback.admit_block(
                "shared-session", block, [block], index, writeback.ORIGIN_NORMAL, store_path
            )
        )
    results.put(outcomes)


def test_concurrent_processes_preserve_all_writeback_blocks(tmp_path, monkeypatch):
    store_path = str(tmp_path / "cache" / "writeback-store.json")
    monkeypatch.setenv(writeback.STORE_PATH_ENV, store_path)
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    results = context.Queue()
    workers = [
        context.Process(target=_admit_blocks, args=(store_path, worker_id, start, results))
        for worker_id in range(4)
    ]

    for worker in workers:
        worker.start()
    start.set()
    outcomes = [results.get(timeout=30) for _ in workers]
    for worker in workers:
        worker.join(timeout=30)
        assert worker.exitcode == 0

    assert all(all(worker_results) for worker_results in outcomes)
    stored = writeback.stored_blocks("shared-session", writeback.ORIGIN_NORMAL, 0, store_path)
    assert {block for _, block in stored} == {
        f"worker-{worker_id}-block-{index}"
        for worker_id in range(4)
        for index in range(12)
    }


def test_store_lock_failure_skips_updates_instead_of_writing_unlocked(tmp_path, monkeypatch):
    path = str(tmp_path / "cache" / "writeback-store.json")
    monkeypatch.setenv(writeback.STORE_PATH_ENV, path)
    assert writeback.admit_block("session", "kept", ["kept"], 0, writeback.ORIGIN_NORMAL, path)
    store_file = Path(writeback.store_path(path))
    before = store_file.read_text(encoding="utf-8")

    @contextmanager
    def unavailable_lock(_cache_path):
        yield False

    monkeypatch.setattr(writeback, "_store_lock", unavailable_lock)
    assert not writeback.admit_block(
        "session", "lost", ["lost"], 1, writeback.ORIGIN_NORMAL, path
    )
    writeback.expire_window("session", path)

    assert store_file.read_text(encoding="utf-8") == before
    assert [
        block
        for _, block in writeback.stored_blocks("session", writeback.ORIGIN_NORMAL, 0, path)
    ] == ["kept"]


def test_expire_keeps_the_stripped_fallback_when_store_lock_is_unavailable(tmp_path, monkeypatch):
    path = str(tmp_path / "cache" / "writeback-store.json")
    monkeypatch.setenv(writeback.STORE_PATH_ENV, path)
    writeback.mark_stripped("session", path)

    @contextmanager
    def unavailable_lock(_cache_path):
        yield False

    monkeypatch.setattr(writeback, "_store_lock", unavailable_lock)
    writeback.expire_window("session", path)

    assert writeback.stripped_sent("session", path)
