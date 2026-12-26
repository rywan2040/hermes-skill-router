"""Windows adapter regression tests: locks, path shapes, cleanup, state.db and timeouts."""

from __future__ import annotations

import importlib.util
import errno
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "tests"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from hermes_skill_router import _filelock  # noqa: E402
from hermes_skill_router import associations as associations_module  # noqa: E402
from hermes_skill_router import config as config_module  # noqa: E402
from hermes_skill_router import loader_records  # noqa: E402
from hermes_skill_router import search as search_module  # noqa: E402
from hermes_skill_router import setup_check  # noqa: E402
from hermes_skill_router import writeback  # noqa: E402
from hermes_skill_router.associations import (  # noqa: E402
    CatalogSkill,
    _Resolver,
    _read_file_pending,
    default_state_db_path,
)


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location(
        "hermes_skill_router_plugin_windows_test",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# File locks


def test_file_lock_is_exclusive_across_handles_and_releases(tmp_path):
    path = tmp_path / "state.lock"
    first = open(path, "a+b")
    second = open(path, "a+b")
    try:
        assert _filelock.try_lock(first) is True
        assert _filelock.try_lock(second) is False, "a second handle must not take the lock"
        _filelock.unlock(first)
        assert _filelock.try_lock(second) is True, "the lock must be reusable after release"
        _filelock.unlock(second)
    finally:
        first.close()
        second.close()


def test_file_lock_contends_across_threads(tmp_path):
    path = tmp_path / "thread.lock"
    holder = open(path, "a+b")
    assert _filelock.try_lock(holder)
    results = []

    def contender():
        handle = open(path, "a+b")
        try:
            results.append(_filelock.try_lock(handle))
        finally:
            handle.close()

    try:
        thread = threading.Thread(target=contender)
        thread.start()
        thread.join(5.0)
        assert results == [False]
    finally:
        _filelock.unlock(holder)
        holder.close()


def test_state_lock_takes_a_cross_process_lock_and_creates_no_file(tmp_path):
    directory = tmp_path / "not-created"
    path = str(directory / "config-switches.json")
    with config_module._state_lock(path, create_dir=False) as held:
        assert held is True, "a non-creating lock must still serialize on this platform"
        assert not directory.exists(), "taking the lock must not create the directory or a file"
    assert not directory.exists()


def test_store_lock_writes_a_nul_lock_byte_and_takes_the_lock(tmp_path):
    if os.name != "nt":
        pytest.skip("windows byte-lock path")
    cache_path = str(tmp_path / "index.json")
    with writeback._store_lock(cache_path) as locked:
        assert locked
    lock_file = tmp_path / "writeback-store.json.lock"
    assert lock_file.read_bytes() == b"\0"


def test_store_lock_gives_up_on_a_hard_lock_error(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("windows byte-lock path")
    import msvcrt

    calls = []

    def broken_locking(fd, mode, nbytes):
        calls.append(mode)
        raise OSError(errno.EBADF, "bad file descriptor")

    monkeypatch.setattr(msvcrt, "locking", broken_locking)
    cache_path = str(tmp_path / "index.json")
    started = time.monotonic()
    with writeback._store_lock(cache_path) as locked:
        assert not locked
    assert time.monotonic() - started < 1.0, "a hard lock error must not spin"
    assert calls == [msvcrt.LK_NBLCK]
    assert not writeback.admit_block(
        "s", "block text", ["block text"], 0, writeback.ORIGIN_NORMAL, cache_path
    )
    assert not (tmp_path / writeback.STORE_FILENAME).exists()


def test_store_lock_wait_is_bounded(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("windows byte-lock path")
    import msvcrt

    monkeypatch.setattr(writeback, "STORE_LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(writeback, "STORE_LOCK_POLL_S", 0.01)
    attempts = []

    def busy_locking(fd, mode, nbytes):
        attempts.append(mode)
        raise OSError(errno.EACCES, "locked")

    monkeypatch.setattr(msvcrt, "locking", busy_locking)
    started = time.monotonic()
    cache_path = str(tmp_path / "index.json")
    with writeback._store_lock(cache_path) as locked:
        assert not locked
    assert time.monotonic() - started < 2.0, "the lock wait must be bounded"
    assert len(attempts) >= 2, "contention is retried before giving up"
    assert not writeback.admit_block(
        "s", "block text", ["block text"], 0, writeback.ORIGIN_NORMAL, cache_path
    )
    assert not (tmp_path / writeback.STORE_FILENAME).exists()


def test_store_replace_retries_a_windows_sharing_violation(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("windows sharing-violation path")
    target = tmp_path / "store.json"
    tmp = tmp_path / "store.tmp"
    target.write_text("old", encoding="utf-8")
    tmp.write_text("new", encoding="utf-8")
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append((src, dst))
        if len(calls) == 1:
            raise PermissionError(13, "sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(writeback.os, "replace", flaky_replace)
    writeback._replace_store(str(tmp), str(target))
    assert len(calls) == 2
    assert target.read_text(encoding="utf-8") == "new"


def test_store_read_failure_never_replaces_existing_windows(tmp_path, monkeypatch):
    cache = str(tmp_path / "index.json")
    target = Path(writeback.store_path(cache))
    writeback.mark_stripped("first", cache)
    writeback.mark_stripped("second", cache)
    before = target.read_bytes()
    real_open = open

    def deny_read(file, *args, **kwargs):
        if str(file) == str(target):
            raise PermissionError("sharing violation")
        return real_open(file, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", deny_read)
        patch.setattr(writeback, "REPLACE_RETRY_S", 0)
        assert not writeback.admit_block("new", "row", [], 1, writeback.ORIGIN_NORMAL, cache)
        writeback.mark_stripped("new", cache)
    assert target.read_bytes() == before
    assert writeback.admit_block("new", "row", [], 1, writeback.ORIGIN_NORMAL, cache)
    assert set(writeback._read_store(cache)["windows"]) == {"first", "second", "new"}


def test_store_read_retries_a_windows_sharing_violation(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("windows sharing-violation path")
    target = tmp_path / "writeback-store.json"
    target.write_text(
        json.dumps({"windows": {"s": {"generation": 0, "blocks": [], "stripped": True}}}),
        encoding="utf-8",
    )
    real_open = open
    failed = []

    def flaky_open(file, *args, **kwargs):
        if str(file) == str(target) and not failed:
            failed.append(True)
            raise PermissionError(13, "sharing violation")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", flaky_open)
    store = writeback._read_store(str(tmp_path / "index.json"))
    assert failed == [True]
    assert "s" in store["windows"]


# ---------------------------------------------------------------------------
# Path shapes


@pytest.mark.parametrize(
    "path",
    [
        os.path.join("skills", "alpha", "SKILL.md"),
        "skills/alpha/SKILL.md",
        os.path.join("skills", "alpha", "references", "rules.md"),
        "skills/alpha/references/rules.md",
    ],
)
def test_read_file_recognition_accepts_both_separators(path):
    kind = _read_file_pending({"path": path})["kind"]
    expected = "read_reference" if "references" in path.replace("\\", "/") else "read_file"
    assert kind == expected


def test_read_file_recognition_is_case_insensitive_for_windows_paths(tmp_path):
    assert _read_file_pending({"path": "Skills/Alpha/skill.MD"})["kind"] == "read_file"
    assert _read_file_pending({"path": "Skills/Alpha/References/RULES.md"})["kind"] == "read_reference"
    assert _read_file_pending({"path": "skills/alpha/notes.md"}) is None


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive file names")
@pytest.mark.parametrize("suffix", ["skill.MD", "REFERENCES/Notes.md"])
def test_loaded_skill_uses_catalog_spelling_for_windows_paths(tmp_path, suffix):
    root = tmp_path / "Skills" / "Code-Review"
    paths = {"Code-Review": str(root / "SKILL.md")}
    path = (root / suffix).as_posix().lower()
    calls = [{"id": "read", "name": "read_file", "arguments": {"path": path.upper()}}]
    results = {"read": {"content": "skill body"}}
    assert loader_records.path_candidates(calls, paths) == ["Code-Review"]
    assert loader_records.loaded_skills(
        calls, results, paths, paths, {"read_file": "path"}
    ) == ["Code-Review"]


def test_resolver_matches_reference_and_read_paths_with_either_separator(tmp_path):
    skill_file = os.path.join(str(tmp_path), "skills", "code-review", "SKILL.md")
    catalog = [CatalogSkill(name="code-review", path=skill_file)]
    store = associations_module.open_store(str(tmp_path / "assoc.db"))
    try:
        resolver = _Resolver(store, catalog)
        forward = str(tmp_path).replace("\\", "/") + "/skills/code-review/SKILL.md"
        reference = str(tmp_path).replace("\\", "/") + "/skills/code-review/references/rules.md"
        assert resolver.by_read_path(forward) == ("code-review", skill_file)
        assert resolver.by_reference_path(reference) == ("code-review", skill_file)
        back_reference = os.path.join(str(tmp_path), "skills", "code-review", "references", "rules.md")
        assert resolver.by_reference_path(back_reference) == ("code-review", skill_file)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Anonymous caller cleanup


@pytest.mark.parametrize("event", ["compaction", "anonymous-end"])
def test_cleanup_preserves_switch_warning_state(event):
    plugin = _load_plugin_module()
    plugin.load({"showSuggestions": False})
    path = Path(os.environ["HERMES_SKILL_ROUTER_SWITCHES_PATH"])
    before = path.read_bytes()
    if event == "compaction":
        plugin.on_post_compaction(session_id="session")
    else:
        plugin.on_session_end(task_id="anonymous")
    assert path.read_bytes() == before


def test_duplicate_compaction_ids_advance_generation_once(tmp_path):
    plugin = _load_plugin_module()
    wb = sys.modules[plugin.__name__ + ".hermes_skill_router.writeback"]
    path = str(tmp_path / "index.json")
    wb.mark_stripped("duplicate", path)
    before = wb.generation("duplicate", path)
    plugin.on_post_compaction(session_id="duplicate", old_session_id="duplicate", cache_path=path)
    assert wb.generation("duplicate", path) == before + 1


@pytest.mark.skipif(os.name != "nt", reason="Windows casing")
def test_store_aliases_advance_generation_once(tmp_path, monkeypatch):
    monkeypatch.delenv(writeback.STORE_PATH_ENV)
    path = str(tmp_path / "Case" / "index.json")
    writeback.mark_stripped("case", path)
    before = writeback.generation("case", path)
    writeback.expire_window("case", path.upper())
    assert writeback.generation("case", path) == before + 1


def test_session_end_cleans_anonymous_writeback_window_and_keeps_named(tmp_path):
    plugin = _load_plugin_module()
    prefix = plugin.__name__ + "."
    wb = sys.modules[prefix + "hermes_skill_router.writeback"]
    sm = sys.modules[prefix + "hermes_skill_router.search"]
    cache_path = str(tmp_path / "index.json")
    anonymous = "task-anon-1"
    named = "session-named-1"
    wb._WRITTEN_PATHS.pop(anonymous, None)
    wb._WRITTEN_PATHS.pop(named, None)
    try:
        wb.mark_stripped(anonymous, cache_path)
        sm.remember_dump("", task_id=anonymous)
        sm.remember_partition("", object(), task_id=anonymous)  # type: ignore[arg-type]

        wb.mark_stripped(named, cache_path)
        sm.remember_dump(named)

        plugin.on_session_end(session_id="", task_id=anonymous)
        assert anonymous not in wb._WRITTEN_PATHS
        assert (wb._store_key(cache_path), anonymous) not in wb._STRIPPED_FALLBACK
        assert anonymous not in wb._read_store(cache_path).get("windows", {})
        assert not sm.dumped("", task_id=anonymous)
        assert sm._PARTITIONS.get(anonymous) is None

        assert named in wb._read_store(cache_path).get("windows", {})
        assert named in wb._WRITTEN_PATHS
        assert sm.dumped(named)
    finally:
        wb.forget_session_ids(anonymous, cache_path)
        wb.forget_session_ids(named, cache_path)
        sm.forget_session(named)
        sm.expire_dump(named)


# ---------------------------------------------------------------------------
# state.db resolution


def test_state_db_path_keeps_explicit_home_meaning(tmp_path):
    home = tmp_path / "someone"
    assert Path(default_state_db_path(str(home))) == home / ".hermes" / "state.db"


def test_state_db_path_prefers_explicit_env_and_resolves_hermes_home(tmp_path, monkeypatch):
    for name in ("HERMES_STATE_DB", "HERMES_HOME", "HERMES_PROFILE"):
        monkeypatch.delenv(name, raising=False)

    explicit = tmp_path / "explicit.db"
    monkeypatch.setenv("HERMES_STATE_DB", str(explicit))
    assert default_state_db_path() == str(explicit)

    monkeypatch.delenv("HERMES_STATE_DB")
    base = tmp_path / "HermesHome"
    base.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(base))
    # No state.db at the base and no profiles: the base candidate is the answer.
    assert Path(default_state_db_path()) == base / "state.db"

    (base / "state.db").write_bytes(b"")
    assert Path(default_state_db_path()) == base / "state.db"

    profile_dir = base / "profiles" / "p1"
    profile_dir.mkdir(parents=True)
    (profile_dir / "state.db").write_bytes(b"")
    monkeypatch.setenv("HERMES_HOME", str(profile_dir))
    assert Path(default_state_db_path()) == profile_dir / "state.db"
    monkeypatch.setenv("HERMES_PROFILE", "p1")
    assert Path(default_state_db_path()) == profile_dir / "state.db"

    monkeypatch.setenv("HERMES_HOME", str(base))
    assert Path(default_state_db_path()) == profile_dir / "state.db"


# ---------------------------------------------------------------------------
# Probe budget


def test_probe_timeout_rounds_down_with_margin(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(setup_check, "monotonic", lambda: now[0])
    assert setup_check._probe_timeout(5.0, None) == 5.0
    assert setup_check._probe_timeout(5.0, 100.001) is None
    now[0] = 100.0
    capped = setup_check._probe_timeout(5.0, 100.0625)
    assert capped is not None
    assert capped == 0.057, "remaining time is floored to whole milliseconds after the margin"
    assert capped <= 100.0625 - 100.0 - 0.005
