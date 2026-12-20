"""Windows adapter regression tests: locks, path shapes, cleanup, state.db and timeouts."""

from __future__ import annotations

import importlib.util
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
        assert (wb.store_path(cache_path), anonymous) not in wb._STRIPPED_FALLBACK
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

    monkeypatch.setenv("HERMES_HOME", str(base))
    monkeypatch.setenv("HERMES_PROFILE", "p1")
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
