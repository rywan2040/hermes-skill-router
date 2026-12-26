"""Curator branch with plugin watermark and two-surface delta narrowing (module M4, contract C4).

The curator fork carries the full catalog in its system prompt and its own
upstream candidate list in the user message. ``default_curation`` (the
default) returns the payload unmodified: no strip, no route, no record, no
``suggestions.json`` write. ``delta_curation`` narrows two sets over one delta
predicate (activity newer than the plugin watermark, pinned excluded):

- the system catalog block narrows to the delta set intersected with the
  catalog partition (bundled and disabled rows may appear there; visibility
  only widens, and the prompt's hard rule refuses touching them);
- the upstream candidate list in the user message narrows to delta
  intersected with upstream eligibility (agent-created, not bundled, not
  disabled) in the upstream row format.

The eligibility intersection reads the already-rendered upstream rows of the
user message verbatim and filters them by delta name: bundled and disabled
rows never appear there because upstream already excluded them
(agent/curator.py ``_render_candidate_list``), so the plugin never rebuilds
the eligibility rule. Any failure or empty set fails open byte-identical.

The delta predicate never uses the current run's just-saved ``last_run_at``
(agent/curator.py saves state before the LLM pass) as its boundary: the
plugin keeps its own watermark file. Lifecycle: first sight fails open AND
seeds the watermark with the current ``last_run_at``; a non-empty,
non-dry delta answer advances the watermark to the current ``last_run_at``
and caches the answer so later middleware calls in the same run repeat it;
dry runs fail open and never write; prune-only runs (which bump
``last_run_at`` without a fork) leave the watermark stale, which only
widens the next candidate set. The plugin never writes ``.curator_state``
or ``.usage.json``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

from .catalog import strip_catalog
from .config import _state_lock
from .writeback import _newest_user_text

logger = logging.getLogger("hermes_skill_router.curator")

WATERMARK_FILENAME = "curator-watermark.json"

#: Environment overrides (tests point them at temporary files).
WATERMARK_PATH_ENV = "HERMES_SKILL_ROUTER_CURATOR_WATERMARK"
HERMES_HOME_ENV = "HERMES_HOME"

#: The dry-run banner (agent/curator.py CURATOR_DRY_RUN_BANNER): a dry fork
#: prompt is prefixed with it and never mutates the library, so the plugin
#: fails open and never advances or seeds.
DRY_RUN_MARKER = "DRY-RUN — REPORT ONLY"

#: The upstream candidate-list header (agent/curator.py _render_candidate_list).
CANDIDATE_HEADER_PREFIX = "Agent-created skills ("
EMPTY_CANDIDATES_TEXT = "No agent-created skills to review."

#: One upstream candidate row: "- name  provenance=...  state=...  ...".
_CANDIDATE_ROW_PATTERN = re.compile(r"^- (?P<name>\S+)\s+provenance=")

CURATOR_BLOCK_HEADER = (
    "Skills changed since the last curation. This is the candidate set "
    "for this review; run skills_list for the full catalog."
)


def hermes_home() -> str:
    """Return the Hermes home directory from the environment or the host.

    ``HERMES_HOME`` wins so isolated runs (and tests) point the plugin at a
    scratch home; otherwise the live workspace resolver answers when
    importable, else the platform default.
    """
    override = os.environ.get(HERMES_HOME_ENV) or ""
    if override.strip():
        return os.path.expanduser(override.strip())
    try:
        from hermes_constants import get_hermes_home  # type: ignore

        return str(get_hermes_home())
    except Exception:
        return os.path.expanduser("~/.hermes")


def skills_dir(home: Optional[str] = None) -> str:
    return os.path.join(home or hermes_home(), "skills")


def watermark_path(cache_path: Any) -> Optional[str]:
    """Return the plugin watermark path for *cache_path* (beside the index cache)."""
    override = os.environ.get(WATERMARK_PATH_ENV) or ""
    if override.strip():
        return os.path.expanduser(override.strip())
    if not cache_path or not isinstance(cache_path, str) or not cache_path.strip():
        return None
    directory = os.path.dirname(os.path.abspath(os.path.expanduser(cache_path.strip())))
    return os.path.join(directory, WATERMARK_FILENAME)


def read_watermark(cache_path: Any) -> Optional[Dict[str, Any]]:
    """Return the watermark record, or ``None`` when absent or unreadable."""
    path = watermark_path(cache_path)
    if path is None:
        return None
    try:
        return _load_watermark(path)
    except (OSError, ValueError):
        return None


def _load_watermark(path: str) -> Optional[Dict[str, Any]]:
    """Only a missing file permits the caller to initialize the watermark."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or parse_time(data.get("watermark")) is None:
        return None
    return data


def store_watermark(cache_path: Any, record: Mapping[str, Any]) -> bool:
    """Persist *record* beside the cache. Returns ``False`` on any failure.

    The write goes through a unique temporary file in the target directory and one
    ``os.replace``, so two concurrent curator runs never share a temporary name and a
    reader never sees a half-written record.
    """
    path = watermark_path(cache_path)
    if path is None:
        return False
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory or "."
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, sort_keys=True)
            os.replace(tmp, path)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
        return True
    except OSError:
        logger.debug("hermes-skill-router curator: watermark write failed", exc_info=True)
        return False


def parse_time(value: Any) -> Optional[datetime]:
    """Return an aware datetime for an ISO timestamp, else ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def last_run_at(skills_dir_path: str) -> Optional[str]:
    """Return the ``last_run_at`` string from ``.curator_state``, else ``None``."""
    try:
        with open(os.path.join(skills_dir_path, ".curator_state"), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    value = data.get("last_run_at") if isinstance(data, dict) else None
    return value if parse_time(value) is not None else None


def load_usage(skills_dir_path: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """Return the ``.usage.json`` map, or ``None`` when missing or corrupt."""
    try:
        with open(os.path.join(skills_dir_path, ".usage.json"), encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    # A partially written map must fail open. Silently dropping malformed rows
    # can produce a seemingly complete delta and advance the watermark past
    # skills whose usage was unreadable.
    if not all(isinstance(value, dict) for value in data.values()):
        return None
    return {str(key): value for key, value in data.items()}


def _latest_activity(record: Mapping[str, Any]) -> Optional[datetime]:
    """Return the newest activity timestamp of *record* (created_at excluded)."""
    moments = [
        parse_time(record.get(key))
        for key in ("last_used_at", "last_viewed_at", "last_patched_at")
    ]
    moments = [moment for moment in moments if moment is not None]
    return max(moments) if moments else None


def delta_names(usage: Mapping[str, Mapping[str, Any]], watermark: str) -> List[str]:
    """Return names with any usage event newer than *watermark*, pinned excluded.

    A never-active skill enters only when ``created_at`` is newer than the
    watermark; a record with no timestamps at all never enters.
    """
    boundary = parse_time(watermark)
    if boundary is None:
        return []
    names: List[str] = []
    for name in sorted(usage):
        record = usage[name]
        if record.get("pinned"):
            continue
        latest = _latest_activity(record)
        if latest is not None and latest > boundary:
            names.append(name)
            continue
        created = parse_time(record.get("created_at"))
        if created is not None and created > boundary:
            names.append(name)
    return names


def is_dry_run(messages: Any) -> bool:
    """Return True when the newest user message carries the dry-run banner."""
    text = _newest_user_text(messages)
    return text is not None and DRY_RUN_MARKER in text


def filter_candidate_rows(user_text: str, allowed: set) -> Optional[str]:
    """Return *user_text* with its candidate list narrowed to *allowed* names.

    The upstream rows are kept verbatim, in upstream order; the header count
    is re-rendered. A user text without the candidate header returns ``None``
    (the surface cannot be located, so the payload fails open).
    """
    lines = user_text.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.startswith(CANDIDATE_HEADER_PREFIX)]
    if len(headers) != 1:
        return None
    header_at = headers[0]
    header = re.fullmatch(r"Agent-created skills \((\d+)\):(\r?\n)", lines[header_at])
    if header is None:
        return None
    count = int(header.group(1))
    start = header_at + 1
    # Hermes inserts a blank line between the header and the first row.
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = start + count
    if not count or end > len(lines):
        return None
    rows = []
    for line in lines[start:end]:
        match = _CANDIDATE_ROW_PATTERN.match(line)
        if match is None:
            return None
        if match.group("name") in allowed:
            rows.append(line.rstrip("\r\n"))
    if end < len(lines) and _CANDIDATE_ROW_PATTERN.match(lines[end]):
        return None
    newline = header.group(2)
    replacement = EMPTY_CANDIDATES_TEXT
    if rows:
        gap = "".join(lines[header_at + 1 : start])
        replacement = f"Agent-created skills ({len(rows)}):{newline}" + gap + newline.join(rows)
    if lines[end - 1].endswith("\n"):
        replacement += newline
    return "".join(lines[:header_at]) + replacement + "".join(lines[end:])


def _narrow_user_content(content: Any, allowed: set) -> Any:
    """Keep non-text parts intact and require one unambiguous candidate block."""
    if isinstance(content, str):
        return filter_candidate_rows(content, allowed)
    if not isinstance(content, list):
        return None
    matches = [
        i for i, part in enumerate(content)
        if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        and CANDIDATE_HEADER_PREFIX in part["text"]
    ]
    if len(matches) != 1:
        return None
    index = matches[0]
    narrowed = filter_candidate_rows(content[index]["text"], allowed)
    if narrowed is None:
        return None
    parts = list(content)
    parts[index] = {**parts[index], "text": narrowed}
    return parts


_Answer = TypeVar("_Answer")


def _curator_answer(
    messages: Any,
    cache_path: Any,
    home: Optional[str],
    build: Callable[[List[str]], Optional[_Answer]],
) -> Optional[_Answer]:
    """Serialize selection and commit only an answer built from both prompt surfaces."""
    if is_dry_run(messages):
        return None
    directory = skills_dir(home)
    path = watermark_path(cache_path)
    if path is None:
        return None
    with _state_lock(path, create_dir=True) as locked:
        if not locked:
            return None
        current = last_run_at(directory)
        if current is None:
            return None
        try:
            watermark = _load_watermark(path)
        except FileNotFoundError:
            store_watermark(
                cache_path, {"watermark": current, "answered_run": current, "candidates": None}
            )
            return None
        except (OSError, ValueError):
            return None
        if watermark is None:
            return None
        if watermark.get("answered_run") == current:
            # A null answer records the full catalog for the entire first run.
            cached = watermark.get("candidates")
            if not isinstance(cached, list) or not cached:
                return None
            if not all(isinstance(name, str) for name in cached):
                return None
            return build(cached)
        boundary = parse_time(watermark.get("watermark"))
        run_time = parse_time(current)
        if boundary is None or run_time is None or run_time <= boundary:
            return None
        usage = load_usage(directory)
        if usage is None:
            return None
        names = delta_names(usage, watermark["watermark"])
        if not names:
            return None
        answer = build(names)
        if answer is None:
            return None
        record = {"watermark": current, "answered_run": current, "candidates": names}
        if not store_watermark(cache_path, record):
            return None
        return answer


def candidate_names(
    messages: Any, cache_path: Any, home: Optional[str] = None
) -> Optional[List[str]]:
    """Return the delta names for this curator run, applying the watermark lifecycle.

    ``None`` means fail open (payload unchanged): first sight (which seeds the
    watermark), a dry run, any unreadable state, an unparseable boundary, or
    an empty delta. A non-empty, non-dry answer advances the watermark and
    caches it, so later middleware calls in the same run repeat the answer.
    """
    return _curator_answer(messages, cache_path, home, lambda names: names)


def render_candidates(rows: Sequence[Tuple[str, str]]) -> str:
    """Return the curator candidate block: name and description rows, catalog shape."""
    lines = [CURATOR_BLOCK_HEADER, "<available_skills>", "  general:"]
    lines.extend(f"    - {name}: {description}" for name, description in rows)
    lines.append("</available_skills>")
    return "\n".join(lines)


def curator_rewrite(payload: Mapping[str, Any], cfg: Any, messages: Any) -> Optional[Mapping[str, Any]]:
    """Run the curator branch for a delta-mode request, or return ``None``.

    ``None`` means the payload ships unmodified (default mode, first sight,
    dry run, or any failure): the fork keeps the full catalog. Otherwise the
    catalog is stripped, the candidate block is appended, and the upstream
    candidate list in the newest user message is narrowed to the delta
    intersection in the upstream row format. No embed, no rerank, no record.
    """
    if getattr(cfg, "curation_mode", "default_curation") != "delta_curation":
        return None

    def build(names: List[str]) -> Optional[Mapping[str, Any]]:
        user_index = next((
            i for i in reversed(range(len(messages)))
            if isinstance(messages[i], Mapping) and messages[i].get("role") == "user"
        ), None)
        if user_index is None:
            return None
        user = messages[user_index]
        narrowed_user = _narrow_user_content(user.get("content"), set(names))
        if narrowed_user is None:
            return None
        stripped, partition = strip_catalog(
            payload, eager=cfg.eager_skills, deferred=cfg.deferred_skills
        )
        if partition is None:
            return None
        descriptions = dict(zip(partition.kept.names, partition.kept.descriptions))
        descriptions.update(zip(partition.routed.names, partition.routed.descriptions))
        wanted = set(names)
        system_names = [
            name
            for name in (*partition.kept.names, *partition.routed.names)
            if name in wanted
        ]
        if not system_names:
            return None
        rows = [(name, descriptions.get(name, "")) for name in system_names]
        block = render_candidates(rows)
        final_messages = list(stripped["messages"])
        final_messages[user_index] = {**user, "content": narrowed_user}
        final_messages.append({"role": "system", "content": block})
        return {"request": {**dict(payload), "messages": final_messages}}

    try:
        return _curator_answer(messages, cfg.cache_path, None, build)
    except Exception:
        logger.debug("hermes-skill-router curator: branch failed open", exc_info=True)
        return None
