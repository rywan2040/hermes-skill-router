"""Optional Chinese description cache for the BM25 channel.

The router never waits on translation: the main path reads an in-process cache, and a single
background thread fills missing entries through an OpenAI-compatible chat endpoint. The cache is
one JSON file written atomically beside the index cache; a missing, corrupt or unwritable cache
simply leaves BM25 on the original English document text. Descriptions already containing CJK are
skipped, and nothing here touches the embedding text or the vector cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import _state_lock

logger = logging.getLogger("hermes_skill_router.translations")

CACHE_FILENAME = "translations.json"
CACHE_VERSION = 1
PROMPT = (
    "Translate the following English skill description into Chinese. Keep skill names, tool names, "
    "parameter names and code identifiers unchanged. Output ONLY the Chinese translation, no "
    "explanation.\n\n"
)

Translator = Callable[[Any, str, str], str]

# All models share one file. Each entry key already includes its model.
_MEMO: Dict[str, Dict[str, str]] = {}
_MEMO_LOCK = threading.Lock()
#: Serializes the disk writes of :func:`remember` without holding ``_MEMO_LOCK`` across the
#: fsync: readers keep answering from the memo while a save is in flight, and each saver
#: writes the latest memo snapshot so an older one can never overwrite a newer entry.
_SAVE_LOCK = threading.Lock()
_WARM_LOCK = threading.Lock()
_WARMING: set[str] = set()
_PENDING: Dict[str, Dict[str, str]] = {}


def reset_cache() -> None:
    """Drop every in-process cache; tests call this between temporary files."""
    with _MEMO_LOCK:
        _MEMO.clear()
        _PENDING.clear()
    with _WARM_LOCK:
        _WARMING.clear()


def _has_cjk(text: str) -> bool:
    return any("\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff" for ch in text)


def cache_path(cfg: Any) -> str:
    """Return the translation cache path, empty when the feature is off or has nowhere to write."""
    raw = (getattr(cfg, "translation_cache_path", "") or "").strip()
    if raw:
        return os.path.expanduser(raw)
    cache = (getattr(cfg, "cache_path", "") or "").strip()
    if not cache:
        return ""
    directory = os.path.dirname(os.path.abspath(os.path.expanduser(cache)))
    return os.path.join(directory, CACHE_FILENAME)


def enabled(cfg: Any) -> bool:
    """Whether translation warmup is configured for *cfg*."""
    return bool((getattr(cfg, "translation_base_url", "") or "").strip()) and bool(cache_path(cfg))


def key_for(model: str, name: str, description: str) -> str:
    """Return the stable cache key for one skill's description under *model*."""
    payload = f"{model}\x00{name}\x00{description}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _read_entries(path: str) -> Dict[str, str]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return {}
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return {}
    result: Dict[str, str] = {}
    for key, value in entries.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        zh = value.get("zh")
        if isinstance(zh, str) and zh.strip():
            result[key] = zh.strip()
    return result


def _entries_locked(path: str) -> Dict[str, str]:
    """Load the shared snapshot on first use while the caller holds _MEMO_LOCK."""
    if path not in _MEMO:
        _MEMO[path] = _read_entries(path)
    return _MEMO[path]


def _disk_entries(path: str) -> tuple[Dict[str, str], bool]:
    """Return entries and whether an existing file has the current cache shape."""
    if not os.path.exists(path):
        return {}, True
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, UnicodeError):
        return {}, False
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return {}, False
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return {}, False
    return _read_entries(path), True


def lookup(cfg: Any, name: str, description: str) -> str:
    """Return the cached Chinese description for one skill, or ``""``; never raises."""
    path = cache_path(cfg)
    model = (getattr(cfg, "translation_model", "") or "").strip()
    if not path or not model or not description:
        return ""
    try:
        key = key_for(model, name, description)
        with _MEMO_LOCK:
            return _entries_locked(path).get(key, "")
    except Exception:
        return ""


def _save(path: str, entries: Dict[str, str]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    payload = {
        "version": CACHE_VERSION,
        "entries": {
            key: {"zh": zh} for key, zh in sorted(entries.items())
        },
    }
    temporary: Optional[str] = None
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=directory,
        prefix=".translations-",
        suffix=".tmp",
        delete=False,
    )
    temporary = handle.name
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def remember(path: str, model: str, name: str, description: str, zh: str) -> None:
    """Store one translation in memory and persist the cache atomically.

    The memo is updated under ``_MEMO_LOCK`` and the disk write runs under ``_SAVE_LOCK`` alone,
    from the latest memo snapshot, so a reader never waits on the fsync and a slow saver can
    never replace the file with an older snapshot.
    """
    key = key_for(model, name, description)
    with _MEMO_LOCK:
        _entries_locked(path)[key] = zh
        _PENDING.setdefault(path, {})[key] = zh
    with _SAVE_LOCK:
        # The memo is process-local, so a second process may have written entries
        # since this process first loaded the file. Serialize the disk read/merge/write
        # and refresh from disk while holding the existing cross-platform state lock.
        with _state_lock(path, create_dir=True) as locked:
            if not locked:
                return
            with _MEMO_LOCK:
                latest, usable = _disk_entries(path)
                if not usable:
                    logger.debug("translations: refusing to replace an unreadable cache: %s", path)
                    return
                pending = dict(_PENDING.get(path, {}))
                latest.update(pending)
                _MEMO[path] = latest
                snapshot = dict(latest)
            try:
                _save(path, snapshot)
                with _MEMO_LOCK:
                    current = _PENDING.get(path, {})
                    for key in pending:
                        if current.get(key) == pending[key]:
                            current.pop(key, None)
                    if not current:
                        _PENDING.pop(path, None)
            except OSError as exc:
                logger.debug("translations: cache write failed: %s", exc)


def _default_translate(cfg: Any, name: str, description: str) -> str:
    """Call the configured OpenAI-compatible chat endpoint; return ``""`` on any failure."""
    from .embed import opener

    endpoint = cfg.translation_base_url.rstrip("/") + cfg.translation_path
    model = (getattr(cfg, "translation_model", "") or "").strip()
    headers = {"Content-Type": "application/json"}
    env_name = (getattr(cfg, "translation_api_key_env", "") or "").strip()
    key = os.environ.get(env_name, "") if env_name else ""
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT + description}],
            "temperature": 0,
            "max_tokens": 500,
        }
    ).encode("utf-8")
    import urllib.error
    import urllib.request

    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with opener().open(request, timeout=cfg.translation_timeout_ms / 1000.0) as response:
            raw = response.read()
        data = json.loads(raw)
        choice = data["choices"][0]
        if not isinstance(choice, dict) or choice.get("finish_reason") not in (None, "stop"):
            return ""
        content = choice["message"]["content"]
    except Exception as exc:  # endpoint or body failure: keep the English document text
        logger.debug("translations: endpoint failed for %s: %r", name, exc)
        return ""
    if not isinstance(content, str):
        return ""
    text = content.strip()
    return text[:1200]


def warm_once(
    cfg: Any,
    rows: Sequence[Tuple[str, str]],
    translator: Optional[Translator] = None,
) -> int:
    """Translate up to ``translationMaxPerTurn`` missing descriptions, synchronously.

    Each attempted translation counts toward the limit, including failures.
    Returns the number of entries added. *translator* replaces the HTTP call in tests.
    """
    path = cache_path(cfg)
    model = (getattr(cfg, "translation_model", "") or "").strip()
    if not path or not model:
        return 0
    limit = max(0, int(getattr(cfg, "translation_max_per_turn", 0) or 0))
    if limit <= 0:
        return 0
    translate = translator or _default_translate
    added = 0
    seen: set[str] = set()
    for name, description in rows:
        if len(seen) >= limit:
            break
        clipped = description[: cfg.max_description_chars]
        if not clipped.strip() or _has_cjk(clipped):
            continue
        key = key_for(model, name, clipped)
        if key in seen or lookup(cfg, name, clipped):
            continue
        seen.add(key)
        try:
            zh = translate(cfg, name, clipped)
        except Exception:
            zh = ""
        if not isinstance(zh, str) or not zh.strip():
            continue
        remember(path, model, name, clipped, zh.strip())
        added += 1
    return added


def trigger_warmup(
    cfg: Any,
    rows: Sequence[Tuple[str, str]],
    translator: Optional[Translator] = None,
    *,
    background: bool = True,
) -> bool:
    """Start one background warmup pass for *rows*; returns whether a pass was started.

    At most one pass runs per process. Nothing here raises into the routing path.
    """
    if not enabled(cfg) or cfg.translation_max_per_turn <= 0:
        return False
    max_chars = cfg.max_description_chars
    missing = False
    for name, description in rows:
        clipped = description[:max_chars]
        if clipped.strip() and not _has_cjk(clipped) and not lookup(cfg, name, clipped):
            missing = True
            break
    if not missing:
        return False
    with _WARM_LOCK:
        if "warm" in _WARMING:
            return False
        _WARMING.add("warm")
    if background:
        def run() -> None:
            try:
                warm_once(cfg, rows, translator)
            except Exception:
                logger.debug("translations: warmup failed", exc_info=True)
            finally:
                with _WARM_LOCK:
                    _WARMING.discard("warm")

        try:
            threading.Thread(
                target=run, name="hermes-skill-router-translations", daemon=True
            ).start()
            return True
        except Exception:
            with _WARM_LOCK:
                _WARMING.discard("warm")
            return False
    try:
        warm_once(cfg, rows, translator)
        return True
    finally:
        with _WARM_LOCK:
            _WARMING.discard("warm")
