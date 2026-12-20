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

logger = logging.getLogger("hermes_skill_router.translations")

CACHE_FILENAME = "translations.json"
CACHE_VERSION = 1
PROMPT = (
    "Translate the following English skill description into Chinese. Keep skill names, tool names, "
    "parameter names and code identifiers unchanged. Output ONLY the Chinese translation, no "
    "explanation.\n\n"
)

Translator = Callable[[Any, str, str], str]

_MEMO: Dict[Tuple[str, str], Dict[str, str]] = {}
_MEMO_LOCK = threading.Lock()
_WARM_LOCK = threading.Lock()
_WARMING: set[str] = set()


def reset_cache() -> None:
    """Drop every in-process cache; tests call this between temporary files."""
    with _MEMO_LOCK:
        _MEMO.clear()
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


def _entries(path: str, model: str) -> Dict[str, str]:
    memo_key = (path, model)
    with _MEMO_LOCK:
        cached = _MEMO.get(memo_key)
        if cached is not None:
            return cached
        loaded = _read_entries(path)
        _MEMO[memo_key] = loaded
        return loaded


def lookup(cfg: Any, name: str, description: str) -> str:
    """Return the cached Chinese description for one skill, or ``""``; never raises."""
    path = cache_path(cfg)
    model = (getattr(cfg, "translation_model", "") or "").strip()
    if not path or not model or not description:
        return ""
    try:
        return _entries(path, model).get(key_for(model, name, description), "")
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
    """Store one translation in memory and persist the cache atomically."""
    key = key_for(model, name, description)
    with _MEMO_LOCK:
        snapshot = dict(_MEMO.get((path, model), {}))
        snapshot[key] = zh
        _MEMO[(path, model)] = snapshot
    try:
        _save(path, snapshot)
    except OSError as exc:
        logger.debug("translations: cache write failed: %s", exc)


def _default_translate(cfg: Any, name: str, description: str) -> str:
    """Call the configured OpenAI-compatible chat endpoint; return ``""`` on any failure."""
    from .embed import opener

    endpoint = cfg.translation_base_url.rstrip("/") + cfg.translation_path
    headers = {"Content-Type": "application/json"}
    env_name = (getattr(cfg, "translation_api_key_env", "") or "").strip()
    key = os.environ.get(env_name, "") if env_name else ""
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps(
        {
            "model": cfg.translation_model,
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
        content = data["choices"][0]["message"]["content"]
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
        if added >= limit:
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
    if not enabled(cfg):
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
