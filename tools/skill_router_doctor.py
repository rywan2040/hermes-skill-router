"""Read-only, offline diagnostics for an installed hermes-skill-router profile."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


def _check(check_id: str, status: str, summary: str, *, advice: str = "", **details: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"id": check_id, "status": status, "summary": summary}
    if advice:
        item["advice"] = advice
    if details:
        item["details"] = details
    return item


def _load_json(path: Path) -> tuple[Any | None, str]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError, RecursionError):
        return None, "unreadable or invalid JSON"


def _profile_check(home: Path) -> dict[str, Any]:
    path = home / "config.yaml"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return _check("profile_config", "error", "profile config.yaml is missing or unreadable",
                      advice="Verify --home points to the active Hermes profile and that config.yaml is readable.")
    try:
        import yaml
    except ImportError:
        return _check("profile_config", "warn", "cannot verify plugins.enabled without PyYAML",
                      advice="Run Doctor in the Hermes Python environment to inspect config.yaml.")
    try:
        config = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        return _check("profile_config", "error", "profile config.yaml could not be parsed",
                      advice="Check the YAML syntax in the active profile.")
    plugins = config.get("plugins") if isinstance(config, dict) else None
    enabled = plugins.get("enabled") if isinstance(plugins, dict) else None
    entries = plugins.get("entries") if isinstance(plugins, dict) else None
    has_plugin_config = isinstance(entries, dict) and "hermes-skill-router" in entries
    if isinstance(enabled, list) and "hermes-skill-router" in enabled:
        return _check("profile_config", "ok", "plugin is listed under plugins.enabled",
                      plugin_settings_present=has_plugin_config)
    return _check("profile_config", "warn", "plugin was not detected in plugins.enabled",
                  advice="Confirm hermes-skill-router is enabled in the active profile.",
                  plugin_settings_present=has_plugin_config)


def _index_check(cache: Path) -> tuple[dict[str, Any], set[str]]:
    path = cache / "index.json"
    data, error = _load_json(path)
    if error == "missing":
        return _check("index_integrity", "warn", "index cache is missing",
                      advice="The router can rebuild it on a request; check endpoint availability if it remains missing."), set()
    if error:
        return _check("index_integrity", "error", "index cache cannot be read as JSON",
                      advice="Move or remove the corrupt cache only after stopping the router; it will rebuild on demand."), set()
    if not isinstance(data, dict):
        return _check("index_integrity", "error", "index cache root must be an object"), set()
    names, descriptions, vectors, dim = (data.get(k) for k in ("names", "descriptions", "vectors", "dim"))
    if not isinstance(names, list) or not isinstance(descriptions, list) or not isinstance(vectors, list):
        return _check("index_integrity", "error", "index cache is missing row arrays"), set()
    issue = ""
    if not (len(names) == len(descriptions) == len(vectors)):
        issue = "index row arrays have different lengths"
    elif type(dim) is not int or dim <= 0:
        issue = "index dimension is missing or invalid"
    else:
        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != dim:
                issue = "one or more vectors do not match the declared dimension"
                break
            if not all(
                type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max
                for value in vector
            ):
                issue = "one or more vectors contain non-finite or non-numeric values"
                break
    valid_names = {name for name in names if isinstance(name, str)}
    if issue:
        return _check("index_integrity", "error", issue,
                      advice="Rebuild the index from the current catalog; do not hand-edit cached vectors."), valid_names
    return _check("index_integrity", "ok", "index row arrays and vector dimensions are consistent",
                  rows=len(names), dim=dim, model=data.get("embed_model") if isinstance(data.get("embed_model"), str) else "unknown"), valid_names


def _cache_checks(cache: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    data, error = _load_json(cache / "bm25.json")
    if error == "missing":
        checks.append(_check("bm25_cache", "warn", "BM25 cache is missing",
                             advice="The lexical channel may be rebuilt on demand; investigate only if it stays absent."))
    elif error or not isinstance(data, dict) or not isinstance(data.get("postings"), dict):
        checks.append(_check("bm25_cache", "warn", "BM25 cache is unreadable or has an unexpected shape"))
    else:
        postings = data["postings"]
        cjk_terms = sum(bool(re.search(r"[\u3400-\u9fff\uf900-\ufaff]", term)) for term in postings)
        checks.append(_check("bm25_cache", "ok", "BM25 term postings inspected",
                             cjk_terms=cjk_terms, terms=len(postings)))
    data, error = _load_json(cache / "translations.json")
    if error == "missing":
        checks.append(_check("translation_cache", "info", "no translation cache file"))
    elif error or not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        checks.append(_check("translation_cache", "warn", "translation cache is unreadable or has an unexpected shape"))
    else:
        checks.append(_check("translation_cache", "ok", "translation cache inspected",
                             entries=len(data["entries"]), version=data.get("version", "unknown")))
    data, error = _load_json(cache / "suggestions.json")
    if error == "missing":
        checks.append(_check("suggestion_record", "info", "no current suggestion record"))
    elif error or not isinstance(data, dict):
        checks.append(_check("suggestion_record", "warn", "suggestion record is unreadable or has an unexpected shape"))
    else:
        names = data.get("names", [])
        checks.append(_check("suggestion_record", "ok", "suggestion record is readable",
                             status_value=data.get("status", "unknown"), origin=data.get("origin", "unknown"),
                             name_count=len(names) if isinstance(names, list) else 0))
    return checks


def _frontmatter(text: str) -> str:
    """Return a complete YAML frontmatter block, or an empty string when it is absent."""
    if text.startswith("\ufeff"):
        text = text[1:]
    if not text.startswith("---\n"):
        return ""
    end = text.find("\n---", 4)
    return text[4:end] if end >= 0 else ""


def _metadata_list(frontmatter: str, key: str) -> list[str]:
    """Read a simple inline or block YAML string list without requiring a YAML dependency."""
    lines = frontmatter.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)" + re.escape(key) + r":\s*(.*)$", line)
        if not match:
            continue
        indent, raw = len(match.group(1)), match.group(2).strip()
        if raw.startswith("[") and raw.endswith("]"):
            values = raw[1:-1].split(",")
        elif raw:
            values = [raw]
        else:
            values = []
            for following in lines[index + 1:]:
                child = re.match(r"^(\s*)-\s+(.+?)\s*$", following)
                if child and len(child.group(1)) > indent:
                    values.append(child.group(2))
                elif following.strip() and len(following) - len(following.lstrip()) <= indent:
                    break
        return [value.strip().strip("\\\"'") for value in values if value.strip()]
    return []


def _skill_coverage(home: Path, indexed_names: set[str]) -> dict[str, Any]:
    root = home / "skills"
    if not root.is_dir():
        return _check("skill_coverage", "info", "skills directory is unavailable")
    current = "windows" if sys.platform.startswith("win") else ("macos" if sys.platform == "darwin" else "linux")
    on_platform: set[str] = set()
    platform_excluded: set[str] = set()
    gated: dict[str, list[str]] = {}
    total = 0
    for path in root.rglob("SKILL.md"):
        total += 1
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        frontmatter = _frontmatter(text)
        name_match = re.search(r"(?m)^name:\s*([^\n#]+)", frontmatter)
        name = name_match.group(1).strip().strip("\"'") if name_match else path.parent.name
        platforms = {value.lower() for value in _metadata_list(frontmatter, "platforms")}
        if platforms and "all" not in platforms and current not in platforms:
            platform_excluded.add(name)
            continue
        gates = [field for field in ("requires_toolsets", "requires_tools", "session_platforms")
                 if _metadata_list(frontmatter, field)]
        gates.extend(re.findall(r"(?m)^\s*(fallback_for_[\w-]+):\s*(?:true|yes|1)\s*$", frontmatter, re.IGNORECASE))
        if gates:
            gated[name] = gates
            continue
        on_platform.add(name)
    missing = sorted(on_platform - indexed_names)
    stale = sorted(indexed_names - on_platform - set(gated))
    status = "warn" if missing or stale else "ok"
    return _check("skill_coverage", status,
                  "unconditional platform-eligible skills compared with cached index",
                  advice=("Review these unexplained gaps against the active prompt catalog before changing the cache." if missing else
                          "Indexed-only names may reflect stale cache entries or gated catalog context; compare against a current prompt." if stale else ""),
                  skill_files=total, eligible_names=len(on_platform), indexed_names=len(indexed_names),
                  missing_names=missing[:30], missing_truncated=max(0, len(missing) - 30),
                  gated_names=sorted(set(gated) - indexed_names),
                  gated_reasons={name: gated[name] for name in sorted(set(gated) - indexed_names)[:30]},
                  platform_excluded_names=sorted(platform_excluded - indexed_names)[:30],
                  indexed_only_names=stale[:30], indexed_only_truncated=max(0, len(stale) - 30))


def _log_check(home: Path) -> dict[str, Any]:

    path = home / "logs" / "agent.log"
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return _check("router_log", "info", "agent.log is unavailable; runtime behavior cannot be summarized")
    lines = raw.splitlines()
    route_lines = [line for line in lines if "skill router: query=" in line]
    latencies = []
    for line in route_lines:
        match = re.search(r"total_ms=([0-9]+(?:\.[0-9]+)?)", line)
        if match:
            try:
                latencies.append(float(match.group(1)))
            except ValueError:
                pass
    empty = sum(bool(re.search(r"suggestions=-(?:\s|$)", line)) for line in route_lines)
    failures = {
        label: sum(label in line.lower() for line in lines)
        for label in ("embed unreachable", "rerank unreachable", "unsupported api mode", "routing budget")
    }
    failures = {key: value for key, value in failures.items() if value}
    status = "warn" if failures else ("info" if not route_lines else "ok")
    return _check("router_log", status, "runtime log summary contains counts only",
                  router_calls=len(route_lines), empty_suggestions=empty,
                  mean_latency_ms=round(sum(latencies) / len(latencies)) if latencies else None,
                  latency_samples=len(latencies), failure_counts=failures)


def build_report(home: Path | str, cache: Path | str) -> dict[str, Any]:
    """Inspect profile and cache without network calls or writes; never include prompt text/secrets."""
    home_path = Path(home).expanduser().resolve()
    cache_path = Path(cache).expanduser().resolve()
    checks = [_profile_check(home_path)]
    index, names = _index_check(cache_path)
    checks.append(index)
    checks.extend(_cache_checks(cache_path))
    checks.append(_skill_coverage(home_path, names))
    checks.append(_log_check(home_path))
    skills_dir = home_path / "skills"
    if skills_dir.is_dir():
        skill_files = list(skills_dir.rglob("SKILL.md"))
        checks.append(_check("skill_inventory", "info", "skill files counted without reading their bodies",
                             skill_files=len(skill_files), indexed_names=len(names)))
    else:
        checks.append(_check("skill_inventory", "info", "skills directory is unavailable"))
    priority = {"error": 3, "warn": 2, "ok": 1, "info": 0}
    status = max((item["status"] for item in checks), key=lambda value: priority.get(value, 0))
    return {"doctor_version": 1, "profile_home": str(home_path), "cache_dir": str(cache_path),
            "status": status, "checks": checks}


def render_text(report: dict[str, Any]) -> str:
    lines = [f"Skill Router Doctor — {report['status'].upper()}",
             f"Profile: {report['profile_home']}", f"Cache:   {report['cache_dir']}"]
    for check in report["checks"]:
        details = " ".join(f"{key}={value}" for key, value in check.get("details", {}).items())
        lines.append(f"[{check['status'].upper()}] {check['id']}: {check['summary']}" + (f" ({details})" if details else ""))
        if check.get("advice"):
            lines.append(f"  Advice: {check['advice']}")
    return "\n".join(lines)


def _default_home() -> Path:
    return Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes")).expanduser()


def _default_cache(home: Path) -> Path:
    candidates = (
        Path.home() / ".cache" / "hermes-skill-router",
        home / "cache" / "hermes-skill-router",
        home.parent.parent / "cache" / "hermes-skill-router",
    )
    for path in candidates:
        if (path / "index.json").is_file():
            return path
    return next((path for path in candidates if path.is_dir()), candidates[0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", default=str(_default_home()), help="Hermes profile home (default: HERMES_HOME or ~/.hermes)")
    parser.add_argument("--cache", default="", help="router cache directory; auto-detected when omitted")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="report format")
    args = parser.parse_args(argv)
    home = Path(args.home).expanduser()
    cache = Path(args.cache).expanduser() if args.cache else _default_cache(home)
    report = build_report(home, cache)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_text(report))
    return 2 if report["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
