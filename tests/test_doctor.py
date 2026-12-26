from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.skill_router_doctor import build_report, main, render_text  # noqa: E402


def test_doctor_discovers_default_cache_and_honors_override(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    fallback = home / "cache" / "hermes-skill-router"
    fallback.mkdir(parents=True)
    (home / "config.yaml").write_text("plugins: {}", encoding="utf-8")
    cache = tmp_path / ".cache" / "hermes-skill-router"
    cache.mkdir(parents=True)
    data = {"names": ["alpha"], "descriptions": ["A"], "vectors": [[1.0]], "dim": 1}
    (cache / "index.json").write_text(json.dumps(data), encoding="utf-8")
    args = ["--home", str(home), "--format", "json"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert Path(report["cache_dir"]) == cache.resolve()
    assert next(c for c in report["checks"] if c["id"] == "index_integrity")["status"] == "ok"
    assert main([*args, "--cache", str(fallback)]) == 0
    assert Path(json.loads(capsys.readouterr().out)["cache_dir"]) == fallback.resolve()


def test_doctor_reports_missing_installation_as_actionable_error(tmp_path):
    report = build_report(tmp_path / "profile", tmp_path / "cache")

    assert report["status"] == "error"
    assert any(check["id"] == "profile_config" and check["status"] == "error" for check in report["checks"])
    assert any("config.yaml" in check.get("advice", "") for check in report["checks"])


@pytest.mark.parametrize("config,expected,configured", [
    ("plugins:\n  enabled: ['hermes-skill-router'] # active\n", "ok", False),
    ("plugins:\n  enabled:\n    - other\n  disabled:\n    - hermes-skill-router\n", "warn", False),
    ("other:\n  enabled:\n    - hermes-skill-router\n  hermes-skill-router: {}\n", "warn", False),
    ("plugins:\n  enabled:\n  - 'hermes-skill-router'\n  entries:\n    hermes-skill-router: {}\n", "ok", True),
])
def test_doctor_reads_only_the_plugin_settings_and_enabled_list(tmp_path, config, expected, configured):
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    report = build_report(tmp_path, tmp_path)
    check = next(c for c in report["checks"] if c["id"] == "profile_config")
    assert check["status"] == expected
    assert check["details"]["plugin_settings_present"] is configured


def test_doctor_reports_invalid_yaml_without_echoing_it(tmp_path):
    (tmp_path / "config.yaml").write_text("plugins: [private-value", encoding="utf-8")
    report = build_report(tmp_path, tmp_path)
    assert report["status"] == "error"
    assert "private-value" not in json.dumps(report)


def test_doctor_reports_index_shape_and_translation_coverage(tmp_path):
    home = tmp_path / "profile"
    cache = tmp_path / "cache"
    (home / "logs").mkdir(parents=True)
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - hermes-skill-router\n", encoding="utf-8")
    cache.mkdir()
    (cache / "index.json").write_text(json.dumps({
        "names": ["alpha", "beta"], "descriptions": ["A", "B"],
        "vectors": [[1.0, 0.0], [0.0, 1.0]], "dim": 2, "embed_model": "test-model",
    }), encoding="utf-8")
    (cache / "bm25.json").write_text(json.dumps({"postings": {"\u4ee3\u7801": [0]}}), encoding="utf-8")
    (cache / "translations.json").write_text(json.dumps({"version": 1, "entries": {"k": {"zh": "\u4ee3\u7801"}}}), encoding="utf-8")

    report = build_report(home, cache)
    checks = {check["id"]: check for check in report["checks"]}

    assert checks["index_integrity"]["status"] == "ok"
    assert checks["translation_cache"]["details"]["entries"] == 1
    assert checks["bm25_cache"]["details"]["cjk_terms"] == 1


@pytest.mark.parametrize("postings", ["[]", "false", "9" * 5000, "[" * 2000 + "]" * 2000],
                         ids=["array", "boolean", "huge-integer", "deep-nesting"])
def test_doctor_warns_on_malformed_bm25_and_finishes_report(tmp_path, postings):
    (tmp_path / "bm25.json").write_text('{"postings":' + postings + '}', encoding="utf-8")
    report = build_report(tmp_path, tmp_path)
    checks = {c["id"]: c for c in report["checks"]}
    assert checks["bm25_cache"]["status"] == "warn"
    assert "router_log" in checks


def test_doctor_reports_vector_overflow_as_invalid_data(tmp_path):
    data = {"names": ["alpha"], "descriptions": ["A"], "vectors": [[10**400]], "dim": 1}
    (tmp_path / "index.json").write_text(json.dumps(data), encoding="utf-8")
    report = build_report(tmp_path, tmp_path)
    check = next(item for item in report["checks"] if item["id"] == "index_integrity")
    assert check["status"] == "error"


def test_doctor_flags_malformed_index_without_raising(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "index.json").write_text('{"names":["x"],"vectors":[[1, 2]],"dim":3}', encoding="utf-8")

    report = build_report(tmp_path / "profile", cache)
    check = next(item for item in report["checks"] if item["id"] == "index_integrity")

    assert check["status"] == "error"
    assert report["status"] == "error"


def test_doctor_warns_about_platform_eligible_skills_missing_from_index(tmp_path):
    home = tmp_path / "profile"
    cache = tmp_path / "cache"
    skills = home / "skills" / "category" / "alpha"
    skills.mkdir(parents=True)
    cache.mkdir()
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - hermes-skill-router\n", encoding="utf-8")
    (skills / "SKILL.md").write_text("---\nname: alpha\nplatforms: [all]\n---\n", encoding="utf-8")
    (cache / "index.json").write_text(json.dumps({
        "names": [], "descriptions": [], "vectors": [], "dim": 2, "embed_model": "test-model",
    }), encoding="utf-8")

    report = build_report(home, cache)
    check = next(item for item in report["checks"] if item["id"] == "skill_coverage")

    assert check["status"] == "warn"
    assert check["details"]["missing_names"] == ["alpha"]
    assert "active prompt catalog" in check["advice"]


def test_doctor_uses_yaml_fields_only_inside_complete_skill_headers(tmp_path):
    headers = {
        "plain": 'name: "alpha"\nplatforms: [all] # supported\ndescription: |\n  requires_tools: [example]\n---',
        "gated": 'name: beta\nmetadata: {hermes: {requires_tools: [git]}}\n---',
        "renamed": 'name: old\nname: current\n---',
        "unfinished": 'name: ignored\n---example',
        "empty": '---\nname: body\n---',
    }
    for directory, header in headers.items():
        path = tmp_path / "skills" / directory / "SKILL.md"
        path.parent.mkdir(parents=True)
        text = f"---\n{header}\nbody\n".replace("\n", "\r\n")
        path.write_bytes(text.encode("utf-8-sig"))
    report = build_report(tmp_path, tmp_path)
    coverage = next(c["details"] for c in report["checks"] if c["id"] == "skill_coverage")
    assert coverage["missing_names"] == ["alpha", "current", "empty", "unfinished"]
    assert coverage["gated_reasons"] == {"beta": ["requires_tools"]}


def test_doctor_separates_gated_skills_from_unexplained_index_gaps(tmp_path):
    home = tmp_path / "profile"
    cache = tmp_path / "cache"
    skills = home / "skills" / "category"
    skills.mkdir(parents=True)
    cache.mkdir()
    (skills / "tool-gated" / "SKILL.md").parent.mkdir()
    (skills / "tool-gated" / "SKILL.md").write_text(
        "---\nname: tool-gated\nplatforms: [all]\nmetadata:\n  hermes:\n    requires_toolsets: [kanban]\n---\n",
        encoding="utf-8",
    )
    (skills / "ordinary" / "SKILL.md").parent.mkdir()
    (skills / "ordinary" / "SKILL.md").write_text(
        "---\nname: ordinary\nplatforms: [all]\n---\n", encoding="utf-8"
    )
    (skills / "mac-only" / "SKILL.md").parent.mkdir()
    (skills / "mac-only" / "SKILL.md").write_text(
        "---\nname: mac-only\nplatforms: [macos]\n---\n", encoding="utf-8"
    )
    (cache / "index.json").write_text(json.dumps({
        "names": [], "descriptions": [], "vectors": [], "dim": 2, "embed_model": "test-model",
    }), encoding="utf-8")

    report = build_report(home, cache)
    coverage = next(item for item in report["checks"] if item["id"] == "skill_coverage")

    assert coverage["details"]["missing_names"] == ["ordinary"]
    assert coverage["details"]["gated_names"] == ["tool-gated"]
    assert coverage["details"]["platform_excluded_names"] == ["mac-only"]
    assert coverage["status"] == "warn"


def test_doctor_log_summary_omits_query_text_and_secrets(tmp_path):
    home = tmp_path / "profile"
    (home / "logs").mkdir(parents=True)
    (home / "logs" / "agent.log").write_text(
        'INFO skill router: query="private prompt" suggestions=- total_ms=120\n'
        'WARNING skill router: embed unreachable; token=super-secret-value\n', encoding="utf-8"
    )

    text = render_text(build_report(home, tmp_path / "missing-cache"))

    assert "private prompt" not in text
    assert "super-secret-value" not in text
    assert "router_calls=1" in text
    assert "empty_suggestions=1" in text
