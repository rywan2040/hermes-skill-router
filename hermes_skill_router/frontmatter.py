"""Read the first complete YAML header from a skill file."""

from __future__ import annotations

from typing import Any, TextIO


def read_frontmatter(handle: TextIO) -> dict[str, Any]:
    """Read a UTF-8-sig text stream up to the closing fence, leaving the body alone."""
    if handle.readline().rstrip() != "---":
        return {}
    lines = []
    for line in handle:
        if line.rstrip() == "---":
            break
        lines.append(line)
    else:
        return {}
    try:
        import yaml
    except ImportError:
        # Standalone diagnostics can still identify simple top-level fields.
        fields = {}
        for line in lines:
            key, sep, value = line.partition(":")
            if sep and key.isidentifier():
                fields[key] = value.strip().strip("'\"")
        return fields
    try:
        header = yaml.safe_load("".join(lines))
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        return {}
    return header if isinstance(header, dict) else {}
