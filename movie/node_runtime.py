"""Resolve the local Node.js runtime binary across PATH and bundled runtimes."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

AGY_NODE = Path.home() / "Library/Application Support/Antigravity/bin/agy-node"


def _executable_file(path: Path) -> str | None:
    try:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    except OSError:
        return None
    return None


def resolve_node_binary() -> str | None:
    configured = os.environ.get("CODE_MOVIES_NODE_BIN", "").strip()
    if configured:
        path = Path(configured).expanduser()
        resolved = _executable_file(path)
        if resolved:
            return resolved
        return shutil.which(configured)
    found = shutil.which("node")
    if found:
        return found
    return _executable_file(AGY_NODE)
