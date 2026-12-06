"""Use the same private Atlas credential as the native white-model executable."""

from pathlib import Path


def atlas_key():
    path = Path.home() / ".config/code-for-movies/atlascloud-api-key"
    key = path.read_text(encoding="utf-8").strip()
    if not key or any(char.isspace() for char in key):
        raise ValueError(f"Invalid Atlas credential in {path}.")
    return key
