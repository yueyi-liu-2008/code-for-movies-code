"""Static genericity audit CLI verifying pipeline code has zero hardcoded benchmark/story tokens."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_ID_PATTERN = re.compile(r"\b[A-E][1-6]-[a-z0-9-]+\b")
SCAN_SUFFIXES = frozenset({".py", ".md", ".json", ".js", ".cjs", ".mjs", ".html"})
SKIP_DIR_NAMES = frozenset({"__pycache__", "vendor", ".git", "node_modules"})


def _reject_constant(constant: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {constant}")


def discover_benchmark_dir(benchmark_dir: Path | str | None = None, items_path: Path | str | None = None) -> Path | None:
    """Resolve an external benchmark directory from CLI, env, or sibling directory without literal paths."""
    if benchmark_dir is not None:
        resolved = Path(benchmark_dir).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Benchmark directory does not exist: {resolved}")
        return resolved

    if items_path is not None:
        item_file = Path(items_path).expanduser().resolve()
        candidate = item_file.parent.parent
        if (candidate / "tools" / "check_cuts.py").is_file() or (candidate / "eval" / "judge-prompts.md").is_file():
            return candidate

    env_dir = os.environ.get("CODE_MOVIES_BENCHMARK_DIR", "").strip()
    if env_dir:
        resolved = Path(env_dir).expanduser().resolve()
        if resolved.is_dir():
            return resolved

    parent = REPO_ROOT.parent
    try:
        siblings = sorted(parent.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for candidate in siblings:
        try:
            if not candidate.is_dir() or candidate == REPO_ROOT:
                continue
            if (
                (candidate / "eval" / "items.jsonl").is_file()
                and (candidate / "tools" / "check_cuts.py").is_file()
                and (candidate / "eval" / "judge-prompts.md").is_file()
            ):
                return candidate.resolve()
        except OSError:
            continue
    return None


def load_tokens_from_items_jsonl(items_path: Path) -> list[str]:
    if not items_path.is_file():
        raise FileNotFoundError(f"Benchmark items file not found: {items_path}")
    raw_lines = [line for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError(f"Benchmark items file is empty: {items_path}")
    tokens: list[str] = []
    for lineno, line in enumerate(raw_lines, start=1):
        try:
            row = json.loads(line, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ValueError(f"Malformed JSON in {items_path} line {lineno}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object in {items_path} line {lineno}")
        item_id = row.get("id")
        if isinstance(item_id, str) and item_id.strip():
            tokens.append(item_id.strip())
        name = row.get("name")
        if isinstance(name, str) and len(name.strip()) >= 2:
            tokens.append(name.strip())
    return tokens


def load_extra_tokens_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Extra tokens file not found: {path}")
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"Extra tokens file is empty: {path}")
    if stripped.startswith(("{", "[")):
        try:
            data = json.loads(stripped, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ValueError(f"Malformed JSON in extra tokens file {path}: {exc}") from exc
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            raw_items = data.get("tokens") if "tokens" in data else data.get("canaries")
            if not isinstance(raw_items, list):
                raise ValueError(f"Extra tokens JSON object must contain a 'tokens' list: {path}")
        else:
            raise ValueError(f"Unsupported JSON structure in extra tokens file: {path}")
        tokens = [str(tok).strip() for tok in raw_items if isinstance(tok, str) and tok.strip()]
        if not tokens:
            raise ValueError(f"Extra tokens file contains no non-empty string tokens: {path}")
        return tokens
    tokens = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not tokens:
        raise ValueError(f"Extra tokens file contains no tokens: {path}")
    return tokens


def collect_forbidden_tokens(
    *,
    benchmark_dir: Path | str | None = None,
    items_path: Path | str | None = None,
    extra_tokens_files: list[Path | str] | None = None,
    include_default_canaries: bool = True,
) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        clean = tok.strip()
        if clean and clean not in seen:
            seen.add(clean)
            tokens.append(clean)

    resolved_bench = discover_benchmark_dir(benchmark_dir, items_path)
    resolved_items: Path | None = None
    if items_path is not None:
        resolved_items = Path(items_path).expanduser().resolve()
    elif resolved_bench is not None:
        candidate_items = resolved_bench / "eval" / "items.jsonl"
        if benchmark_dir is not None or candidate_items.is_file():
            resolved_items = candidate_items

    if resolved_items is not None:
        for tok in load_tokens_from_items_jsonl(resolved_items):
            add(tok)

    if resolved_bench is not None:
        stories_dir = resolved_bench / "stories"
        if stories_dir.is_dir():
            for story_file in sorted(stories_dir.glob("*.txt")):
                if len(story_file.stem.strip()) >= 3:
                    add(story_file.stem.strip())
        if len(resolved_bench.name) >= 8 and ("eval" in resolved_bench.name.lower() or "benchmark" in resolved_bench.name.lower()):
            add(resolved_bench.name)

    if include_default_canaries:
        default_canaries = REPO_ROOT / "scripts" / "genericity-canaries.json"
        if default_canaries.is_file():
            for tok in load_extra_tokens_file(default_canaries):
                add(tok)

    for extra_file in extra_tokens_files or ():
        for tok in load_extra_tokens_file(Path(extra_file).expanduser().resolve()):
            add(tok)

    return tokens


def iter_audit_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Audit root directory does not exist: {root}")
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIR_NAMES or part.startswith(".") for part in rel_parts):
            continue
        if path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        files.append(path)
    return files


def scan_genericity(
    root: Path | str | None = None,
    *,
    benchmark_dir: Path | str | None = None,
    items_path: Path | str | None = None,
    extra_tokens_files: list[Path | str] | None = None,
    include_default_canaries: bool = True,
) -> dict:
    audit_root = Path(root).expanduser().resolve() if root is not None else (REPO_ROOT / "movie").resolve()
    files = iter_audit_files(audit_root)
    tokens = collect_forbidden_tokens(
        benchmark_dir=benchmark_dir,
        items_path=items_path,
        extra_tokens_files=extra_tokens_files,
        include_default_canaries=include_default_canaries,
    )

    violations: list[dict] = []
    for path in files:
        try:
            rel = str(path.relative_to(REPO_ROOT))
        except ValueError:
            rel = str(path.relative_to(audit_root))
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for lineno, line_text in enumerate(lines, start=1):
            matched_on_line: set[str] = set()
            for match in BENCHMARK_ID_PATTERN.finditer(line_text):
                tok = match.group(0)
                if tok not in matched_on_line:
                    matched_on_line.add(tok)
                    violations.append({
                        "file": rel,
                        "line": lineno,
                        "token": tok,
                        "source": "regex",
                        "context": line_text.strip()[:160],
                    })
            for tok in tokens:
                if tok in line_text and tok not in matched_on_line:
                    matched_on_line.add(tok)
                    violations.append({
                        "file": rel,
                        "line": lineno,
                        "token": tok,
                        "source": "token",
                        "context": line_text.strip()[:160],
                    })

    return {
        "ok": len(violations) == 0,
        "root": str(audit_root),
        "scanned_files": len(files),
        "token_count": len(tokens),
        "violations": violations,
    }


def add_audit_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--root", type=Path, default=None, help="Directory to audit (defaults to movie/).")
    parser.add_argument("--items", type=Path, default=None, help="Path to benchmark items.jsonl.")
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Path to benchmark directory.")
    parser.add_argument(
        "--extra-tokens-file",
        dest="extra_tokens_files",
        action="append",
        type=Path,
        default=None,
        help="Additional canary tokens file (JSON list/object or newline-delimited text).",
    )
    parser.add_argument("--json", action="store_true", help="Emit audit result as JSON.")
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Static genericity audit for movie/ source, prompts, schemas, and web assets.")
    return add_audit_arguments(parser)


def run_audit_cli(args: argparse.Namespace) -> int:
    report = scan_genericity(
        root=args.root,
        benchmark_dir=args.benchmark_dir,
        items_path=args.items,
        extra_tokens_files=args.extra_tokens_files,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        if report["ok"]:
            print(
                f"Genericity audit PASSED: scanned {report['scanned_files']} files "
                f"against {report['token_count']} tokens + ID pattern; 0 violations."
            )
        else:
            print(
                f"Genericity audit FAILED: {len(report['violations'])} violation(s) "
                f"across {report['scanned_files']} files:",
                file=sys.stderr,
            )
            for item in report["violations"]:
                print(f"  {item['file']}:{item['line']}: {item['token']!r} ({item['source']})", file=sys.stderr)
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_audit_cli(args)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
