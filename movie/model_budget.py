"""Per-segment, crash-safe budgets for geometry calls only.

Supply the old successful per-stage counts in segment-NN/model-baseline.json.
The build-first-world baseline covers initial construction and optional contour refinement.
Extend-world has its own historical baseline. Each group allows twice its baseline.
When no per-unit measurement is supplied, the environment and conservative measured defaults
in DEFAULTS are used, in that order. Local cache reads consume no allowance.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
import uuid


GROUP = {"build-first-world": "build-first-world", "geometry-contour": "build-first-world",
         "extend-world": "extend-world"}
DEFAULTS = {"build-first-world": (2567, "CODE_MOVIES_BOOTSTRAP_BASELINE_TOKENS"),
            "extend-world": (2522, "CODE_MOVIES_EXTEND_BASELINE_TOKENS")}
_unit_path = ContextVar("movie_model_budget_unit", default=None)


class ModelBudgetUnavailable(RuntimeError):
    """Only local reconstruction or cached evidence is available for this unit."""


@contextmanager
def unit(context):
    log = context.get("_validation_log") or context.get("_geometry_checkpoint")
    directory = Path(log).resolve().parent if log else None
    if directory and re.fullmatch(r"attempt-\d+", directory.name) and re.fullmatch(
            r"segment-\d+", directory.parent.name):
        directory = directory.parent
    token = _unit_path.set(directory)
    try:
        yield
    finally:
        _unit_path.reset(token)


def directory(agent):
    if _unit_path.get():
        return _unit_path.get()
    if agent.metrics_path:
        return agent.metrics_path.resolve().parent
    if not hasattr(agent, "_temporary_budget"):
        agent._temporary_budget = tempfile.TemporaryDirectory(prefix="movie-model-budget-")
    return Path(agent._temporary_budget.name)


def _baseline(directory, group):
    path = directory / "model-baseline.json"
    values = json.loads(path.read_text()) if path.exists() else {}
    default, variable = DEFAULTS[group]
    value = values.get(group, os.environ.get(variable, default))
    if type(value) is str and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or not 1 <= value <= (2**32 - 1) // 2:
        raise ValueError(f"Invalid historical token baseline for {group}")
    source = path.name if group in values else variable if variable in os.environ else "conservative-default"
    return value, source


def _write(path, data):
    """Publish a complete receipt or ledger and persist its directory entry before returning."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".model-budget-", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out, indent=2, ensure_ascii=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def _locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model-budget.json"
    with (directory / ".model-budget.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.is_file() else {"version": 1, "groups": {}}
        yield data
        _write(path, data)


def reserve(directory, stage):
    group = GROUP[stage]
    with _locked(directory) as ledger:
        groups = ledger["groups"]
        if group not in groups:
            baseline, source = _baseline(directory, group)
            groups[group] = {"baseline_tokens": baseline, "source": source, "limit": 2 * baseline,
                             "attempts": []}
        row = groups[group]
        # A crash after writing a provider receipt may have left a whole reservation held.
        for attempt in row["attempts"]:
            if attempt["status"] == "reserved":
                receipt = directory / "model-responses" / f"{attempt['stage']}-{attempt['id']}.json"
                if receipt.is_file():
                    _apply_receipt(attempt, json.loads(receipt.read_text()))
        if any(a.get("input_reserve_exceeded") for a in row["attempts"]):
            raise ModelBudgetUnavailable(f"{group}: provider exceeded its input reservation; local evidence only")
        # A measured default can be revised for an interrupted extension. Keep all charges
        # and never reopen user-defined caps or outstanding/uncertain requests.
        if (group == "extend-world" and row["source"] == "conservative-default"
                and row["baseline_tokens"] == 1086 and row["limit"] == 2172
                and all(a["status"] in ("metered", "not-submitted") for a in row["attempts"])
                and any("Atlas response status: incomplete" in a.get("error", "") for a in row["attempts"])):
            baseline, source = _baseline(directory, group)
            if source == "conservative-default" and baseline > row["baseline_tokens"]:
                row.update(previous_limit=row["limit"], limit=2 * baseline, baseline_tokens=baseline)
        remaining = row["limit"] - sum(a["charged"] for a in row["attempts"])
        if remaining < 256:
            raise ModelBudgetUnavailable(f"{group} token budget unavailable: {max(remaining, 0)} of {row['limit']} left")
        identifier = uuid.uuid4().hex
        row["attempts"].append({"id": identifier, "stage": stage, "allowance": remaining,
                                "charged": remaining, "status": "reserved"})
    return identifier, remaining


def _apply_receipt(row, receipt):
    usage = receipt.get("usage") or {}
    values = [usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")]
    if all(type(v) is int and v >= 0 for v in values) and values[2] == values[0] + values[1]:
        row.update(charged=values[2], status="metered", input_tokens=values[0], output_tokens=values[1])
        if values[2] > row["allowance"]:
            row["status"] = "provider-overrun"
    elif receipt.get("submitted") is False:
        row.update(charged=0, status="not-submitted")
    else:
        row["status"] = "unknown-charge"
    if isinstance(receipt.get("budget"), dict):
        row["estimate"] = receipt["budget"]
        reserved = receipt["budget"].get("input_reserved")
        if type(reserved) is int and row.get("input_tokens", 0) > reserved:
            row["input_reserve_exceeded"] = True
    if receipt.get("error"):
        row["error"] = str(receipt["error"])[:320]


def settle(directory, stage, identifier, receipt):
    """Unknown submission status retains its whole reservation across process death or timeout."""
    with _locked(directory) as ledger:
        group = ledger["groups"][GROUP[stage]]
        row = next(a for a in group["attempts"] if a["id"] == identifier)
        _apply_receipt(row, receipt)
    if row["status"] == "provider-overrun":
        raise RuntimeError(f"{stage}: provider usage exceeded its reserved allowance; unit is closed")


def request_key(stage, prompt, schema, images, detail, selected):
    """Bind reusable output to exactly the same geometry request and ordered visual evidence."""
    from hashlib import blake2s
    payload = json.dumps([stage, prompt, schema, detail, selected], ensure_ascii=False, sort_keys=True)
    key = blake2s(payload.encode(), digest_size=16)
    for path in images:
        key.update(blake2s(Path(path).read_bytes(), digest_size=16).digest())
    return key.hexdigest()


def complete_rows(raw):
    """Recover only syntactically complete strings from a truncated construction program."""
    if not isinstance(raw, str):
        return []
    opening = re.match(r'\s*\{\s*"lines"\s*:\s*\[\s*', raw)
    if not opening:
        return []
    remaining = raw[opening.end():].lstrip()
    rows = []
    decoder = json.JSONDecoder()
    while remaining.startswith('"'):
        try:
            row, end = decoder.raw_decode(remaining)
        except ValueError:
            break
        rows.append(row)
        remaining = remaining[end:].lstrip()
        if not remaining.startswith(","):
            break
        remaining = remaining[1:].lstrip()
    return rows


def archive(directory, stage, identifier, key, receipt, *, model="gemini-4-neon-low", effort="low"):
    if not receipt.get("usage") and not receipt.get("submitted"):
        return
    raw = receipt.get("raw_text")
    if raw and "result" not in receipt:
        try:
            complete = json.loads(raw)
        except ValueError:
            complete = None
        if isinstance(complete, dict):
            receipt.update(result=complete, recovered_prefix=True)
        elif stage == "build-first-world":
            lines = complete_rows(raw)
            if lines:
                receipt.update(result={"lines": lines}, recovered_prefix=True)
    folder = directory / "model-responses"
    folder.mkdir(exist_ok=True)
    path = folder / f"{stage}-{identifier}.json"
    _write(path, {**receipt, "stage": stage, "request_key": key,
                  "model": model, "effort": effort})


def replay(directory, stage, key):
    for path in sorted((directory / "model-responses").glob(f"{stage}-*.json"),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True):
        receipt = json.loads(path.read_text())
        if receipt.get("request_key") == key and isinstance(receipt.get("result"), dict):
            return receipt["result"]
    return None
