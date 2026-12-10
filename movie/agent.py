"""Drive the local Google harness CLI (Neon Gemini 4, low) and Connect RPC companion."""

from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid

from . import model_budget
from .stage_contracts import (
    AGENT_ROLES,
    STAGE_CONTRACTS,
    assert_pure_geometry_payload,
    role_for_stage,
    validate_retrieval_output,
)


MODEL = "gemini-4-neon-low"
REASONING_EFFORT = "low"
HARNESS = "antigravity-agentapi"
HARNESS_BIN = Path.home() / ".gemini/antigravity/bin/agentapi"
PACKAGE = Path(__file__).resolve().parent
SCHEMAS = PACKAGE / "schemas"
INSTRUCTIONS = PACKAGE / "instructions"
_ARG_MAX_SAFE_BYTES = 200_000
STAGE_TIMEOUTS = {
    "build-first-world": 1200,
    "review": 900,
    "prompt-refine": 300,
    "proxy-visual-review": 240,
    "mujoco-director": 300,
    "opening-camera-features": 900,
    "opening-composition": 900,
    "opening-landmarks": 900,
    "opening-photo-layers": 900,
    "opening-photo-integrity": 900,
}


class AgentError(RuntimeError):
    """A local Google harness invocation did not produce a usable result."""


CodexError = AgentError


class InvalidStructuredOutput(AgentError):
    """A completed model answer failed JSON parsing or local schema validation."""


class CodexUnavailable(AgentError):
    """The local Google harness was unavailable or exceeded the stage deadline."""


AgentUnavailable = CodexUnavailable


PART_COLUMNS = ("id", "parent_id", "shape", "position", "rotation", "size")
PART_FIELDS = frozenset(PART_COLUMNS)


def _schema(stage, with_opening=False):
    schema = json.loads((SCHEMAS / f"{stage}.json").read_text(encoding="utf-8"))
    if stage == "plan" and not with_opening:
        return schema
    shared = json.loads((SCHEMAS / "common.json").read_text(encoding="utf-8"))
    definitions = schema.setdefault("$defs", {})
    if stage == "plan":
        definitions["vector"] = shared["$defs"]["vector"]
        prepare = json.loads((SCHEMAS / "prepare.json").read_text(encoding="utf-8"))
        definitions["camera_key"] = prepare["$defs"]["camera_key"]
        schema["required"].append("opening")
        schema["properties"]["opening"] = {
            "type": "object", "additionalProperties": False, "required": ["description", "cameras"],
            "properties": {"description": {"type": "string"}, "cameras": {
                "type": "array", "items": {"type": "array", "items": {"$ref": "#/$defs/camera_key"}}
            }},
        }
    else:
        definitions.update(shared["$defs"])
    return schema


def _compact_world(world):
    """Encode repeated geometry field names once; keep legacy or extended records intact."""
    if not world.get("entities"):
        return world
    entities = []
    for entity in world["entities"]:
        item = dict(entity)
        joints = item.pop("articulations", [])
        if joints:
            item["joint_angles_degrees"] = {joint["part_id"]: joint["angle_degrees"] for joint in joints
                                           if joint["kind"] == "hinge"}
        parts = item.get("parts")
        if not parts or any(part.keys() != PART_FIELDS for part in parts):
            entities.append(item)
            continue
        item["part_rows"] = [[part[key] for key in PART_COLUMNS] for part in item.pop("parts")]
        entities.append(item)
    return {**world, "entities": entities}


def _prompt(stage, context):
    data = {key: value for key, value in context.items() if not key.startswith("_")}
    directions = (INSTRUCTIONS / f"{stage}.md").read_text(encoding="utf-8")
    if stage == "plan":
        rules = ("Return the requested JSON. Use English for visual prompts and preserve the story's "
                 "language for dialogue and on-screen text. Use zero-based frames at 24 FPS.")
        if data.pop("plan_opening", False):
            rules += (" For opening.description write a standalone finished frame-zero image prompt with "
                      "composition, pose, material, light and appearance. For opening.cameras return "
                      "one camera-key list per shot of the FIRST segment only, starting at its start_frame. "
                      "Use world meters, Y up, distinct position and target, vertical fov in degrees.")
    else:
        rules = (INSTRUCTIONS / "common.md").read_text(encoding="utf-8")
        rules += "\nInput part_rows are ordered [id,parent_id,shape,position,rotation,size]. Return named fields."
        if "world" in data:
            data["world"] = _compact_world(data["world"])
        for field in ("prior_plan", "plan"):
            if field in data and "setup" in data[field]:
                data[field] = {**data[field], "setup": _compact_world(data[field]["setup"])}
        if "segment" in data and "prepared_opening" in data["segment"]:
            data["segment"] = {k: v for k, v in data["segment"].items() if k != "prepared_opening"}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"{rules}\n\n{directions}\n\nInput data (JSON)\n{payload}"


def _validate(value, rule, definitions, location="$"):
    if "$ref" in rule:
        name = rule["$ref"].split("/")[-1]
        return _validate(value, definitions[name], definitions, location)
    if "anyOf" in rule:
        for option in rule["anyOf"]:
            try:
                _validate(value, option, definitions, location)
                return
            except ValueError:
                continue
        raise ValueError(f"{location} does not match any permitted type")

    expected = rule["type"]
    types = {
        "object": (dict,),
        "array": (list,),
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "null": (type(None),),
        "boolean": (bool,),
    }
    if type(value) not in types[expected]:
        raise ValueError(f"{location} must be {expected}")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{location} must be finite")
    if "enum" in rule and value not in rule["enum"]:
        raise ValueError(f"{location} is outside the permitted values")
    if expected == "string":
        if "minLength" in rule and len(value) < rule["minLength"]:
            raise ValueError(f"{location} must have length >= {rule['minLength']}")
        if "maxLength" in rule and len(value) > rule["maxLength"]:
            raise ValueError(f"{location} must have length <= {rule['maxLength']}")
    if expected == "object":
        properties = rule["properties"]
        missing = set(rule["required"]) - value.keys()
        extra = value.keys() - properties.keys()
        if missing or extra:
            raise ValueError(f"{location} has missing {sorted(missing)} or extra {sorted(extra)} fields")
        for key, item in value.items():
            _validate(item, properties[key], definitions, f"{location}.{key}")
    if expected == "array":
        if "minItems" in rule and len(value) < rule["minItems"]:
            raise ValueError(f"{location} must have at least {rule['minItems']} items")
        if "maxItems" in rule and len(value) > rule["maxItems"]:
            raise ValueError(f"{location} must have at most {rule['maxItems']} items")
        for index, item in enumerate(value):
            _validate(item, rule["items"], definitions, f"{location}[{index}]")


def _reject_constant(constant):
    raise ValueError(f"Nonfinite JSON number: {constant}")


def _extract_json(raw_text):
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise InvalidStructuredOutput("Harness returned an empty response.")
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
        try:
            data = json.loads(candidate, parse_constant=_reject_constant)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    try:
        data = json.loads(text, parse_constant=_reject_constant)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    decoder = json.JSONDecoder(parse_constant=_reject_constant)
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                data, _ = decoder.raw_decode(text, idx)
                if isinstance(data, dict):
                    return data
            except ValueError:
                continue
    raise InvalidStructuredOutput(f"Harness response did not contain a valid JSON object: {text[:240]}")


def _pid_alive(pid):
    if type(pid) is not int or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _normalize_ls_address(raw):
    value = str(raw or "").strip().rstrip("/")
    if not value:
        return ""
    if value.startswith(("http://", "https://")):
        return urlsplit(value).netloc
    return value


def _ls_base_url(ls_address):
    value = str(ls_address or "").strip().rstrip("/")
    if value.startswith(("http://", "https://")):
        return value
    return f"http://{value}"


def discover_harness_env(env=None):
    """Resolve ANTIGRAVITY_LS_ADDRESS, ANTIGRAVITY_CSRF_TOKEN, and ANTIGRAVITY_APP_DATA_DIR."""
    source = os.environ if env is None else env
    app_data_dir = str(source.get("ANTIGRAVITY_APP_DATA_DIR", "")).strip()
    if not app_data_dir:
        app_data_dir = str(Path.home() / ".gemini" / "antigravity")
    ls_address = _normalize_ls_address(source.get("ANTIGRAVITY_LS_ADDRESS", ""))
    csrf_token = str(source.get("ANTIGRAVITY_CSRF_TOKEN", "")).strip()

    if not ls_address:
        mock_ctrl = str(source.get("MOCK_AGENTAPI_CONTROL_URL", "")).strip()
        if mock_ctrl:
            ls_address = _normalize_ls_address(mock_ctrl)

    if not ls_address:
        daemon_dir = Path(app_data_dir) / "daemon"
        try:
            hub_files = sorted(
                daemon_dir.glob("hub_*.json"),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )
        except OSError:
            hub_files = []
        for hub_file in hub_files:
            try:
                data = json.loads(hub_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not _pid_alive(data.get("pid")):
                continue
            port = data.get("httpPort") or data.get("http_port") or data.get("port")
            hub_addr = _normalize_ls_address(
                data.get("ls_address") or data.get("address") or (f"127.0.0.1:{port}" if port else "")
            )
            hub_csrf = str(data.get("csrfToken") or data.get("csrf_token") or "").strip()
            if hub_addr:
                ls_address = hub_addr
                if not csrf_token and hub_csrf:
                    csrf_token = hub_csrf
                break

    return {
        "ls_address": ls_address,
        "csrf_token": csrf_token,
        "app_data_dir": app_data_dir,
    }


def _rpc_post(base_url, service_method, body, csrf_token, timeout=15):
    headers = {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
    }
    if csrf_token:
        headers["x-antigravity-csrf-token"] = csrf_token
        headers["x-codeium-csrf-token"] = csrf_token
    req = Request(
        f"{base_url}{service_method}",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_exc = None
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except (HTTPException, ConnectionResetError, BrokenPipeError, TimeoutError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(0.6 * (attempt + 1))
                continue
            raise
    raise last_exc


def _aggregate_generator_usage(meta):
    entries = meta.get("generatorMetadata") if isinstance(meta, dict) else None
    if not isinstance(entries, list):
        return None
    input_tokens = 0
    output_tokens = 0
    thinking_tokens = 0
    response_tokens = 0
    cache_read_tokens = 0
    models = set()
    counted = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        chat_model = entry.get("chatModel") if isinstance(entry.get("chatModel"), dict) else {}
        usage = chat_model.get("usage") if isinstance(chat_model.get("usage"), dict) else (
            entry.get("usage") if isinstance(entry.get("usage"), dict) else {}
        )
        if not usage and not chat_model.get("model"):
            continue
        counted = True
        input_tokens += int(usage.get("inputTokens") or usage.get("input_tokens") or 0)
        output_tokens += int(usage.get("outputTokens") or usage.get("output_tokens") or 0)
        thinking_tokens += int(usage.get("thinkingOutputTokens") or usage.get("thinking_output_tokens") or 0)
        response_tokens += int(usage.get("responseOutputTokens") or usage.get("response_output_tokens") or 0)
        cache_read_tokens += int(usage.get("cacheReadTokens") or usage.get("cache_read_tokens") or 0)
        model_id = usage.get("model") or chat_model.get("model")
        if model_id:
            models.add(str(model_id))
    if not counted:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_output_tokens": thinking_tokens,
        "response_output_tokens": response_tokens,
        "cache_read_tokens": cache_read_tokens,
        "total_tokens": input_tokens + output_tokens,
        "models": sorted(models),
    }


def _normalize_sync_usage(raw_usage):
    if not isinstance(raw_usage, dict):
        return None
    input_tokens = int(raw_usage.get("input_tokens") or raw_usage.get("inputTokens") or 0)
    output_tokens = int(raw_usage.get("output_tokens") or raw_usage.get("outputTokens") or 0)
    total = int(raw_usage.get("total_tokens") or raw_usage.get("totalTokens") or (input_tokens + output_tokens))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_output_tokens": int(raw_usage.get("thinking_output_tokens") or raw_usage.get("thinkingOutputTokens") or 0),
        "response_output_tokens": int(raw_usage.get("response_output_tokens") or raw_usage.get("responseOutputTokens") or output_tokens),
        "cache_read_tokens": int(raw_usage.get("cache_read_tokens") or raw_usage.get("cacheReadTokens") or 0),
        "total_tokens": total,
        "models": list(raw_usage.get("models") or []),
    }


def _extract_planner_response(steps):
    last_error = None
    for step in reversed(steps):
        if not isinstance(step, dict):
            continue
        if step.get("status") == "CORTEX_STEP_STATUS_ERROR" and last_error is None:
            err = step.get("error") or step.get("errorMessage") or step.get("status")
            if err:
                last_error = str(err)
        step_type = step.get("type", "")
        if step_type == "CORTEX_STEP_TYPE_PLANNER_RESPONSE" or "plannerResponse" in step:
            pr = step.get("plannerResponse") if isinstance(step.get("plannerResponse"), dict) else {}
            text = pr.get("modifiedResponse") or pr.get("response") or ""
            if isinstance(text, str) and text.strip():
                return text, last_error
        if isinstance(step.get("response"), str) and step["response"].strip():
            return step["response"], last_error
    return "", last_error


class GoogleHarnessAgent:
    ROLES = AGENT_ROLES
    STAGE_CONTRACTS = STAGE_CONTRACTS

    @staticmethod
    def role_for_stage(stage):
        return role_for_stage(stage)

    def __init__(
        self,
        binary=None,
        timeout=600,
        *,
        metrics_path=None,
        min_clip_seconds=4,
        model=MODEL,
        reasoning_effort=REASONING_EFFORT,
        poll_interval=0.5,
    ):
        config = Path.home() / ".config/code-for-movies/agent.json"
        settings = {}
        try:
            if config.is_file():
                loaded = json.loads(config.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    settings = loaded
        except (OSError, ValueError):
            settings = {}
        executable = (
            binary
            or os.environ.get("CODE_MOVIES_AGENTAPI_BIN")
            or os.environ.get("CODE_MOVIES_AGENT_BIN")
            or settings.get("agentapi_binary")
            or (Path.home() / ".gemini/antigravity/bin/agentapi")
        )
        exe_str = os.fspath(executable)
        if os.sep in exe_str or Path(exe_str).expanduser().exists():
            self.binary = str(Path(exe_str).expanduser().resolve())
        else:
            self.binary = shutil.which(exe_str) or str(Path(exe_str).expanduser().resolve())
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.budget = os.environ.get("CODE_MOVIES_EVIDENCE", settings.get("evidence", "lean"))
        self.detail = os.environ.get("CODE_MOVIES_IMAGE_DETAIL", settings.get("image_detail", "auto"))
        self.metrics_path = Path(metrics_path) if metrics_path else None
        self.min_clip_seconds = min_clip_seconds

    def plan(self, story):
        from .story_agent import plan
        return plan(self, story)

    def plan_with_opening(self, story):
        from .story_agent import plan
        return plan(self, story, with_opening=True)

    def retrieve(self, *args, **kwargs):
        from .reference_agent import retrieve
        return validate_retrieval_output(retrieve(self, *args, **kwargs))

    def prepare(self, context, images=()):
        segment = context["segment"]
        opening = segment.get("prepared_opening")
        enforce_pure = not context.get("allow_legacy")
        if (context.get("initial") and opening and not context.get("reference_candidates")
                and not context.get("validation_error") and len(opening["cameras"]) == len(segment["shots"])):
            result = {
                "duration": segment["duration"], "prompt": segment["prompt"],
                "opening_frame": {"description": opening["description"], "reference_ids": []},
                "references": [], "setup": {"scenes": [], "entities": [], "connections": []},
                "shots": [{**shot, "camera": keys, "tracks": []}
                          for shot, keys in zip(segment["shots"], opening["cameras"])],
            }
            if enforce_pure:
                assert_pure_geometry_payload(result["setup"], label="Prepared setup")
            return result
        if (not context.get("initial") and "retrieval" in context
                and not context.get("rebuild_from_footage")):
            from .build_agent import prepare
            with model_budget.unit(context):
                result = prepare(self, context, images)
            if enforce_pure:
                assert_pure_geometry_payload(result.get("setup"), label="Prepared setup")
            return result
        result = self._ask("prepare", context, images)
        if enforce_pure:
            assert_pure_geometry_payload(result.get("setup"), label="Prepared setup")
        return result

    def compare_opening(self, guide, candidate, anchors):
        from .opening_alignment import compare
        return compare(self, guide, candidate, anchors)

    def refine_prompt(self, prompt, schema, images):
        return self._request("prompt-refine", prompt, schema, images, "auto")

    def review_proxy_visual(self, prompt, schema, images):
        return self._request("proxy-visual-review", prompt, schema, images, "high")

    def direct_mujoco_scene(self, prompt, schema, images):
        return self._request("mujoco-director", prompt, schema, images, "high")

    def review(self, context, images=()):
        from . import review_delta, spatial_review, visual_verdict
        from .media import compact_review_evidence, verify_extra_cuts
        if not context["has_proxy"] and not context["world"]["scenes"] and not context["world"]["entities"]:
            from .bootstrap_agent import reconstruct
            with model_budget.unit(context):
                return reconstruct(self, context, images)
        source = Path(images[0]).parent if images else None

        def compare(stage, prompt, schema, data, attachments, detail):
            checkpoints = spatial_review.checkpoints(data, source)
            schema["properties"]["alignment"] = spatial_review.schema()
            schema["required"].append("alignment")
            rules = (INSTRUCTIONS / "spatial-review.md").read_text(encoding="utf-8")
            prompt += "\n" + rules + json.dumps({"spatial_checks": checkpoints})
            response = self._request(stage, prompt, schema, attachments, detail)
            alignment = response.pop("alignment")
            return response, alignment, checkpoints
        if review_delta.eligible(context):
            with tempfile.TemporaryDirectory(prefix="white-model-evidence-") as folder:
                compact, sheets = compact_review_evidence(context, images, folder, budget=self.budget)
                if compact is not context:
                    provisional = review_delta.proposed_prop(compact)
                    if provisional:
                        detail = visual_verdict.prop_sheet(compact, Path(images[0]).parent, folder)
                        if detail:
                            sheets = [*sheets, detail]
                    verdict, alignment, checkpoints = compare("review-verdict", visual_verdict.prompt(compact),
                        visual_verdict.schema(with_prop=bool(provisional)), compact, sheets, self.detail)
                    if ["deep"] not in verdict["extra"] and verdict.get("prop", {}).get("status") != "ambiguous":
                        film = Path(images[0]).parent.parent / "video.mp4"
                        proposed = verdict["cuts"]
                        confirmed, extra = verify_extra_cuts(
                            film, proposed, compact["evidence"]["detected_cut_candidates"])
                        review = visual_verdict.expand({**verdict, "cuts": confirmed}, compact,
                                                      verified_cuts=confirmed)
                        review["native_evidence"] = {"sampled_frames": compact["evidence"]["sampled_frames"],
                                                     "proposed_cuts": proposed, "verified_extra_cuts": extra}
                        if provisional:
                            review["native_evidence"]["proposed_prop"] = {"id":provisional["id"],**verdict["prop"]}
                        return spatial_review.apply(review, alignment, checkpoints)
        if context["has_proxy"]:
            review, alignment, checkpoints = compare("review", _prompt("review", context), _schema("review"),
                                                    context, images, "auto")
            return spatial_review.apply(review, alignment, checkpoints)
        return self._ask("review", context, images)

    def _ask(self, stage, context, images=()):
        schema = _schema(stage, context.get("plan_opening", False))
        return self._request(stage, _prompt(stage, context), schema, images, "auto")

    def _wrap_prompt(self, stage, prompt, schema, staged_images, detail):
        schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        lines = [
            f"Stage: {stage}",
            "",
            "HARNESS EXECUTION CONTRACT (STRICT):",
            "- You are running in a read-only structured-inference stage.",
            "- NEVER create, edit, modify, or delete any file in any directory.",
            "- NEVER execute shell commands, scripts, or network calls.",
            "- NEVER read workspace source code or unrelated files.",
        ]
        if staged_images:
            lines.append(f"- Requested visual inspection detail: {detail}.")
            has_video = any(p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv") for p in staged_images)
            lines.append("- Attached Staged Media (1-based index -> exact path for read_file):")
            for idx, staged_path in enumerate(staged_images, 1):
                tag = "Video" if staged_path.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv") else "Image"
                lines.append(f"  [{tag} {idx}] {staged_path}")
            if has_video:
                lines.append(
                    "- Before answering, you MUST inspect EVERY listed [Video N] and [Image N] file above using `read_file` "
                    "(and ONLY those staged paths). Watch the full rendered video from start to end to verify real continuous "
                    "motion, physics realism, object shapes, and script fidelity; use any labeled strip image for exact 0-based "
                    "frame indices. Treat observed pixels/motion via `read_file` as ground truth; never guess unseen frames."
                )
            else:
                lines.append(
                    "- Before answering, you MUST inspect EVERY listed [Image N] file above using `read_file` "
                    "(and ONLY those staged paths). Treat pixels observed via `read_file` as ground truth; "
                    "never guess or hallucinate unseen frames."
                )
        else:
            lines.append("- No external media files are attached for this stage; do NOT call `read_file` or any other tools.")

        lines.extend([
            "",
            "STAGE TASK & INPUT:",
            prompt,
            "",
            "REQUIRED OUTPUT JSON SCHEMA:",
            schema_json,
            "",
            "SELF-CHECK & OUTPUT RULES:",
            "- Before emitting your answer, verify: (a) all required keys exist and no extra keys exist; "
            "(b) all values satisfy exact types, enums, finite numbers, minLength/minItems/maxItems, "
            "0-based 24 FPS frame bounds, and stage coordinate units; (c) every cited ID and frame exists in input.",
            "- Output ONLY the single valid JSON object matching the schema. Do NOT wrap in markdown code fences "
            "and do NOT include prose, tool summaries, or explanations before or after the JSON.",
        ])
        return "\n".join(lines)

    def _stage_timeout(self, stage):
        if self.timeout < 600:
            return self.timeout
        return max(self.timeout, STAGE_TIMEOUTS.get(stage, self.timeout))

    def _invoke_once(self, stage, prompt, schema, images, detail):
        env_info = discover_harness_env()
        ls_address = env_info["ls_address"]
        csrf_token = env_info["csrf_token"]
        app_data_dir = env_info["app_data_dir"]
        stage_timeout = self._stage_timeout(stage)

        stage_root = Path(app_data_dir) / "scratch" / "code-for-movies-stage"
        stage_dir = stage_root / uuid.uuid4().hex
        staged_images = []
        conv_id = None
        finished = False
        started = time.monotonic()
        exit_code = None
        usage = None
        raw_text = ""

        try:
            stage_dir.mkdir(parents=True, exist_ok=True)
            for idx, path in enumerate(images, 1):
                src = Path(path).resolve(strict=True)
                ext = src.suffix.lower() or ".bin"
                dst = stage_dir / f"img_{idx:02d}{ext}"
                shutil.copy2(src, dst)
                staged_images.append(dst)

            wrapped_prompt = self._wrap_prompt(stage, prompt, schema, staged_images, detail)
            if len(wrapped_prompt.encode("utf-8")) > _ARG_MAX_SAFE_BYTES:
                prompt_file = stage_dir / "prompt_input.txt"
                prompt_file.write_text(wrapped_prompt, encoding="utf-8")
                cli_prompt = (
                    f"Stage: {stage}\n"
                    f"Read the full stage prompt and schema from {prompt_file} using `read_file` "
                    "(and any [Image N] files listed inside it), then output ONLY the single valid JSON object."
                )
            else:
                cli_prompt = wrapped_prompt

            sub_env = os.environ.copy()
            if ls_address:
                sub_env["ANTIGRAVITY_LS_ADDRESS"] = ls_address
            if csrf_token:
                sub_env["ANTIGRAVITY_CSRF_TOKEN"] = csrf_token
            if app_data_dir:
                sub_env["ANTIGRAVITY_APP_DATA_DIR"] = app_data_dir

            stage_model = "pro" if stage == "build-first-world" else self.model
            stage_effort = "high" if stage == "build-first-world" else self.reasoning_effort
            cmd = [
                self.binary,
                "new-conversation",
                f"--model={stage_model}",
                f"--title=code-for-movies:{stage}",
                cli_prompt,
            ]
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    env=sub_env,
                    timeout=stage_timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise CodexUnavailable(f"Harness {stage} exceeded {stage_timeout}s") from exc
            except OSError as exc:
                raise CodexError(f"Harness {stage} I/O error: {exc.strerror or exc}") from exc

            exit_code = result.returncode
            if result.returncode != 0:
                reason = (result.stderr or result.stdout or "").strip()[-600:]
                raise CodexError(f"Harness {stage} failed: {reason}")

            stdout_text = (result.stdout or "").strip()
            if not stdout_text:
                raise CodexError(f"Harness {stage} returned empty CLI output.")
            try:
                cli_reply = json.loads(stdout_text, parse_constant=_reject_constant)
            except ValueError as exc:
                raise CodexError(f"Invalid harness CLI JSON for {stage}: {exc}") from exc
            if not isinstance(cli_reply, dict):
                raise CodexError(f"Invalid harness CLI receipt for {stage}: expected JSON object")

            resp_obj = cli_reply.get("response") if isinstance(cli_reply.get("response"), dict) else {}
            new_conv = resp_obj.get("newConversation") if isinstance(resp_obj.get("newConversation"), dict) else {}
            conv_id = (
                new_conv.get("conversationId")
                or cli_reply.get("conversationId")
                or resp_obj.get("conversationId")
            )

            # Synchronous completion path (e.g., mock_agentapi.py)
            if resp_obj.get("status") == "completed" and "output" in resp_obj:
                raw_text = str(resp_obj.get("output") or "")
                usage = _normalize_sync_usage(resp_obj.get("usage"))
                finished = True
            else:
                if not conv_id:
                    raise CodexError(f"Harness {stage} CLI output missing conversationId.")
                if not ls_address:
                    raise CodexUnavailable(
                        f"Harness {stage} could not discover ANTIGRAVITY_LS_ADDRESS for polling."
                    )
                base_url = _ls_base_url(ls_address)
                deadline = started + stage_timeout
                steps = []
                conv_data = {}
                use_steps_only = False

                while True:
                    is_idle = False
                    if not use_steps_only:
                        try:
                            conv_data = _rpc_post(
                                base_url,
                                "/product.v1.ConversationService/GetConversation",
                                {"conversationId": conv_id},
                                csrf_token,
                            )
                            run_state = (conv_data.get("state") or {}).get("runState")
                            status_val = conv_data.get("status")
                            is_idle = (run_state == "RUN_STATE_IDLE") or (status_val == "COMPLETED")
                        except HTTPError as exc:
                            if exc.code == 404:
                                use_steps_only = True
                            else:
                                raise CodexError(
                                    f"Harness {stage} GetConversation HTTP {exc.code}: {exc.reason}"
                                ) from exc
                        except URLError as exc:
                            raise CodexUnavailable(
                                f"Harness {stage} lost connection to language_server: {exc.reason}"
                            ) from exc

                    try:
                        steps_resp = _rpc_post(
                            base_url,
                            "/exa.language_server_pb.LanguageServerService/GetCascadeTrajectorySteps",
                            {"cascadeId": conv_id},
                            csrf_token,
                        )
                    except HTTPError as exc:
                        if exc.code == 404 and not use_steps_only:
                            steps_resp = {}
                        else:
                            raise CodexError(
                                f"Harness {stage} GetCascadeTrajectorySteps HTTP {exc.code}: {exc.reason}"
                            ) from exc
                    except URLError as exc:
                        raise CodexUnavailable(
                            f"Harness {stage} lost connection reading trajectory steps: {exc.reason}"
                        ) from exc

                    steps = (
                        steps_resp.get("steps")
                        or (steps_resp.get("trajectory") or {}).get("steps")
                        or []
                    )
                    for step in steps:
                        if isinstance(step, dict) and step.get("status") == "CORTEX_STEP_STATUS_WAITING":
                            raise CodexError(
                                f"Harness {stage} stalled waiting for interaction: "
                                f"{step.get('requestedInteraction') or step.get('type')}"
                            )

                    if use_steps_only and steps_resp.get("status") == "COMPLETED":
                        is_idle = True
                        conv_data = steps_resp

                    if is_idle:
                        finished = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        partial_text, _ = _extract_planner_response(steps)
                        if partial_text:
                            try:
                                _extract_json(partial_text)
                                finished = True
                                break
                            except InvalidStructuredOutput:
                                if stage == "build-first-world":
                                    recovered_lines = model_budget.complete_rows(partial_text)
                                    if (
                                        recovered_lines
                                        and any(r.startswith("S ") for r in recovered_lines)
                                        and any(r.startswith("E ") for r in recovered_lines)
                                        and any(r.startswith("V ") for r in recovered_lines)
                                    ):
                                        finished = True
                                        break
                        raise CodexUnavailable(f"Harness {stage} exceeded {stage_timeout}s")
                    time.sleep(min(self.poll_interval, remaining))

                raw_text, step_error = _extract_planner_response(steps)
                if stage == "build-first-world" and raw_text:
                    try:
                        _extract_json(raw_text)
                    except InvalidStructuredOutput:
                        recovered_lines = model_budget.complete_rows(raw_text)
                        if (
                            recovered_lines
                            and any(r.startswith("S ") for r in recovered_lines)
                            and any(r.startswith("E ") for r in recovered_lines)
                            and any(r.startswith("V ") for r in recovered_lines)
                        ):
                            raw_text = json.dumps({"lines": recovered_lines}, ensure_ascii=False)
                if not raw_text and isinstance(conv_data, dict):
                    raw_text = str(conv_data.get("output") or conv_data.get("text") or "")

                try:
                    meta = _rpc_post(
                        base_url,
                        "/exa.language_server_pb.LanguageServerService/GetCascadeTrajectoryGeneratorMetadata",
                        {"cascadeId": conv_id},
                        csrf_token,
                    )
                    usage = _aggregate_generator_usage(meta)
                    if usage is None and isinstance(meta.get("usage"), dict):
                        usage = _normalize_sync_usage(meta.get("usage"))
                except (HTTPError, URLError, ValueError):
                    usage = None

                if not raw_text:
                    if step_error:
                        raise CodexError(f"Harness {stage} failed with cascade error: {step_error}")
                    raise InvalidStructuredOutput(f"Harness {stage} produced no planner response.")

            try:
                data = _extract_json(raw_text)
                try:
                    _validate(data, schema, schema.get("$defs", {}))
                except ValueError as exc:
                    raise InvalidStructuredOutput(f"Invalid harness {stage} result: {exc}") from exc
            except InvalidStructuredOutput as exc:
                exc.usage = usage
                exc.raw_text = raw_text
                raise
            return data, usage, raw_text
        finally:
            if conv_id and ls_address:
                base_url = _ls_base_url(ls_address)
                if not finished:
                    try:
                        _rpc_post(
                            base_url,
                            "/exa.language_server_pb.LanguageServerService/CancelCascadeInvocation",
                            {"cascadeId": conv_id},
                            csrf_token,
                            timeout=5,
                        )
                    except (HTTPError, URLError, OSError, ValueError):
                        pass
                try:
                    _rpc_post(
                        base_url,
                        "/product.v1.ConversationService/DeleteConversation",
                        {"conversationId": conv_id},
                        csrf_token,
                        timeout=5,
                    )
                except (HTTPError, URLError, OSError, ValueError):
                    pass
            shutil.rmtree(stage_dir, ignore_errors=True)
            if self.metrics_path:
                row = {
                    "stage": stage,
                    "harness": HARNESS,
                    "model": locals().get("stage_model", self.model),
                    "reasoning_effort": locals().get("stage_effort", self.reasoning_effort),
                    "effort": locals().get("stage_effort", self.reasoning_effort),
                    "images": len(images),
                    "detail": detail,
                    "seconds": round(time.monotonic() - started, 3),
                    "exit": exit_code,
                    "conversation_id": conv_id,
                    "usage": usage,
                }
                self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
                with self.metrics_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row) + "\n")

    def _request(self, stage, prompt, schema, images, detail):
        geometry = stage in model_budget.GROUP
        detail_images = []
        folder = None
        key = None
        reservation = None
        mode = os.environ.get("CODE_MOVIES_MODEL_BUDGET_MODE", "harness")

        if geometry:
            if stage == "build-first-world":
                detail_images = [i for i, path in enumerate(images, 1) if Path(path).name == "first-detail.jpg"]
            folder = model_budget.directory(self)
            key = model_budget.request_key(stage, prompt, schema, images, detail, detail_images)
            cached = model_budget.replay(folder, stage, key)
            if cached is not None:
                try:
                    _validate(cached, schema, schema.get("$defs", {}))
                except ValueError:
                    pass
                else:
                    return cached
            if mode not in ("harness", "unlimited", "conservative", "verified"):
                raise CodexError(f"Unknown model budget mode {mode!r}")
            if mode == "verified":
                raise model_budget.ModelBudgetUnavailable(
                    f"{stage}: verified-only mode requires exact provider input metering; "
                    "no pre-counter is available for this model. No generation was submitted."
                )
            if mode == "conservative":
                reservation, _ = model_budget.reserve(folder, stage)

        attempt_prompt = prompt
        last_exc = None
        last_usage = None
        last_raw = ""

        def _merge_usage(acc, cur):
            if not isinstance(cur, dict):
                return acc
            if acc is None:
                return dict(cur)
            merged = dict(acc)
            for k in ("input_tokens", "output_tokens", "thinking_output_tokens",
                      "response_output_tokens", "cache_read_tokens", "total_tokens"):
                merged[k] = int(merged.get(k) or 0) + int(cur.get(k) or 0)
            merged["models"] = sorted(set(merged.get("models") or []) | set(cur.get("models") or []))
            return merged

        try:
            for attempt in range(2):
                try:
                    data, step_usage, last_raw = self._invoke_once(stage, attempt_prompt, schema, images, detail)
                    last_usage = _merge_usage(last_usage, step_usage)
                    if geometry and folder is not None:
                        archive_id = reservation or uuid.uuid4().hex
                        model_budget.archive(
                            folder,
                            stage,
                            archive_id,
                            key,
                            {"submitted": True, "result": data, "usage": last_usage},
                            model=self.model,
                            effort=self.reasoning_effort,
                        )
                    return data
                except InvalidStructuredOutput as exc:
                    last_exc = exc
                    last_usage = _merge_usage(last_usage, getattr(exc, "usage", None))
                    last_raw = getattr(exc, "raw_text", "") or last_raw
                    if attempt == 0:
                        attempt_prompt = (
                            f"{prompt}\n\n"
                            f"Previous response failed JSON/schema validation: {exc}. "
                            "Return ONLY the corrected single valid JSON object matching the schema."
                        )
                        continue
                    if geometry and folder is not None and last_raw:
                        archive_id = reservation or uuid.uuid4().hex
                        model_budget.archive(
                            folder,
                            stage,
                            archive_id,
                            key,
                            {"submitted": True, "raw_text": last_raw, "usage": last_usage, "error": str(exc)},
                            model=self.model,
                            effort=self.reasoning_effort,
                        )
                    raise
            raise last_exc
        finally:
            if reservation and folder is not None:
                receipt = {"submitted": True, "usage": last_usage} if last_usage else {}
                model_budget.settle(folder, stage, reservation, receipt)


HarnessAgent = GoogleHarnessAgent
CodexAgent = GoogleHarnessAgent
