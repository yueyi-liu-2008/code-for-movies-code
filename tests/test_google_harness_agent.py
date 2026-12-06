from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image

from e2e.harness.mock_agentapi import MockAgentAPIServer
from movie import agent as agent_mod
from movie.agent import (
    AgentError,
    CodexAgent,
    CodexError,
    CodexUnavailable,
    GoogleHarnessAgent,
    HarnessAgent,
    InvalidStructuredOutput,
    MODEL,
    PART_COLUMNS,
    REASONING_EFFORT,
    _compact_world,
    _prompt,
    _schema,
    _validate,
    discover_harness_env,
)


class GoogleHarnessAgentTests(unittest.TestCase):
    def test_aliases_constants_and_legacy_config_isolation(self):
        self.assertIs(HarnessAgent, GoogleHarnessAgent)
        self.assertIs(CodexAgent, GoogleHarnessAgent)
        self.assertIs(CodexError, AgentError)
        self.assertTrue(issubclass(InvalidStructuredOutput, AgentError))
        self.assertTrue(issubclass(CodexUnavailable, AgentError))
        self.assertEqual(MODEL, "gemini-4-neon-low")
        self.assertEqual(REASONING_EFFORT, "low")
        self.assertTrue(callable(_compact_world))
        self.assertTrue(callable(_schema))
        self.assertTrue(callable(_prompt))
        self.assertEqual(len(PART_COLUMNS), 6)

        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            cfg = home / ".config" / "code-for-movies" / "agent.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(json.dumps({"native_binary": "/bad/codex-white-model"}), encoding="utf-8")
            with patch("pathlib.Path.home", return_value=home), patch.dict(os.environ, {}, clear=True):
                instance = GoogleHarnessAgent()
                self.assertNotIn("codex-white-model", instance.binary)
                self.assertEqual(instance.binary, str((home / ".gemini/antigravity/bin/agentapi").resolve()))

            with patch("pathlib.Path.home", return_value=home), \
                    patch.dict(os.environ, {"CODE_MOVIES_AGENT_BIN": "/custom/agentapi"}, clear=True):
                instance = GoogleHarnessAgent()
                self.assertEqual(instance.binary, "/custom/agentapi")

    def test_validate_enforces_min_length_and_array_bounds(self):
        rule = {
            "type": "object",
            "required": ["name", "tags"],
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string", "minLength": 2},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
            },
        }
        _validate({"name": "ok", "tags": ["a", "b"]}, rule, {})
        with self.assertRaisesRegex(ValueError, "length >="):
            _validate({"name": "x", "tags": ["a", "b"]}, rule, {})
        with self.assertRaisesRegex(ValueError, "at least 2"):
            _validate({"name": "ok", "tags": ["a"]}, rule, {})
        with self.assertRaisesRegex(ValueError, "at most 3"):
            _validate({"name": "ok", "tags": ["a", "b", "c", "d"]}, rule, {})

    def test_hub_discovery_prefers_newest_live_pid_and_supports_both_schemas(self):
        with tempfile.TemporaryDirectory() as td:
            app_dir = Path(td) / ".gemini" / "antigravity"
            daemon = app_dir / "daemon"
            daemon.mkdir(parents=True)
            stale = daemon / "hub_11111.json"
            stale.write_text(json.dumps({"pid": 99999999, "httpPort": 11111, "csrfToken": "dead"}))
            live = daemon / "hub_61384.json"
            live.write_text(json.dumps({
                "pid": os.getpid(),
                "httpPort": 61384,
                "csrfToken": "live-csrf",
            }))
            env = {"ANTIGRAVITY_APP_DATA_DIR": str(app_dir)}
            with patch("movie.agent._pid_alive", side_effect=lambda p: p == os.getpid()):
                info = discover_harness_env(env)
            self.assertEqual(info["ls_address"], "127.0.0.1:61384")
            self.assertEqual(info["csrf_token"], "live-csrf")
            self.assertEqual(info["app_data_dir"], str(app_dir))

    def test_async_connect_rpc_polling_staging_metadata_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app_dir = root / "appdata"
            img_path = root / "sample.png"
            Image.new("RGB", (64, 64), "red").save(img_path)

            state = {
                "polls": 0,
                "deleted": [],
                "cancelled": [],
                "staged_seen": [],
                "cmd_args": [],
            }

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                    if self.path.endswith("/GetConversation"):
                        state["polls"] += 1
                        run_state = "RUN_STATE_RUNNING" if state["polls"] == 1 else "RUN_STATE_IDLE"
                        resp = {"state": {"runState": run_state}}
                    elif self.path.endswith("/GetCascadeTrajectorySteps"):
                        resp = {
                            "steps": [
                                {"type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE", "status": "CORTEX_STEP_STATUS_DONE",
                                 "plannerResponse": {"response": ""}},
                                {"type": "CORTEX_STEP_TYPE_VIEW_FILE", "status": "CORTEX_STEP_STATUS_DONE"},
                                {"type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE", "status": "CORTEX_STEP_STATUS_DONE",
                                 "plannerResponse": {"modifiedResponse": '```json\n{"ok": true, "label": "red"}\n```'}},
                            ]
                        }
                    elif self.path.endswith("/GetCascadeTrajectoryGeneratorMetadata"):
                        resp = {
                            "generatorMetadata": [
                                {"chatModel": {"model": "MODEL_PLACEHOLDER_M532",
                                               "usage": {"inputTokens": "1000", "outputTokens": "50",
                                                         "thinkingOutputTokens": "40", "responseOutputTokens": "10",
                                                         "model": "MODEL_PLACEHOLDER_M532"}}},
                                {"chatModel": {"model": "MODEL_PLACEHOLDER_M532",
                                               "usage": {"inputTokens": "200", "outputTokens": "30",
                                                         "thinkingOutputTokens": "20", "responseOutputTokens": "10",
                                                         "cacheReadTokens": "900"}}},
                            ]
                        }
                    elif self.path.endswith("/DeleteConversation"):
                        state["deleted"].append(body.get("conversationId"))
                        resp = {}
                    elif self.path.endswith("/CancelCascadeInvocation"):
                        state["cancelled"].append(body.get("cascadeId"))
                        resp = {}
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))

            addr = f"127.0.0.1:{srv.server_address[1]}"

            def fake_run(cmd, **kwargs):
                state["cmd_args"] = cmd
                # Verify staged copy exists (not symlink) during invocation
                stage_base = app_dir / "scratch" / "code-for-movies-stage"
                staged_files = list(stage_base.glob("*/img_01.png"))
                self.assertEqual(len(staged_files), 1)
                self.assertFalse(staged_files[0].is_symlink())
                state["staged_seen"] = [str(staged_files[0])]
                self.assertIn(f"[Image 1] {staged_files[0]}", cmd[-1])
                return CompletedProcess(cmd, 0, json.dumps({"response": {"newConversation": {"conversationId": "cid-42"}}}), "")

            schema = {
                "type": "object",
                "required": ["ok", "label"],
                "additionalProperties": False,
                "properties": {"ok": {"type": "boolean"}, "label": {"type": "string", "minLength": 1}},
            }
            metrics = root / "agent-usage.jsonl"
            agent = GoogleHarnessAgent(binary="/mock/agentapi", metrics_path=metrics, poll_interval=0.01)
            with patch.dict(os.environ, {
                "ANTIGRAVITY_LS_ADDRESS": addr,
                "ANTIGRAVITY_CSRF_TOKEN": "csrf-xyz",
                "ANTIGRAVITY_APP_DATA_DIR": str(app_dir),
            }), patch("movie.agent.subprocess.run", side_effect=fake_run):
                result = agent._request("review-verdict", "Inspect image.", schema, [img_path], "high")

            self.assertEqual(result, {"ok": True, "label": "red"})
            self.assertEqual(state["deleted"], ["cid-42"])
            self.assertEqual(state["cancelled"], [])
            self.assertNotIn("--profile=geometry", state["cmd_args"])
            self.assertNotIn("--schema", state["cmd_args"])
            self.assertEqual(list((app_dir / "scratch" / "code-for-movies-stage").iterdir()), [])

            rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["harness"], "antigravity-agentapi")
            self.assertEqual(row["model"], "gemini-4-neon-low")
            self.assertEqual(row["reasoning_effort"], "low")
            self.assertEqual(row["usage"]["input_tokens"], 1200)
            self.assertEqual(row["usage"]["output_tokens"], 80)
            self.assertEqual(row["usage"]["thinking_output_tokens"], 60)
            self.assertEqual(row["usage"]["cache_read_tokens"], 900)
            self.assertEqual(row["usage"]["total_tokens"], 1280)
            self.assertEqual(row["usage"]["models"], ["MODEL_PLACEHOLDER_M532"])

    def test_waiting_step_fails_fast_and_cleans_up_conversation_and_stage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app_dir = root / "appdata"
            img_path = root / "frame.png"
            Image.new("RGB", (32, 32), "blue").save(img_path)

            events = {"cancelled": [], "deleted": []}

            class WaitingHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                    if self.path.endswith("/GetConversation"):
                        resp = {"state": {"runState": "RUN_STATE_RUNNING"}}
                    elif self.path.endswith("/GetCascadeTrajectorySteps"):
                        resp = {"steps": [{"type": "CORTEX_STEP_TYPE_GENERIC",
                                           "status": "CORTEX_STEP_STATUS_WAITING",
                                           "requestedInteraction": {"type": "TYPE_DEFAULT_FALLBACK"}}]}
                    elif self.path.endswith("/CancelCascadeInvocation"):
                        events["cancelled"].append(body.get("cascadeId"))
                        resp = {}
                    elif self.path.endswith("/DeleteConversation"):
                        events["deleted"].append(body.get("conversationId"))
                        resp = {}
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), WaitingHandler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))

            addr = f"127.0.0.1:{srv.server_address[1]}"
            agent = GoogleHarnessAgent(binary="/mock/agentapi", timeout=30, poll_interval=0.01)
            with patch.dict(os.environ, {
                "ANTIGRAVITY_LS_ADDRESS": addr,
                "ANTIGRAVITY_CSRF_TOKEN": "csrf-xyz",
                "ANTIGRAVITY_APP_DATA_DIR": str(app_dir),
            }), patch(
                "movie.agent.subprocess.run",
                return_value=CompletedProcess([], 0, json.dumps({"response": {"newConversation": {"conversationId": "cid-wait"}}}), ""),
            ):
                with self.assertRaisesRegex(CodexError, "stalled waiting for interaction"):
                    agent._request("review", "Check image.", {"type": "object", "properties": {}, "required": []}, [img_path], "high")

            self.assertEqual(events["cancelled"], ["cid-wait"])
            self.assertEqual(events["deleted"], ["cid-wait"])
            self.assertEqual(list((app_dir / "scratch" / "code-for-movies-stage").iterdir()), [])

    def test_mock_agentapi_end_to_end_compatibility(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            bin_dir = root / "bin"
            img_path = root / "sheet.jpg"
            Image.new("RGB", (64, 64), "green").save(img_path)

            with MockAgentAPIServer(home, bin_dir, require_csrf=True) as mock_srv:
                usage_path = root / "agent-usage.jsonl"
                env_patch = {
                    **mock_srv.env(include_ls_env=False),
                    "HOME": str(home),
                    "ANTIGRAVITY_APP_DATA_DIR": str(home / ".gemini" / "antigravity"),
                }
                # Ensure env-unset discovery uses hub_test.json under home
                with patch.dict(os.environ, env_patch, clear=False):
                    os.environ.pop("ANTIGRAVITY_LS_ADDRESS", None)
                    os.environ.pop("ANTIGRAVITY_CSRF_TOKEN", None)
                    os.environ.pop("MOCK_AGENTAPI_CONTROL_URL", None)
                    agent = GoogleHarnessAgent(metrics_path=usage_path)
                    plan = agent.plan_with_opening("A traveler lights a brass lantern in a workshop.")
                    self.assertEqual(plan["title"], "Mock Story")

                    # Test internal retry on malformed_json + staged image cleanup
                    mock_srv.inject_malformed_json(stage="opening-photo-integrity", count=1)
                    schema = {
                        "type": "object",
                        "properties": {"passed": {"type": "boolean"}, "evidence": {"type": "string"}},
                        "required": ["passed", "evidence"],
                        "additionalProperties": False,
                    }
                    integrity = agent._request(
                        "opening-photo-integrity",
                        "Inspect this individual finished photographic opening at normal viewing size.",
                        schema,
                        [img_path],
                        "high",
                    )
                    self.assertTrue(integrity["passed"])

                    # Test provider error does not retry
                    mock_srv.inject_error(exit_code=1, message="injected failure", stage="retrieve", count=1)
                    with self.assertRaisesRegex(CodexError, "injected failure"):
                        agent._request(
                            "retrieve",
                            "You select visual references for the film stage",
                            {"type": "object", "properties": {"picks": {"type": "array", "items": {"type": "object"}}}, "required": ["picks"]},
                            [],
                            "low",
                        )

                self.assertEqual(len(mock_srv.deleted_conversations), 3)
                stage_base = home / ".gemini" / "antigravity" / "scratch" / "code-for-movies-stage"
                self.assertEqual(list(stage_base.iterdir()), [])
                rows = [json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 4)  # 1 story-plan + 2 opening-photo-integrity (1 retry) + 1 retrieve error
                self.assertTrue(all(r["harness"] == "antigravity-agentapi" for r in rows))
                self.assertTrue(all(r["model"] == "gemini-4-neon-low" for r in rows))

    def test_discover_harness_env_ls_address_without_csrf_does_not_leak_hub_csrf(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            live_home = root / "live_home"
            live_daemon = live_home / ".gemini" / "antigravity" / "daemon"
            live_daemon.mkdir(parents=True)
            (live_daemon / "hub_61384.json").write_text(
                json.dumps({"pid": os.getpid(), "httpPort": 61384, "csrfToken": "live-user-csrf"}),
                encoding="utf-8",
            )

            mock_home = root / "mock_home"
            bin_dir = root / "bin"
            with MockAgentAPIServer(mock_home, bin_dir, require_csrf=False) as mock_srv:
                env_patch = {
                    "HOME": str(live_home),
                    "CODE_MOVIES_AGENTAPI_BIN": str(mock_srv.agentapi_path),
                    "ANTIGRAVITY_LS_ADDRESS": mock_srv.address,
                }
                with patch.dict(os.environ, env_patch, clear=True):
                    discovered = discover_harness_env()
                    self.assertEqual(discovered["ls_address"], mock_srv.address)
                    self.assertEqual(discovered["csrf_token"], "")

                    agent = GoogleHarnessAgent()
                    plan = agent.plan_with_opening("A traveler inspects a lantern on a bench.")
                    self.assertEqual(plan["title"], "Mock Story")

                self.assertEqual(len(mock_srv.deleted_conversations), 1)
                stage_base = live_home / ".gemini" / "antigravity" / "scratch" / "code-for-movies-stage"
                if stage_base.exists():
                    self.assertEqual(list(stage_base.iterdir()), [])

    def test_discover_harness_env_mock_control_url_overrides_hub_without_csrf_leak(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            live_home = root / "live_home"
            live_daemon = live_home / ".gemini" / "antigravity" / "daemon"
            live_daemon.mkdir(parents=True)
            (live_daemon / "hub_61384.json").write_text(
                json.dumps({"pid": os.getpid(), "httpPort": 61384, "csrfToken": "live-user-csrf"}),
                encoding="utf-8",
            )

            mock_home = root / "mock_home"
            bin_dir = root / "bin"
            with MockAgentAPIServer(mock_home, bin_dir, require_csrf=False) as mock_srv:
                env_patch = {
                    **mock_srv.env(include_ls_env=False),
                    "MOCK_AGENTAPI_CONTROL_URL": f"http://{mock_srv.address}",
                    "HOME": str(live_home),
                }
                with patch.dict(os.environ, env_patch, clear=True):
                    discovered = discover_harness_env()
                    self.assertEqual(discovered["ls_address"], mock_srv.address)
                    self.assertEqual(discovered["csrf_token"], "")

                    agent = GoogleHarnessAgent()
                    plan = agent.plan_with_opening("A traveler checks a lantern at dusk.")
                    self.assertEqual(plan["title"], "Mock Story")

                self.assertEqual(len(mock_srv.deleted_conversations), 1)

    def test_metrics_path_parent_directory_created_automatically(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            bin_dir = root / "bin"
            nested_metrics = root / "nested" / "sub" / "agent-usage.jsonl"
            self.assertFalse(nested_metrics.parent.exists())

            with MockAgentAPIServer(home, bin_dir, require_csrf=True) as mock_srv:
                env_patch = {
                    **mock_srv.env(include_ls_env=True),
                    "HOME": str(home),
                    "ANTIGRAVITY_APP_DATA_DIR": str(home / ".gemini" / "antigravity"),
                }
                with patch.dict(os.environ, env_patch, clear=True):
                    agent = GoogleHarnessAgent(metrics_path=nested_metrics)
                    plan = agent.plan_with_opening("A traveler sketches a map.")
                    self.assertEqual(plan["title"], "Mock Story")

            self.assertTrue(nested_metrics.is_file())
            rows = [json.loads(line) for line in nested_metrics.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["stage"], "story-plan")
