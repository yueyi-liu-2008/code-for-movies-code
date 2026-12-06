import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from movie.agent import CodexAgent, CodexError, GoogleHarnessAgent
from movie import model_budget


SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def agentapi_response(code=0, *, result=None, raw_output=None, error="", usage_data=None):
    if code != 0:
        return subprocess.CompletedProcess([], code, "", error or "mock harness error")
    output = raw_output if raw_output is not None else json.dumps(result if result is not None else {})
    payload = {
        "conversationId": "conv-budget-1",
        "response": {
            "conversationId": "conv-budget-1",
            "status": "completed",
            "output": output,
            "usage": usage_data,
        },
    }
    return subprocess.CompletedProcess([], 0, json.dumps(payload), "")


def usage(allocated):
    return {"input_tokens": allocated - 100, "output_tokens": 100, "total_tokens": allocated}


class ModelBudgetTests(unittest.TestCase):
    def setUp(self):
        folders = tempfile.TemporaryDirectory()
        self.addCleanup(folders.cleanup)
        self.root = Path(folders.name)
        self.agent = GoogleHarnessAgent(binary="unused", metrics_path=self.root / "usage.jsonl")
        self.folder = self.root / "segment-01"
        self.folder.mkdir()
        (self.folder / "model-baseline.json").write_text(json.dumps({"build-first-world": 1000}))

    def call(self, stage, attempt, result, mode="harness"):
        with model_budget.unit({"_validation_log": self.folder / attempt / "validation.jsonl"}):
            with patch.dict(os.environ, {
                "CODE_MOVIES_MODEL_BUDGET_MODE": mode,
                "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:9999",
                "ANTIGRAVITY_CSRF_TOKEN": "tok",
            }), patch("movie.agent._rpc_post", return_value={}), \
                    patch("movie.agent.subprocess.run", return_value=result) as run:
                self.agent._request(stage, "shape", SCHEMA, [], "low")
        return run.call_args.args[0]

    def test_harness_mode_bypasses_codex_caps_while_archiving_and_replaying(self):
        # Even when a huge input exceeds the legacy 2*1000=2000 token cap, default harness mode succeeds.
        argv = self.call("build-first-world", "attempt-01",
                         agentapi_response(result={}, usage_data=usage(25000)))
        self.assertNotIn("--max-total-tokens", argv)
        self.assertNotIn("--profile=geometry", argv)
        receipt = json.loads(next((self.folder / "model-responses").glob("build-first-world-*.json")).read_text())
        self.assertEqual(receipt["model"], "gemini-4-neon-low")
        self.assertEqual(receipt["effort"], "low")
        # Identical second request replays from cache without invoking subprocess.run again.
        with model_budget.unit({"_validation_log": self.folder / "attempt-02" / "validation.jsonl"}):
            with patch("movie.agent.subprocess.run") as run:
                replayed = self.agent._request("build-first-world", "shape", SCHEMA, [], "low")
                run.assert_not_called()
        self.assertEqual(replayed, {})

    def test_conservative_mode_still_enforces_budget_across_attempts(self):
        with self.assertRaises(CodexError):
            self.call("build-first-world", "attempt-01",
                      agentapi_response(result={"wrong": 1}, usage_data=usage(550)), mode="conservative")
        self.call("geometry-contour", "attempt-02",
                  agentapi_response(result={}, usage_data=usage(800)), mode="conservative")
        self.agent = CodexAgent(binary="unused", metrics_path=self.root / "usage.jsonl")
        with self.assertRaisesRegex(RuntimeError, "100 of 2000"):
            self.call("build-first-world", "attempt-03", agentapi_response(result={}), mode="conservative")
        ledger = json.loads((self.folder / "model-budget.json").read_text())
        self.assertEqual([a["charged"] for a in ledger["groups"]["build-first-world"]["attempts"]],
                         [1100, 800])

    def test_unknown_charge_fails_closed_in_conservative_mode(self):
        with self.assertRaises(CodexError):
            self.call("build-first-world", "attempt-01",
                      agentapi_response(1, error="connection reset"), mode="conservative")
        (self.folder / "model-baseline.json").write_text('{"build-first-world":99999}')
        with self.assertRaisesRegex(RuntimeError, "0 of 2000"):
            self.call("build-first-world", "attempt-02", agentapi_response(), mode="conservative")
        ledger = json.loads((self.folder / "model-budget.json").read_text())["groups"]["build-first-world"]
        self.assertEqual(ledger["attempts"][0]["status"], "unknown-charge")

    def test_incomplete_extension_resumes_with_measured_default_and_prior_charge(self):
        ledger = self.folder / "model-budget.json"
        attempt = {"id": "early", "stage": "extend-world", "status": "metered", "charged": 1536,
                   "error": "Atlas response status: incomplete (structured output unfinished or invalid)"}
        group = {"source": "conservative-default", "baseline_tokens": 1086, "limit": 2172, "attempts": [attempt]}

        def reset():
            ledger.write_text(json.dumps({"groups": {"extend-world": group}}))

        reset()
        _, remaining = model_budget.reserve(self.folder, "extend-world")
        saved = json.loads(ledger.read_text())["groups"]["extend-world"]
        self.assertEqual((remaining, saved["previous_limit"], saved["limit"]), (3508, 2172, 5044))
        self.assertEqual(saved["attempts"][0], attempt)
        reset()
        with patch.dict(os.environ, {"CODE_MOVIES_EXTEND_BASELINE_TOKENS": "1086"}):
            _, remaining = model_budget.reserve(self.folder, "extend-world")
        self.assertEqual(remaining, 636)
        group["source"] = "model-baseline.json"
        reset()
        _, remaining = model_budget.reserve(self.folder, "extend-world")
        self.assertEqual(remaining, 636)

    def test_concurrent_reservation_and_provable_mode_block_before_submission(self):
        identifier, _ = model_budget.reserve(self.folder, "build-first-world")
        with self.assertRaisesRegex(RuntimeError, "0 of 2000"):
            model_budget.reserve(self.folder, "geometry-contour")
        model_budget.settle(self.folder, "build-first-world", identifier, {"submitted": False})
        with patch.dict(os.environ, {"CODE_MOVIES_MODEL_BUDGET_MODE": "verified"}), \
                patch("movie.agent.subprocess.run") as run:
            with self.assertRaisesRegex(model_budget.ModelBudgetUnavailable, "exact provider"):
                self.agent._request("extend-world", "test", SCHEMA, [], "low")
            run.assert_not_called()

    def test_partial_construction_is_archived_replayed_and_recovered(self):
        schema = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
                  "required": ["lines"], "additionalProperties": False}
        raw = '{"lines":[' + json.dumps('finished') + ',' + json.dumps('escaped "quote"') + ',"incom'
        key = model_budget.request_key("build-first-world", "seen evidence", schema, [], "low", [])
        model_budget.archive(
            self.folder,
            "build-first-world",
            "partial-1",
            key,
            {"submitted": True, "raw_text": raw, "usage": usage(800), "response_id": "local-fixture"},
        )
        with model_budget.unit({"_validation_log": self.folder / "attempt-01/validation.jsonl"}):
            with patch("movie.agent.subprocess.run") as run:
                replay = self.agent._request("build-first-world", "seen evidence", schema, [], "low")
            run.assert_not_called()
        self.assertEqual(replay["lines"], ["finished", 'escaped "quote"'])
        receipt = json.loads(next((self.folder / "model-responses").glob("*.json")).read_text())
        self.assertEqual(receipt["raw_text"], raw)
        self.assertEqual(receipt["response_id"], "local-fixture")
        self.assertEqual(receipt["model"], "gemini-4-neon-low")
        self.assertEqual(receipt["effort"], "low")

    def test_crash_after_receipt_persisted_preserves_the_unused_allowance(self):
        identifier, _ = model_budget.reserve(self.folder, "build-first-world")
        receipt = {"submitted": True, "result": {}, "usage": usage(920)}
        model_budget.archive(self.folder, "build-first-world", identifier, "previous", receipt)
        _, remaining = model_budget.reserve(self.folder, "geometry-contour")
        self.assertEqual(remaining, 1080)

    def test_observed_undercount_disables_followup_cloud_generation(self):
        identifier, _ = model_budget.reserve(self.folder, "build-first-world")
        receipt = {"submitted": True, "usage": usage(900), "budget": {"input_reserved": 799}}
        model_budget.settle(self.folder, "build-first-world", identifier, receipt)
        with self.assertRaisesRegex(model_budget.ModelBudgetUnavailable, "provider exceeded"):
            model_budget.reserve(self.folder, "geometry-contour")
