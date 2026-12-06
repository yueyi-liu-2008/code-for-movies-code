"""Unit tests for the static genericity audit CLI and scanner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from movie.genericity_audit import REPO_ROOT, discover_benchmark_dir, load_extra_tokens_file, scan_genericity


def _benchmark_dir() -> Path | None:
    return discover_benchmark_dir()


class GenericityAuditTests(unittest.TestCase):
    def test_real_movie_package_passes_audit_cleanly(self) -> None:
        bench = _benchmark_dir()
        report = scan_genericity(REPO_ROOT / "movie", benchmark_dir=bench)
        self.assertTrue(report["ok"], f"Unexpected genericity violations: {report['violations']}")
        self.assertGreater(report["scanned_files"], 10)
        self.assertGreater(report["token_count"], 0)

    def test_audit_detects_regex_item_id_jsonl_tokens_and_extra_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_movie = tmp_path / "movie"
            (fake_movie / "instructions").mkdir(parents=True)
            (fake_movie / "schemas").mkdir(parents=True)
            (fake_movie / "web" / "vendor").mkdir(parents=True)

            # Clean files + one vendor file that must be ignored
            (fake_movie / "clean.py").write_text("print('generic pipeline')\n", encoding="utf-8")
            (fake_movie / "web" / "vendor" / "ignored.js").write_text("// B1-vendor-ignored\n", encoding="utf-8")
            # Offending files
            (fake_movie / "bad_code.py").write_text("ITEM = 'B1-synthetic-angle'\n", encoding="utf-8")
            (fake_movie / "instructions" / "bad_prompt.md").write_text("Character CanaryNameOne appears.\n", encoding="utf-8")
            (fake_movie / "schemas" / "bad_schema.json").write_text('{"title": "SyntheticStoryTitle"}\n', encoding="utf-8")

            items_jsonl = tmp_path / "items.jsonl"
            items_jsonl.write_text(
                json.dumps({"id": "A2-custom-token", "name": "SyntheticStoryTitle"}) + "\n",
                encoding="utf-8",
            )
            extra_txt = tmp_path / "extra.txt"
            extra_txt.write_text("# comment\nCanaryNameOne\n", encoding="utf-8")

            report = scan_genericity(
                fake_movie,
                items_path=items_jsonl,
                extra_tokens_files=[extra_txt],
                include_default_canaries=False,
            )
            self.assertFalse(report["ok"])
            found = {(Path(v["file"]).name, v["token"]) for v in report["violations"]}
            self.assertIn(("bad_code.py", "B1-synthetic-angle"), found)
            self.assertIn(("bad_prompt.md", "CanaryNameOne"), found)
            self.assertIn(("bad_schema.json", "SyntheticStoryTitle"), found)
            self.assertNotIn(("ignored.js", "B1-vendor-ignored"), found)

    def test_extra_tokens_file_supports_json_list_and_rejects_bad_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_list = tmp_path / "tokens.json"
            json_list.write_text('["AlphaToken", "BetaToken"]', encoding="utf-8")
            self.assertEqual(load_extra_tokens_file(json_list), ["AlphaToken", "BetaToken"])

            bad_json = tmp_path / "bad.json"
            bad_json.write_text('{"wrong_key": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_extra_tokens_file(bad_json)

            with self.assertRaises(FileNotFoundError):
                load_extra_tokens_file(tmp_path / "missing.json")

    def test_cli_help_json_and_error_exit_without_traceback(self) -> None:
        commands = (
            [sys.executable, str(REPO_ROOT / "movie" / "genericity_audit.py"), "--help"],
            [sys.executable, "-m", "movie", "audit-genericity", "--help"],
            [sys.executable, "-m", "movie", "audit", "--help"],
        )
        for cmd in commands:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 0, f"cmd={cmd} stderr={proc.stderr}")
            self.assertNotIn("Traceback", proc.stderr)

        # Unknown flag exits cleanly without Traceback
        bad_flag = subprocess.run(
            [sys.executable, "-m", "movie", "audit-genericity", "--nonexistent-flag"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertNotEqual(bad_flag.returncode, 0)
        self.assertNotIn("Traceback", bad_flag.stderr)

        # Missing extra-tokens-file exits != 0 without Traceback
        missing_extra = subprocess.run(
            [sys.executable, "-m", "movie", "audit-genericity", "--extra-tokens-file", "/tmp/does-not-exist-12345.json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertNotEqual(missing_extra.returncode, 0)
        self.assertNotIn("Traceback", missing_extra.stderr)

        # --json output on clean movie/
        json_proc = subprocess.run(
            [sys.executable, "-m", "movie", "audit", "--root", str(REPO_ROOT / "movie"), "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
        payload = json.loads(json_proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["violations"], [])


if __name__ == "__main__":
    unittest.main()
