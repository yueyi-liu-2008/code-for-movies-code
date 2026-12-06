import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from movie import node_runtime


class NodeRuntimeTests(unittest.TestCase):
    def _make_exec(self, path: Path) -> Path:
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    def test_precedence_env_path_then_which_then_agy_node_then_none(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            env_bin = self._make_exec(root / "custom-node")
            agy_bin = self._make_exec(root / "agy-node")

            with patch.object(node_runtime, "AGY_NODE", agy_bin), \
                 patch("movie.node_runtime.shutil.which", return_value="/usr/local/bin/node"), \
                 patch.dict(os.environ, {"CODE_MOVIES_NODE_BIN": str(env_bin)}, clear=False):
                self.assertEqual(node_runtime.resolve_node_binary(), str(env_bin))

            # Command name in CODE_MOVIES_NODE_BIN resolves via shutil.which
            with patch.object(node_runtime, "AGY_NODE", agy_bin), \
                 patch("movie.node_runtime.shutil.which", side_effect=lambda name: f"/opt/bin/{name}"), \
                 patch.dict(os.environ, {"CODE_MOVIES_NODE_BIN": "my-node"}, clear=False):
                self.assertEqual(node_runtime.resolve_node_binary(), "/opt/bin/my-node")

            # Without CODE_MOVIES_NODE_BIN, falls back to shutil.which("node")
            with patch.object(node_runtime, "AGY_NODE", agy_bin), \
                 patch("movie.node_runtime.shutil.which", return_value="/usr/local/bin/node"), \
                 patch.dict(os.environ, {"CODE_MOVIES_NODE_BIN": ""}, clear=False):
                self.assertEqual(node_runtime.resolve_node_binary(), "/usr/local/bin/node")

            # Without PATH node, falls back to AGY_NODE
            with patch.object(node_runtime, "AGY_NODE", agy_bin), \
                 patch("movie.node_runtime.shutil.which", return_value=None), \
                 patch.dict(os.environ, {"CODE_MOVIES_NODE_BIN": ""}, clear=False):
                self.assertEqual(node_runtime.resolve_node_binary(), str(agy_bin))

            # Non-executable AGY_NODE or missing binary returns None
            agy_bin.chmod(0o644)
            with patch.object(node_runtime, "AGY_NODE", agy_bin), \
                 patch("movie.node_runtime.shutil.which", return_value=None), \
                 patch.dict(os.environ, {"CODE_MOVIES_NODE_BIN": ""}, clear=False):
                self.assertIsNone(node_runtime.resolve_node_binary())

    def test_oserror_on_stat_or_access_returns_none_cleanly(self):
        with patch.object(node_runtime, "AGY_NODE", Path("/forbidden/agy-node")), \
             patch("movie.node_runtime.shutil.which", return_value=None), \
             patch.object(Path, "is_file", side_effect=PermissionError("Operation not permitted")), \
             patch.dict(os.environ, {"CODE_MOVIES_NODE_BIN": ""}, clear=False):
            self.assertIsNone(node_runtime.resolve_node_binary())
