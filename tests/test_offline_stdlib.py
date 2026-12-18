"""Offline checks using only the Python standard library and stubbed tools."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from latex_service import renderer
from latex_service.config import Settings


class ConfigurationTests(unittest.TestCase):
    def test_production_is_blocked_with_a_token(self):
        with self.assertRaisesRegex(ValueError, "isolation"):
            Settings(environment="production", token="secret")

    def test_environment_is_read_for_each_settings_instance(self):
        with patch.dict(os.environ, {"PLOM_API_MAX_CONCURRENT_INFERENCE": "3"}):
            self.assertEqual(Settings().max_concurrent_inference, 3)

    def test_invalid_timeout_is_rejected(self):
        for timeout in (0, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                Settings(request_timeout_seconds=timeout)


class RendererTests(unittest.TestCase):
    def test_total_deadline_is_shared_across_passes(self):
        calls = []
        def run(cmd, *, cwd, env, timeout):
            calls.append((cmd[0], timeout))
            return 0, ""
        with patch.object(renderer.time, "monotonic", side_effect=[0, 1, 2, 3, 4, 6]), \
             patch.object(renderer, "_run_tex", side_effect=run):
            self.assertEqual(renderer.texFragmentToPNG("x", timeout=5),
                             (False, "LaTeX compilation timed out"))
        self.assertEqual(calls, [("latex", 4), ("latex", 3), ("latex", 2), ("latex", 1)])

    def test_conversion_failure_is_generic(self):
        def run(cmd, **kwargs):
            return (1, "private") if cmd[0] == "dvipng" else (0, "")
        with patch.object(renderer, "_run_tex", side_effect=run):
            self.assertEqual(renderer.texFragmentToPNG("x"),
                             (False, "LaTeX image conversion failed"))

    def test_png_size_limit(self):
        def run(cmd, *, cwd, **kwargs):
            if cmd[0] == "dvipng":
                with (Path(cwd) / "frag.png").open("wb") as output:
                    output.write(b"\x89PNG\r\n\x1a\n")
                    output.truncate(10_000_001)
            return 0, ""
        with patch.object(renderer, "_run_tex", side_effect=run):
            self.assertEqual(renderer.texFragmentToPNG("x"), (False, "Invalid image output"))


if __name__ == "__main__":
    unittest.main()
