"""Keep generic Python launchers aligned with the installed console target."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
MODULES = ("sparbliteration", "sparbliteration.cli", "sparbliteration.toolkit_rsi_v2")


class PublicEntrypoints(unittest.TestCase):
    def invoke(self, module, *args):
        env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "",
               "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
               "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run([sys.executable, "-B", "-m", module, *args],
                              cwd=ROOT, env=env, text=True, capture_output=True,
                              check=True, timeout=60).stdout

    def test_generic_main_is_exact_console_target(self):
        module, name = PROJECT["scripts"]["sparbliterate"].split(":")
        expected = getattr(importlib.import_module(module), name)
        self.assertIs(importlib.import_module("sparbliteration.cli").main, expected)

    def test_versions_agree_with_distribution(self):
        expected = "sparbliteration " + PROJECT["version"] + "\n"
        for module in MODULES:
            with self.subTest(module=module):
                self.assertEqual(self.invoke(module, "--version"), expected)

    def test_help_and_default_configuration_are_identical(self):
        expected_help = self.invoke(MODULES[-1], "--help")
        expected_config = json.loads(self.invoke(MODULES[-1], "config"))
        expected_run = self.invoke(MODULES[-1], "run", "--help")
        for module in MODULES[:-1]:
            with self.subTest(module=module):
                self.assertEqual(self.invoke(module, "--help"), expected_help)
                self.assertEqual(json.loads(self.invoke(module, "config")), expected_config)
                self.assertEqual(self.invoke(module, "Qwen/Qwen3.5-0.8B", "--help"), expected_run)

    def test_explicit_historical_module_remains_available(self):
        self.assertEqual(self.invoke("sparbliteration.toolkit_v056", "--version"),
                         "sparbliteration 0.5.6\n")
        self.assertEqual(self.invoke("sparbliteration.toolkit_rsi_v1", "--version"),
                         "sparbliteration 1.1.0.dev1\n")


if __name__ == "__main__":
    unittest.main()
