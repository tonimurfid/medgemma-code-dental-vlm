"""Launcher storage helpers: rclone back-off on Drive rate limits and selective pulls."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

TEMPLATE = Path(__file__).resolve().parents[1] / "colab" / "launcher_template.py"


def load():
    spec = importlib.util.spec_from_file_location("launcher_template", TEMPLATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def completed(rc, err=""):
    return subprocess.CompletedProcess([], rc, "", err)


class LauncherTest(unittest.TestCase):
    def test_rate_limit_is_retried_with_backoff_then_succeeds(self):
        module = load()
        results = [completed(1, '{"reason": "RATE_LIMIT_EXCEEDED"}'), completed(1, "rateLimitExceeded"), completed(0)]
        with mock.patch.object(module.subprocess, "run", side_effect=results) as run, \
                mock.patch.object(module.time, "sleep") as sleep:
            self.assertTrue(module.rclone("copy", "a", "b"))
        self.assertEqual(run.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [20, 40])

    def test_other_errors_fail_immediately_and_check_raises(self):
        module = load()
        with mock.patch.object(module.subprocess, "run", return_value=completed(3, "directory not found")) as run, \
                mock.patch.object(module.time, "sleep") as sleep:
            self.assertFalse(module.rclone("copy", "a", "b", check=False))
            with self.assertRaises(RuntimeError):
                module.rclone("copy", "a", "b")
        self.assertEqual(run.call_count, 2)
        sleep.assert_not_called()

    def test_gives_up_after_bounded_rate_limit_attempts(self):
        module = load()
        with mock.patch.object(module.subprocess, "run", return_value=completed(1, "RATE_LIMIT_EXCEEDED")) as run, \
                mock.patch.object(module.time, "sleep"):
            self.assertFalse(module.rclone("copy", "a", "b", check=False))
        self.assertEqual(run.call_count, module.RATE_LIMIT_ATTEMPTS)

    def test_train_pulls_only_panoradent(self):
        module = load()
        storage = module.Storage.__new__(module.Storage)
        with mock.patch.object(module, "rclone") as rclone:
            storage.pull("train", ["--run-name", "x"])
        call = rclone.call_args_list[0].args
        self.assertIn("panoradent.zip", call)
        self.assertNotIn("mopg7.zip", call)

    def test_evaluate_pulls_requested_sets_only(self):
        module = load()
        storage = module.Storage.__new__(module.Storage)
        with mock.patch.object(module, "rclone") as rclone:
            storage.pull("evaluate", ["--model", "medgemma15", "--sets", "panoradent:test", "mopg7:all", "--limit", "3"])
        call = rclone.call_args_list[0].args
        self.assertIn("mopg7.zip", call)
        self.assertIn("panoradent.zip", call)
        self.assertNotIn("dentalopg.zip", call)

    def test_cnn_pulls_training_set_and_default_external_sets(self):
        module = load()
        storage = module.Storage.__new__(module.Storage)
        with mock.patch.object(module, "rclone") as rclone:
            storage.pull("cnn", ["--seed", "43"])
        call = rclone.call_args_list[0].args
        for name in ("panoradent", "mopg7", "dentalopg"):
            self.assertIn(f"{name}.zip", call)
        self.assertNotIn("dentex.zip", call)


if __name__ == "__main__":
    unittest.main()
