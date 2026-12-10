import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lab08_core import (
    ShopParams, compare_strategies, greedy_policy, legal_mask, run_q_learning,
    run_value_iteration, score_policy,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA

ROOT = Path(__file__).resolve().parents[1]


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.checkpoint = self.folder / "shop.ckpt"

    def call(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
            capture_output=True, text=True, check=False,
        )

    def success(self, *args):
        result = self.call(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return json.loads(result.stdout)

    def expect_error(self, args, reason):
        result = self.call(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(reason, result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(len(result.stderr.splitlines()), 1)

    def train_args(self, days, output, *, fee=90, seed=7):
        return ("train", "--fee", fee, "--seed", seed, "--days", days, "--out", output)

    def test_resume_in_another_process_matches_the_full_run(self):
        source = self.checkpoint
        resumed = self.folder / "resumed.ckpt"
        direct = self.folder / "direct.ckpt"
        settings = ("--alpha", 0.65, "--half-life", "inf", "--epsilon", 0.45)
        self.success(*self.train_args(99, source), *settings)
        original = source.read_bytes()
        self.success(*self.train_args(1, resumed), "--resume", source)
        self.assertEqual(source.read_bytes(), original)
        summary = self.success(*self.train_args(71, resumed), "--resume", resumed, *settings)
        self.assertEqual(summary["days_trained"], 171)
        self.success(*self.train_args(171, direct), *settings)
        self.assertEqual(self.success("evaluate", resumed), self.success("evaluate", direct))
        self.assertEqual(resumed.read_bytes(), direct.read_bytes())

    def test_evaluate_matches_the_reference_policy_score_and_hash(self):
        self.success(*self.train_args(245, self.checkpoint))
        before = self.checkpoint.read_bytes()
        actual = self.success("evaluate", self.checkpoint)
        params = ShopParams(order_fixed_cost=90)
        mask = legal_mask(params)
        q = np.empty(mask.shape)

        def observe(table, *args):
            q_update(table, *args)
            np.copyto(q, table)

        run_q_learning(params, GAMMA, 245, 7, epsilon_greedy, observe)
        policy = greedy_policy(q, mask)
        score = score_policy(params, policy, GAMMA)
        optimum = run_value_iteration(params, GAMMA, bellman_backup).score
        self.assertEqual((actual["days_trained"], actual["fee"], actual["seed"]), (245, 90, 7))
        self.assertEqual(actual["policy"], policy.probs.argmax(axis=1).tolist())
        self.assertTrue(all(type(order) is int for order in actual["policy"]))
        self.assertAlmostEqual(actual["score"], score)
        self.assertAlmostEqual(actual["optimum"], optimum)
        self.assertAlmostEqual(actual["regret"], optimum - score)
        digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
        self.assertEqual(actual["q_sha256"], digest)
        self.assertEqual(self.checkpoint.read_bytes(), before)

    def test_compare_uses_all_three_routes_and_the_requested_seeds(self):
        fee, days, seeds = 75, 135, (0, 1)
        actual = self.success("compare", "--fee", fee, "--days", days, "--n-seeds", len(seeds))
        reference = compare_strategies(
            ShopParams(order_fixed_cost=fee), GAMMA, backup=bellman_backup,
            choose_action=epsilon_greedy, update=q_update, q_steps=days, seeds=seeds,
        )
        self.assertEqual((actual["fee"], actual["days"], actual["n_seeds"]), (fee, days, len(seeds)))
        self.assertAlmostEqual(actual["optimum"], reference.optimum)
        self.assertEqual(len(actual["routes"]), 3)
        for row, expected in zip(actual["routes"], reference.rows(), strict=True):
            for key in ("route", "runs", "env_steps"):
                self.assertEqual(row[key], expected[key])
            for key in ("regret_mean", "score_sd", "score_mean"):
                self.assertAlmostEqual(row[key], expected[key])

    def test_invalid_arguments_leave_existing_output_untouched(self):
        self.checkpoint.write_bytes(b"keep this file")
        base = self.train_args(1, self.checkpoint)
        for flag, value in (("--days", 0), ("--days", "2.5"), ("--fee", -1), ("--seed", -1),
                            ("--alpha", 0), ("--alpha", 1.1), ("--alpha", "nan"),
                            ("--epsilon", -0.1), ("--epsilon", "inf"),
                            ("--half-life", 0), ("--half-life", "nan")):
            with self.subTest(flag=flag, value=value):
                self.expect_error((*base, flag, value), flag)
                self.assertEqual(self.checkpoint.read_bytes(), b"keep this file")
        self.expect_error(("train", "--out", self.checkpoint), "required")
        self.expect_error(("evaluate",), "required")
        self.expect_error(("compare", "--fee", 1, "--days", 1, "--n-seeds", 1), "--n-seeds")
        self.assertEqual(self.checkpoint.read_bytes(), b"keep this file")

    def test_each_resume_setting_must_match(self):
        self.success(*self.train_args(11, self.checkpoint))
        original = self.checkpoint.read_bytes()
        for flag, value in (("--fee", 4), ("--seed", 11), ("--alpha", 1),
                            ("--half-life", 25), ("--epsilon", 0)):
            with self.subTest(flag=flag):
                args = (*self.train_args(3, self.checkpoint), "--resume", self.checkpoint, flag, value)
                self.expect_error(args, f"{flag} does not match")
                self.assertEqual(self.checkpoint.read_bytes(), original)

    def test_bad_checkpoints_neither_create_nor_replace_output(self):
        bad = self.folder / "input.ckpt"
        unsupported = json.dumps({"version": 999}).encode()
        for data, reason in ((None, "no such file"), (b'{"version":', "invalid json"),
                             (b"\xff\xfe\xde", "invalid json"), (unsupported, "unsupported")):
            with self.subTest(reason=reason, data=data):
                if data is not None:
                    bad.write_bytes(data)
                self.expect_error(("evaluate", bad), reason)
                args = (*self.train_args(5, self.checkpoint), "--resume", bad)
                self.expect_error(args, reason)
                self.assertFalse(self.checkpoint.exists())
                self.checkpoint.write_bytes(b"previous result")
                self.expect_error(args, reason)
                self.assertEqual(self.checkpoint.read_bytes(), b"previous result")
                self.checkpoint.unlink()

    def test_missing_output_directory_is_an_error(self):
        output = self.folder / "missing" / "shop.ckpt"
        self.expect_error(self.train_args(1, output), "no such file")
        self.assertFalse(output.exists())
