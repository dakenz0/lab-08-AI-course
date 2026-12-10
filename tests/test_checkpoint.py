import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lab08_core import InventoryEnv
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.training import Settings, Training


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "shop.ckpt"

    def assert_same_run(self, actual, expected):
        self.assertEqual(actual.days_trained, expected.days_trained)
        self.assertEqual(actual.settings, expected.settings)
        self.assertEqual(actual.q.tobytes(), expected.q.tobytes())
        np.testing.assert_array_equal(actual.visits, expected.visits)
        self.assertEqual(actual.env.get_state(), expected.env.get_state())
        self.assertEqual(actual.agent_rng.bit_generator.state, expected.agent_rng.bit_generator.state)

    def test_resume_is_bit_exact_around_episode_boundaries(self):
        settings = Settings(200, 123, alpha=0.7, half_life=3.5, epsilon=0.8)
        expected = Training.start(settings)
        expected.advance(351)
        for split in (1, 99, 100, 101, 200, 349):
            with self.subTest(split=split):
                first = Training.start(settings)
                first.advance(split)
                save_checkpoint(self.path, first)
                resumed = load_checkpoint(self.path)
                self.assert_same_run(resumed, first)
                resumed.advance(351 - split)
                self.assert_same_run(resumed, expected)

    def test_repeated_resume_steps_only_new_days(self):
        settings = Settings(95, 5, half_life=float("inf"), epsilon=1)
        first = Training.start(settings)
        first.advance(223)
        save_checkpoint(self.path, first)
        with patch.object(InventoryEnv, "step", autospec=True, side_effect=InventoryEnv.step) as step:
            for extra in (4, 7):
                run = load_checkpoint(self.path)
                run.advance(extra)
                save_checkpoint(self.path, run)
            self.assertEqual(step.call_count, 11)
        single = Training.start(settings)
        single.advance(234)
        self.assert_same_run(load_checkpoint(self.path), single)

    def test_checksum_detects_a_changed_number(self):
        run = Training.start(Settings(60, 3))
        run.advance(12)
        save_checkpoint(self.path, run)
        record = json.loads(self.path.read_bytes())
        record["payload"]["q"][0] += 1.0
        self.path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_checkpoint(self.path)

    def test_invalid_state_is_rejected_even_with_a_valid_checksum(self):
        run = Training.start(Settings(12, 5))
        run.advance(6)
        save_checkpoint(self.path, run)
        original = self.path.read_bytes()
        for field, value in (("visits", []), ("shop", {}), ("days_trained", -1), ("agent_rng", {})):
            with self.subTest(field=field):
                record = json.loads(original)
                record["payload"][field] = value
                data = json.dumps(record["payload"], sort_keys=True, separators=(",", ":")).encode()
                record["sha256"] = hashlib.sha256(data).hexdigest()
                self.path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "damaged checkpoint"):
                    load_checkpoint(self.path)

    def test_failed_replace_keeps_old_file_and_removes_temp(self):
        run = Training.start(Settings(10, 0))
        run.advance(1)
        save_checkpoint(self.path, run)
        original = self.path.read_bytes()
        run.advance(1)
        with patch.object(Path, "replace", side_effect=OSError("cannot replace file")):
            with self.assertRaises(OSError):
                save_checkpoint(self.path, run)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
