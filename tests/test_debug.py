"""Numerical diagnostics, bounded runs, and recovery through the standard session API."""

from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from tests.test_session_resume import ResumeSession, ScheduledSession
from torchbase.session import SAVED_CHECKPOINT_NAME, SAVED_NETWORK_NAME
from torchbase.utils.session import RandomnessGeneratorStates


class ProbeSession(ResumeSession):
    def __init__(self, *args, **kwargs):
        self.forward_randomness = []
        self.deterministic_modes = []
        super().__init__(*args, **kwargs)

    def init_network(self):
        self.init_deterministic_mode = torch.get_deterministic_debug_mode()
        return super().init_network()

    def init_scheduler(self):
        if self.config_session.scheduler_interval is not None:
            return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.5)
        return None

    def forward_pass(self, mini_batch):
        self.forward_randomness.append((torch.rand(()).item(), np.random.random(), random.random()))
        self.deterministic_modes.append(torch.get_deterministic_debug_mode())
        return super().forward_pass(mini_batch)


class MutatingSession(ProbeSession):
    def forward_pass(self, mini_batch):
        outputs = super().forward_pass(mini_batch)
        mini_batch["inputs"].add_(100)
        return outputs


class BrokenBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        raise RuntimeError("injected backward failure")


class DebugModeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(RandomnessGeneratorStates().apply)
        self.addCleanup(torch.set_deterministic_debug_mode, torch.get_deterministic_debug_mode())
        self.addCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.runs = Path(storage.name)

    def make_session(self, debug, *, source=None, fresh=True, session_class=ProbeSession, data=None, **settings):
        config = ResumeSession.get_config(num_epochs=2)
        config["session"].update(checkpoint_interval=1, debug=debug, **settings)
        config["data"] = data or {}
        session = session_class(config, runs_parent_dir=str(self.runs), create_run_dir_afresh=fresh,
                                source_run_dir_tag=source, tag_postfix=f"test-{len(list(self.runs.iterdir()))}" if fresh else None)
        self.addCleanup(session.writer.close)
        return session

    @staticmethod
    def batch():
        return {"inputs": torch.tensor([[0.25, 0.5]]), "target": torch.tensor([[0.75]])}

    def test_nan_and_infinity_losses_report_the_phase_and_batch(self):
        for phase in ("training", "validation 'valid'"):
            for value in (float("nan"), float("inf")):
                with self.subTest(phase=phase, value=value):
                    session = self.make_session({})

                    def invalid_loss(**kwargs):
                        return torch.tensor(value)

                    with patch.object(session, "loss_function", invalid_loss), \
                            self.assertRaisesRegex(FloatingPointError, f"{phase}, epoch 1, mini-batch 1: non-finite loss"):
                        if phase == "training":
                            session.do_one_training_iteration(self.batch())
                        else:
                            session.do_one_validation_iteration(self.batch(), "valid")
                    self.assertEqual(session.progress_train.iter_total, 0)
                    self.assertEqual(session.progress_valid_dict["valid"].iter_total, 0)

    def test_nan_and_infinity_gradients_report_the_parameter_in_both_phases(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                session = self.make_session({})
                weight = session.network[0].weight
                with weight.register_hook(lambda gradient: torch.full_like(gradient, value)), \
                        self.assertRaisesRegex(FloatingPointError, "training.*mini-batch 1: non-finite gradient for '0.weight'"):
                    session.do_one_training_iteration(self.batch())
                # Validation creates no gradient, but diagnoses an invalid buffer left by training.
                with self.assertRaisesRegex(FloatingPointError, "validation 'valid'.*mini-batch 1: non-finite gradient"):
                    session.do_one_validation_iteration(self.batch(), "valid")
                self.assertEqual(session.optimizer_updates, 0)

    def test_optional_checks_detect_nested_inputs_outputs_and_invalid_parameters(self):
        batch = {**self.batch(), "mask": [np.array([-np.inf])]}
        session = self.make_session({"check_inputs": True})
        with self.assertRaisesRegex(FloatingPointError, r"non-finite input\['mask'\]\[0\]"):
            session.do_one_training_iteration(batch)

        for debug in ({}, {"check_outputs": True}):
            with self.subTest(debug=debug):
                session = self.make_session(debug)
                forward = session.forward_pass

                def with_mask(batch):
                    return {**forward(batch), "mask": batch["mask"]}

                with patch.object(session, "forward_pass", with_mask):
                    if debug:
                        with self.assertRaisesRegex(FloatingPointError, r"non-finite output\['mask'\]\[0\]"):
                            session.do_one_training_iteration(batch)
                    else:
                        session.do_one_training_iteration(batch)
                        self.assertEqual(session.optimizer_updates, 1)

        session = self.make_session({"check_parameters": True})
        step = session.optimizer.step

        def corrupt_after_step():
            step()
            with torch.no_grad():
                session.network[0].bias.fill_(float("inf"))

        with patch.object(session.optimizer, "step", side_effect=corrupt_after_step), \
                self.assertRaisesRegex(FloatingPointError, "training.*mini-batch 1: non-finite parameter '0.bias'"):
            session.do_one_training_iteration(self.batch())

    def test_anomaly_detection_reports_the_forward_traceback_for_a_backward_failure(self):
        session = self.make_session({"anomaly_detection": True})
        forward = session.forward_pass
        anomaly_was_enabled = torch.is_anomaly_enabled()

        def broken_forward(batch):
            self.assertTrue(torch.is_anomaly_enabled())
            outputs = forward(batch)
            return {**outputs, "output": BrokenBackward.apply(outputs["output"])}

        with patch.object(session, "forward_pass", broken_forward), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaisesRegex(RuntimeError, "training.*mini-batch 1: backward failed: injected backward failure"):
                session.do_one_training_iteration(self.batch())
        self.assertTrue(any("Traceback of forward call" in str(w.message) and "broken_forward" in str(w.message)
                            for w in caught))
        self.assertEqual(torch.is_anomaly_enabled(), anomaly_was_enabled)

    def test_deterministic_resume_preserves_evolving_rng_and_restores_backend_settings(self):
        torch.set_deterministic_debug_mode("warn")
        torch.backends.cudnn.benchmark = True
        debug = {"deterministic": True, "seed": 17}
        settings = {"accumulation_steps": 2, "max_grad_norm": 0.25, "scheduler_interval": "update"}
        expected = self.make_session(debug, **settings)
        self.assertEqual(torch.initial_seed(), 17)
        expected.train()
        self.assertEqual(expected.init_deterministic_mode, 2)
        self.assertEqual(set(expected.deterministic_modes), {2})
        self.assertGreater(len(set(expected.forward_randomness)), 1)
        self.assertEqual(torch.get_deterministic_debug_mode(), 1)
        self.assertTrue(torch.backends.cudnn.benchmark)

        torch.manual_seed(23)
        np.random.seed(24)
        random.seed(25)
        original = self.make_session(debug, **settings)
        save = original._save_checkpoint

        def stop_at_first_checkpoint(**kwargs):
            save(**kwargs)
            if original.progress_train.iter_current_epoch == 1:
                raise KeyboardInterrupt()

        with patch.object(original, "_save_checkpoint", side_effect=stop_at_first_checkpoint), \
                self.assertRaises(KeyboardInterrupt):
            original()
        self.assertEqual(torch.get_deterministic_debug_mode(), 1)
        self.assertTrue(torch.backends.cudnn.benchmark)
        torch.rand(8)
        np.random.random(8)
        random.random()
        resumed = self.make_session(debug, source=Path(original.run_dir).name, fresh=False, **settings)
        self.assertEqual(resumed._accumulated_batches, 1)
        resumed.train()
        self.assertEqual(original.forward_randomness + resumed.forward_randomness, expected.forward_randomness)
        self.assertEqual(original.seen_batches + resumed.seen_batches, expected.seen_batches)
        torch.testing.assert_close(resumed.network.state_dict(), expected.network.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(resumed.optimizer.state_dict(), expected.optimizer.state_dict(), rtol=0, atol=0)
        self.assertEqual(resumed.scheduler.state_dict(), expected.scheduler.state_dict())
        self.assertEqual(torch.get_deterministic_debug_mode(), 1)

    def test_smoke_run_limits_each_loader_and_preserves_production_artifacts(self):
        production = self.make_session(None)
        production.train()
        source = Path(production.run_dir)
        artifacts = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(ValueError, "requires create_run_dir_afresh=True"):
            self.make_session({"max_batches": 2}, source=source.name, fresh=False)

        smoke = self.make_session({"max_batches": 2, "deterministic": True}, source=source.name,
                                  scheduler_interval="epoch")
        self.assertEqual(torch.initial_seed(), 0)
        smoke.train()
        self.assertIn("_debug-", Path(smoke.run_dir).name)
        self.assertEqual(smoke.progress_train.epoch, 1)
        self.assertEqual(smoke.progress_train.iter_total, 2)
        self.assertEqual(smoke.scheduler.last_epoch, 1)
        self.assertEqual([progress.iter_total for progress in smoke.progress_valid_dict.values()], [2, 1])
        self.assertFalse(Path(smoke.run_dir, "states", SAVED_CHECKPOINT_NAME).exists())
        self.assertFalse(Path(smoke.run_dir, SAVED_NETWORK_NAME).exists())
        self.assertTrue(list(Path(smoke.run_dir).glob("events.out.tfevents.*")))
        self.assertEqual({path: path.read_bytes() for path in source.rglob("*") if path.is_file()}, artifacts)

    def test_fixed_batch_run_repeats_a_pristine_copy_and_skips_validation(self):
        session = self.make_session({"overfit_batches": 5}, session_class=MutatingSession, accumulation_steps=2,
                                    scheduler_interval="epoch")
        session.train()
        self.assertEqual(session.seen_batches, [session.seen_batches[0]] * 5)
        self.assertEqual(session.progress_train.iter_total, 5)
        self.assertEqual(session.optimizer_updates, 3)
        self.assertEqual(session.scheduler.last_epoch, 0)
        self.assertEqual([progress.iter_total for progress in session.progress_valid_dict.values()], [0, 0])
        self.assertFalse(Path(session.run_dir, "states", SAVED_CHECKPOINT_NAME).exists())
        self.assertFalse(Path(session.run_dir, SAVED_NETWORK_NAME).exists())

    def test_debug_checks_run_before_clipping_and_scheduling_inside_an_accumulation_window(self):
        settings = {"accumulation_steps": 2, "max_grad_norm": 0.25, "scheduler_interval": "update"}
        session = self.make_session({}, session_class=ScheduledSession, data={"scheduler": "update"}, **settings)
        session.do_one_training_iteration(self.batch())
        weight = session.network[0].weight
        with weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf"))), \
                patch("torch.nn.utils.clip_grad_norm_") as clip, \
                self.assertRaisesRegex(FloatingPointError, "training.*mini-batch 2: non-finite gradient"):
            session.do_one_training_iteration(self.batch())
        clip.assert_not_called()
        self.assertEqual(session.optimizer_updates, 0)
        self.assertEqual(session.scheduler.last_epoch, 0)

        smoke = self.make_session({"max_batches": 3}, session_class=ScheduledSession,
                                  data={"scheduler": "update"}, **settings)
        with patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            smoke.train()
        self.assertEqual(clip.call_count, 2)
        self.assertEqual(smoke.optimizer_updates, 2)
        self.assertEqual(smoke.scheduler.last_epoch, 2)

    def test_legacy_training_nan_guard_raises_with_debugging_disabled(self):
        session = self.make_session(None)

        def invalid_loss(**kwargs):
            return torch.tensor(float("nan"))

        with patch.object(session, "loss_function", invalid_loss), self.assertRaisesRegex(FloatingPointError, "NaN loss"):
            session.do_one_training_iteration(self.batch())
