"""Replay captured training batches from before a failed operation mutated state."""

from copy import deepcopy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.test_session_resume import ScheduledSession
from torchbase.session import SAVED_CHECKPOINT_NAME
from torchbase.utils.session import RandomnessGeneratorStates


class FailingBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        raise RuntimeError("injected backward failure")


class ReplaySession(ScheduledSession):
    def init_network(self):
        self.setup_randomness = (torch.rand(()).item(), np.random.random(), random.random())
        self.fault = None
        network = super().init_network()
        network.register_buffer("persistent_counter", torch.zeros(()))
        network.register_buffer("scratch_counter", torch.zeros(()), persistent=False)
        return network

    def forward_pass(self, batch):
        if not self.network.training:
            return super().forward_pass(batch)
        draw = torch.rand_like(batch["inputs"])
        randomness = np.random.random() + random.random()
        if self.fault is not None and self.progress_train.iter_total == 3:
            self.failing_input = {
                "batch": deepcopy(batch), "torch_draw": draw.clone(), "randomness": randomness,
                "setup_randomness": self.setup_randomness,
                "network": deepcopy(self.network.state_dict()), "scratch_counter": self.network.scratch_counter.clone(),
                "optimizer": deepcopy(self.optimizer.state_dict()), "scheduler": deepcopy(self.scheduler.state_dict()),
                "gradients": [None if param.grad is None else param.grad.clone() for param in self.network.parameters()],
                "accumulation": (self._accumulated_batches, self._accumulated_samples),
                "progress": self.progress_train.state_dict(), "optimizer_updates": self.optimizer_updates,
                "metrics": deepcopy(self.value_logger_train.state_dict()),
            }
        self.network.persistent_counter.add_(1)
        self.network.scratch_counter.add_(1)
        batch["inputs"].add_(draw + randomness)
        outputs = super().forward_pass(batch)
        if self.fault is not None and self.progress_train.iter_total == 3:
            if self.fault == "forward":
                raise RuntimeError("injected forward failure")
            if self.fault == "backward":
                outputs["output"] = FailingBackward.apply(outputs["output"])
            if self.fault == "loss":
                outputs["output"] = outputs["output"] * float("nan")
        return outputs


class ExternalParameterSession(ReplaySession):
    def init_optimizer(self):
        self.offset = torch.nn.Parameter(torch.tensor(0.5))
        optimizer = super().init_optimizer()
        optimizer.add_param_group({"params": [self.offset], "lr": 0.01})
        return optimizer

    def forward_pass(self, batch):
        outputs = super().forward_pass(batch)
        return {**outputs, "output": outputs["output"] + self.offset}


class FailureReplayTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(RandomnessGeneratorStates().apply)
        epoch_runs = tempfile.TemporaryDirectory()
        self.addCleanup(epoch_runs.cleanup)
        self.runs = Path(epoch_runs.name)

    def make_session(self, *, capture=True, tag="capture", seed=None, session_class=ReplaySession):
        config = session_class.get_config(num_epochs=1)
        config["session"].update(accumulation_steps=2, checkpoint_interval=1, scheduler_interval="update",
                                 debug={"capture_failure": capture, "seed": seed})
        config["data"] = {"scheduler": "update", "size": 14}
        session = session_class(config, runs_parent_dir=str(self.runs), tag_postfix=tag)
        self.addCleanup(session.writer.close)
        return session

    def test_replays_forward_backward_and_nonfinite_failures_from_the_pre_forward_state(self):
        for fault, exception, message in (("forward", RuntimeError, "injected forward failure"),
                                           ("backward", RuntimeError, "injected backward failure"),
                                           ("loss", FloatingPointError, "non-finite loss")):
            with self.subTest(fault=fault):
                original = self.make_session(tag=fault)
                original.fault = fault
                checkpoint = Path(original.run_dir, "states", SAVED_CHECKPOINT_NAME)
                last_healthy = None
                save = original._save_checkpoint

                def remember_checkpoint(**kwargs):
                    nonlocal last_healthy
                    save(**kwargs)
                    if original.progress_train.iter_total == 3:
                        last_healthy = checkpoint.read_bytes()

                with patch.object(original, "_save_checkpoint", side_effect=remember_checkpoint), \
                        self.assertLogs("torchbase.utils.failure"), self.assertRaisesRegex(exception, message):
                    original()
                self.assertEqual(checkpoint.read_bytes(), last_healthy)
                self.assertEqual(original.failing_input["accumulation"], (1, 3))
                self.assertEqual(original.failing_input["optimizer_updates"], 1)
                self.assertTrue(any(gradient is not None for gradient in original.failing_input["gradients"]))
                self.assertEqual(original.network.scratch_counter.item(), 4)
                self.assertEqual(original.failing_input["scratch_counter"].item(), 3)

                artifact, = Path(original.run_dir, "failures").glob("*.pth")
                metadata = torch.load(artifact, weights_only=True)["metadata"]
                self.assertIn("mini-batch 4", metadata["location"])
                self.assertIn(message, metadata["exception"]["message"])
                self.assertEqual(metadata["torch"], str(torch.__version__))

                for draw in (torch.rand, np.random.rand):
                    draw(8)
                random.random()
                rng_before_replay = RandomnessGeneratorStates().to_dict()
                replayed = []

                def prepare(session):
                    # Real experiments can use this hook to reinstall their own runtime state or hooks.
                    session.fault = fault
                    replayed.append(session)

                with self.assertRaisesRegex(exception, message):
                    ReplaySession.replay_failure(artifact, runs_parent_dir=str(self.runs), prepare=prepare)
                replay, = replayed
                self.assertEqual(replay.failing_input["metrics"], original.failing_input["metrics"])
                for name, value in original.failing_input.items():
                    if name != "metrics":
                        torch.testing.assert_close(replay.failing_input[name], value, atol=0, rtol=0)
                self.assertEqual(RandomnessGeneratorStates().to_dict(), rng_before_replay)
                self.assertIn("_replay-", Path(replay.run_dir).name)
                self.assertFalse(Path(replay.run_dir, "states", SAVED_CHECKPOINT_NAME).exists())
                self.assertFalse(Path(replay.run_dir, "failures").exists())
                self.assertEqual(checkpoint.read_bytes(), last_healthy)

    def test_capture_preserves_successful_training_and_writes_no_artifact(self):
        expected = self.make_session(capture=False, seed=42, tag="without-capture")
        expected()
        expected_rng = RandomnessGeneratorStates().to_dict()
        actual = self.make_session(seed=42)
        actual()
        torch.testing.assert_close(actual.network.state_dict(), expected.network.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(actual.optimizer.state_dict(), expected.optimizer.state_dict(), atol=0, rtol=0)
        self.assertEqual(actual.scheduler.state_dict(), expected.scheduler.state_dict())
        self.assertEqual(actual.network.scratch_counter.item(), expected.network.scratch_counter.item())
        self.assertEqual(actual.progress_train.state_dict(), expected.progress_train.state_dict())
        self.assertEqual(actual.value_logger_train.state_dict(), expected.value_logger_train.state_dict())
        self.assertEqual(actual.seen_batches, expected.seen_batches)
        self.assertEqual(RandomnessGeneratorStates().to_dict(), expected_rng)
        self.assertFalse(Path(actual.run_dir, "failures").exists())

    def test_replay_restores_an_optimizer_only_parameter_and_its_pending_gradient(self):
        original = self.make_session(session_class=ExternalParameterSession)
        original.fault = "forward"
        with self.assertLogs("torchbase.utils.failure"), self.assertRaisesRegex(RuntimeError, "injected forward failure"):
            original()
        artifact, = Path(original.run_dir, "failures").glob("*.pth")
        self.assertNotEqual(original.offset.item(), 0.5)
        self.assertIsNotNone(original.offset.grad)

        with self.assertRaisesRegex(ValueError, "requires the session class"):
            ReplaySession.replay_failure(artifact, runs_parent_dir=str(self.runs))

        def prepare(session):
            torch.testing.assert_close(session.offset, original.offset, atol=0, rtol=0)
            torch.testing.assert_close(session.offset.grad, original.offset.grad, atol=0, rtol=0)
            session.fault = "forward"

        with self.assertRaisesRegex(RuntimeError, "injected forward failure"):
            ExternalParameterSession.replay_failure(artifact, runs_parent_dir=str(self.runs), prepare=prepare)

    def test_artifact_write_failure_does_not_replace_the_training_exception(self):
        original = self.make_session()
        original.fault = "forward"
        with patch("torchbase.utils.failure.atomic_torch_save", side_effect=OSError("disk full")), \
                self.assertLogs("torchbase.utils.failure") as log, \
                self.assertRaisesRegex(RuntimeError, "injected forward failure"):
            original()
        self.assertIn("disk full", log.output[0])
        checkpoint = torch.load(Path(original.run_dir, "states", SAVED_CHECKPOINT_NAME), weights_only=True)
        self.assertEqual(checkpoint["progress_train"]["iter_total"], 3)
        self.assertEqual(list(Path(original.run_dir, "failures").iterdir()), [])

    def test_snapshot_failure_allows_the_training_iteration_to_run(self):
        original = self.make_session()
        with patch("torchbase.utils.failure._encode", side_effect=TypeError("unsupported batch value")), \
                self.assertLogs("torchbase.utils.failure") as log:
            original()
        self.assertIn("unsupported batch value", log.output[0])
        self.assertEqual(original.progress_train.iter_total, 5)
        self.assertFalse(Path(original.run_dir, "failures").exists())

    def test_replay_rejects_a_recovery_checkpoint_before_creating_a_run(self):
        original = self.make_session(capture=False)
        original()
        checkpoint = Path(original.run_dir, "states", SAVED_CHECKPOINT_NAME)
        runs_before = set(self.runs.iterdir())
        with self.assertRaisesRegex(ValueError, "Expected a torchbase training failure snapshot"):
            ReplaySession.replay_failure(checkpoint, runs_parent_dir=str(self.runs))
        self.assertEqual(set(self.runs.iterdir()), runs_before)
