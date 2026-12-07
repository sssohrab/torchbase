"""Mixed-precision tests with a native CPU scaler for CPU-only CI."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tests import test_session_resume
from torchbase.session import SAVED_CHECKPOINT_NAME
from torchbase.utils.session import RandomnessGeneratorStates, TrainingConfigSessionDict


class PrecisionSession(test_session_resume.ScheduledSession):
    def __init__(self, *args, **kwargs):
        self.forward_dtypes = {"training": set(), "validation": set()}
        self.loss_autocast = set()
        super().__init__(*args, **kwargs)

    def init_optimizer(self):
        if self.config_data.get("cpu_scaler"):
            self._grad_scaler = torch.amp.GradScaler("cpu")
        return super().init_optimizer()

    def forward_pass(self, mini_batch):
        inputs = mini_batch["inputs"].to(self.device)
        inputs = inputs + torch.rand_like(inputs) * 0.01
        output = self.network(inputs)
        phase = "training" if self.network.training else "validation"
        self.forward_dtypes[phase].add(output.dtype)
        return {"output": output, "target": mini_batch["target"].to(self.device)}

    def loss_function(self, *, output, target):
        self.loss_autocast.add(torch.is_autocast_enabled("cuda"))
        return torch.nn.functional.mse_loss(output, target) * 0.001


class MixedPrecisionTests(unittest.TestCase):
    def setUp(self):
        self.storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.storage.cleanup)
        self.addCleanup(RandomnessGeneratorStates().apply)
        if torch.cuda.is_available():
            self.addCleanup(torch.cuda.set_rng_state_all, torch.cuda.get_rng_state_all())

    @staticmethod
    def config(device="cpu", precision="full", *, cpu_scaler=False):
        config = test_session_resume.ResumeSession.get_config(num_epochs=1)
        config["session"].update(precision=precision, device_name=device, checkpoint_interval=1,
                                 accumulation_steps=2, max_grad_norm=0.001, scheduler_interval="update")
        config["data"].update(size=14, scheduler="update", cpu_scaler=cpu_scaler)
        return config

    def make_session(self, config, tag="amp", *, resume=None, warm_start=None):
        source = resume if resume is not None else warm_start
        session = PrecisionSession(config, self.storage.name, create_run_dir_afresh=resume is None,
                                   source_run_dir_tag=Path(source.run_dir).name if source else None,
                                   tag_postfix=tag if resume is None else None)
        self.addCleanup(session.writer.close)
        return session

    @staticmethod
    def checkpoint_path(session):
        return Path(session.run_dir, "states", SAVED_CHECKPOINT_NAME)

    @staticmethod
    def overflow(gradient):
        return torch.full_like(gradient, float("inf"))

    def test_configuration_defaults_to_full_and_rejects_unknown_precision(self):
        config = test_session_resume.ResumeSession.get_config()["session"]
        self.assertEqual(TrainingConfigSessionDict(config).precision, "full")
        for invalid in (None, True, {}, "amp", "FP16"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "precision"):
                TrainingConfigSessionDict(dict(config, precision=invalid))

    def test_mixed_precision_requires_available_cuda_and_native_bf16(self):
        for mode in ("fp16", "bf16"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "requires an available CUDA"):
                self.make_session(self.config(precision=mode))
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "requires an available CUDA"):
                self.make_session(self.config("cuda:0", "fp16"))
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "cuda:1 is unavailable"):
                self.make_session(self.config("cuda:1", "fp16"))
            with patch("torch.cuda.device"), patch("torch.cuda.is_bf16_supported", return_value=False) as supported:
                with self.assertRaisesRegex(ValueError, "requires native bfloat16 support"):
                    self.make_session(self.config("cuda:0", "bf16"))
            supported.assert_called_once_with(including_emulation=False)
        self.assertEqual(list(Path(self.storage.name).iterdir()), [])

    def test_unindexed_cuda_uses_the_selected_device_and_requested_autocast_dtype(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2), \
                patch("torch.cuda.current_device", return_value=1), \
                patch("torch.cuda.device") as device_scope, \
                patch("torch.cuda.is_bf16_supported", return_value=True), \
                patch("torch.amp.GradScaler") as scaler, patch("torch.autocast") as autocast, \
                patch.object(PrecisionSession, "_initialize_run"):
            for precision, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                with self.subTest(precision=precision):
                    session = PrecisionSession(self.config("cuda", precision), self.storage.name)
                    device_scope.assert_called_once_with(torch.device("cuda:1"))
                    session._autocast()
                    autocast.assert_called_once_with(device_type="cuda", dtype=dtype)
                    device_scope.reset_mock()
                    autocast.reset_mock()
            scaler.assert_called_once_with("cuda")

    def exercise_window_resume(self, config, dtype):
        device = torch.device(config["session"]["device_name"])
        scaled = config["session"]["precision"] == "fp16" or config["data"]["cpu_scaler"]

        def run(session, *, interrupted=False):
            initial_scale = session._grad_scaler.get_scale() if scaled else None
            initial_parameters = [parameter.detach().clone() for parameter in session.network.parameters()]
            save = session._save_checkpoint
            if scaled:
                hook = session.network[0].weight.register_hook(self.overflow)
                self.addCleanup(hook.remove)

            def checkpoint(*args, **kwargs):
                save(*args, **kwargs)
                batch = session.progress_train.iter_current_epoch
                if scaled and batch == 1:
                    hook.remove()
                    self.assertEqual(session._grad_scaler.get_scale(), initial_scale)
                if scaled and batch == 2:
                    self.assertEqual(session.optimizer_updates, 0)
                    self.assertEqual(session.scheduler.last_epoch, 0)
                    self.assertEqual(session.optimizer.state, {})
                    self.assertEqual(session._grad_scaler.get_scale(), initial_scale / 2)
                    for parameter, before in zip(session.network.parameters(), initial_parameters):
                        torch.testing.assert_close(parameter, before, rtol=0, atol=0)
                if interrupted and batch == 3:
                    raise KeyboardInterrupt

            with patch.object(session, "_save_checkpoint", side_effect=checkpoint), \
                    patch.object(session.writer, "add_scalar", wraps=session.writer.add_scalar) as writer:
                if interrupted:
                    with self.assertRaises(KeyboardInterrupt):
                        session.train()
                else:
                    session.train()
            return [(float(call.args[1]), call.args[2]) for call in writer.call_args_list
                    if call.args[0] == "training/optimizer/grad_norm"]

        test_session_resume.TrainingBaseSessionResumeUnitTest.seed()
        expected = self.make_session(config, tag="uninterrupted")
        norms = run(expected)
        expected_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
        self.assertEqual(expected.optimizer_updates, 2 if scaled else 3)
        self.assertEqual(expected.scheduler.last_epoch, expected.optimizer_updates)
        self.assertEqual([step for _, step in norms], list(range(1, expected.optimizer_updates + 1)))
        self.assertTrue(all(0 < norm < 1 for norm, _ in norms))
        self.assertTrue(any(norm > config["session"]["max_grad_norm"] for norm, _ in norms))
        self.assertEqual(expected.forward_dtypes, {"training": {dtype}, "validation": {dtype}})
        self.assertEqual(expected.loss_autocast, {device.type == "cuda"})
        self.assertEqual({parameter.dtype for parameter in expected.network.parameters()}, {torch.float32})
        self.assertEqual("grad_scaler" in expected._optimizer_state(), scaled)

        test_session_resume.TrainingBaseSessionResumeUnitTest.seed()
        original = self.make_session(config, tag="interrupted")
        run(original, interrupted=True)
        checkpoint = torch.load(self.checkpoint_path(original), map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["accumulation"]["batches"], 1)
        recovered = self.make_session(config, resume=original)
        self.assertEqual(recovered._accumulated_samples, 3)
        if scaled:
            self.assertEqual(recovered._grad_scaler.state_dict(), checkpoint["grad_scaler"])
        for parameter, before in zip(recovered.network.parameters(), original.network.parameters()):
            torch.testing.assert_close(parameter.grad, before.grad, rtol=0, atol=0)
        recovered.train()
        actual_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
        self.assertTrue(torch.equal(actual_rng, expected_rng))
        actual_checkpoint = torch.load(self.checkpoint_path(recovered), weights_only=True, map_location="cpu")
        expected_checkpoint = torch.load(self.checkpoint_path(expected), weights_only=True, map_location="cpu")
        for key in ("network", "optimizer", "scheduler", "optimizer_updates", "rng_state", "validation"):
            self.assert_nested_equal(actual_checkpoint[key], expected_checkpoint[key])
        if scaled:
            self.assertEqual(recovered._grad_scaler.state_dict(), expected._grad_scaler.state_dict())
        return original

    def assert_nested_equal(self, actual, expected):
        test_session_resume.TrainingBaseSessionResumeUnitTest.assert_nested_equal(self, actual, expected)

    def test_native_scaler_checkpoint_recovers_scaled_window_and_rejects_missing_state(self):
        config = self.config(cpu_scaler=True)
        original = self.exercise_window_resume(config, torch.float32)
        path = self.checkpoint_path(original)
        checkpoint = torch.load(path, weights_only=True)
        del checkpoint["grad_scaler"]
        torch.save(checkpoint, path)
        with self.assertRaisesRegex(ValueError, "gradient scaler state is missing"):
            self.make_session(config, resume=original)

    def test_strict_debug_and_single_batch_overflow(self):
        batch = {"inputs": torch.ones(3, 2), "target": torch.ones(3, 1)}
        config = self.config(cpu_scaler=True)
        config["session"].update(accumulation_steps=1, max_grad_norm=None)
        session = self.make_session(config)
        with session.network[0].weight.register_hook(self.overflow):
            session.do_one_training_iteration(batch)
        self.assertEqual(session.optimizer_updates, 0)
        self.assertEqual(session.scheduler.last_epoch, 0)
        self.assertTrue(all(parameter.grad is None for parameter in session.network.parameters()))
        session.do_one_training_iteration(batch)
        self.assertEqual(session.optimizer_updates, 1)
        config["session"]["debug"] = {}
        debug = self.make_session(config, tag="debug")
        with debug.network[0].weight.register_hook(self.overflow):
            with self.assertRaisesRegex(FloatingPointError, "non-finite gradient"):
                debug.do_one_training_iteration(batch)
        self.assertEqual(debug.optimizer_updates, 0)
        self.assertEqual(debug._grad_scaler.get_scale(), torch.amp.GradScaler("cpu").get_scale())

    def test_scaled_batch_without_optimizer_gradients_does_not_advance_schedule(self):
        config = self.config(cpu_scaler=True)
        config["session"]["accumulation_steps"] = 1
        session = self.make_session(config)
        batch = {"inputs": torch.ones(3, 2), "target": torch.ones(3, 1)}

        def detached_loss(*, output):
            return output.detach().mean().requires_grad_()

        with patch.object(session, "loss_function", detached_loss):
            session.do_one_training_iteration(batch)
        self.assertEqual(session.optimizer_updates, 0)
        self.assertEqual(session.scheduler.last_epoch, 0)
        session.do_one_training_iteration(batch)
        self.assertEqual(session.optimizer_updates, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    def test_cuda_fp16_resume_and_precision_changes(self):
        # When available, use GPU 1 while the caller remains on GPU 0.
        device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        with torch.cuda.device(0):
            config = self.config(device, "fp16")
            original = self.exercise_window_resume(config, torch.float16)
            self.assertEqual(torch.cuda.current_device(), 0)

            full = self.config(device, "full")
            with self.assertRaisesRegex(ValueError, "checkpoint setting 'precision'"):
                self.make_session(full, resume=original)
            warm = self.make_session(full, tag="warm-start", warm_start=original)
            path = self.checkpoint_path(original)
            legacy = torch.load(path, map_location="cpu", weights_only=True)
            for name, parameter in warm.network.state_dict().items():
                torch.testing.assert_close(parameter.cpu(), legacy["network"][name], rtol=0, atol=0)
            self.assertIsNone(warm._grad_scaler)
            self.assertEqual(warm.optimizer_updates, 0)

            del legacy["format_version"], legacy["resume_settings"], legacy["grad_scaler"]
            torch.save(legacy, path)
            with self.assertRaisesRegex(ValueError, "checkpoint setting 'precision'"):
                self.make_session(config, resume=original)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    def test_cuda_bf16_autocast_and_resume(self):
        with torch.cuda.device(0):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                self.skipTest("requires a CUDA GPU with native BF16")
            self.exercise_window_resume(self.config("cuda:0", "bf16"), torch.bfloat16)
