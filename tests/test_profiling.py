"""Check opt-in sampling and traces without requiring GPU CI."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import torch

from tests import test_amp, test_session_resume
from torchbase.utils.logger import ProgressManager
from torchbase.utils.profiling import GPUUtilization, TrainingProfiler
from torchbase.utils.session import RandomnessGeneratorStates, TrainingConfigSessionDict


PREFIX = "training/performance/cuda"
CPU_PROFILER = torch.profiler.ProfilerActivity.CPU in torch.profiler.supported_activities()
CUDA_PROFILER = torch.cuda.is_available() and torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()


class NvmlError(Exception):
    pass


class GPUUtilizationTests(unittest.TestCase):
    def test_sampling_uses_cuda_uuid_and_reports_transient_unavailability(self):
        nvml = Mock(NVMLError=NvmlError)
        uuid = "12345678-1234-5678-abcd-123456789012"
        device = torch.device("cuda:1")
        writer = Mock()
        nvml.nvmlDeviceGetUtilizationRates.side_effect = [NvmlError("busy"), SimpleNamespace(gpu=0),
                                                         SimpleNamespace(gpu=101), SimpleNamespace(gpu=61)]
        with patch("torch.version.cuda", "12.8"), patch("torchbase.utils.profiling.import_module", return_value=nvml), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(uuid=uuid)) as properties, \
                patch("torch.cuda.synchronize") as synchronize, self.assertLogs("torchbase.utils.profiling", "WARNING"):
            sampler = GPUUtilization(2, device, writer)
            for step in range(1, 9):
                sampler.sample(step)
            sampler.close()
            sampler.close()
        properties.assert_called_once_with(device)
        nvml.nvmlInit.assert_called_once_with()
        nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with(f"GPU-{uuid}")
        nvml.nvmlDeviceGetHandleByIndex.assert_not_called()
        self.assertEqual(nvml.nvmlDeviceGetUtilizationRates.call_count, 4)
        nvml.nvmlShutdown.assert_called_once_with()
        synchronize.assert_not_called()
        self.assertEqual(writer.add_scalar.call_args_list, [
            call(f"{PREFIX}/utilization_available", 0, 2),
            call(f"{PREFIX}/utilization_available", 1, 4),
            call(f"{PREFIX}/utilization_percent", 0, 4),
            call(f"{PREFIX}/utilization_available", 0, 6),
            call(f"{PREFIX}/utilization_available", 1, 8),
            call(f"{PREFIX}/utilization_percent", 61, 8),
        ])

    def test_missing_dependency_and_mig_do_not_report_percent(self):
        writer = Mock()
        with patch("torch.version.cuda", "12.8"), \
                patch("torchbase.utils.profiling.import_module", side_effect=ImportError("missing")) as load, \
                self.assertLogs("torchbase.utils.profiling", "WARNING") as warnings:
            sampler = GPUUtilization(1, torch.device("cuda:0"), writer)
            sampler.sample(1)
            sampler.sample(2)
            sampler.close()
        load.assert_called_once_with("pynvml")
        self.assertEqual(len(warnings.output), 1)
        self.assertIn("nvidia-ml-py", warnings.output[0])

        nvml = Mock(NVMLError=NvmlError)
        with patch("torch.version.cuda", "12.8"), patch("torchbase.utils.profiling.import_module", return_value=nvml), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(uuid="MIG-uuid")), \
                self.assertLogs("torchbase.utils.profiling", "WARNING"):
            sampler = GPUUtilization(1, torch.device("cuda:0"), writer)
            sampler.sample(3)
        nvml.nvmlInit.assert_not_called()
        self.assertEqual(writer.add_scalar.call_args_list,
                         [call(f"{PREFIX}/utilization_available", 0, step) for step in (1, 2, 3)])

    def test_handle_resolution_failure_releases_nvml(self):
        nvml = Mock(NVMLError=NvmlError)
        nvml.nvmlDeviceGetHandleByUUID.side_effect = NvmlError("missing device")
        writer = Mock()
        with patch("torch.version.cuda", "12.8"), patch("torchbase.utils.profiling.import_module", return_value=nvml), \
                patch("torch.cuda.get_device_properties",
                      return_value=SimpleNamespace(uuid="GPU-12345678-1234-5678-abcd-123456789012")), \
                self.assertLogs("torchbase.utils.profiling", "WARNING"):
            sampler = GPUUtilization(1, torch.device("cuda:0"), writer)
            sampler.sample(1)
            sampler.close()
        nvml.nvmlShutdown.assert_called_once_with()
        writer.add_scalar.assert_called_once_with(f"{PREFIX}/utilization_available", 0, 1)


class TrainingProfileTests(unittest.TestCase):
    def setUp(self):
        self.storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.storage.cleanup)
        self.addCleanup(RandomnessGeneratorStates().apply)

    def make_session(self, *, source=None, tag="profile", **settings):
        config = test_session_resume.ResumeSession.get_config(num_epochs=1)
        config["session"].update(checkpoint_interval=1, **settings)
        config["data"]["size"] = 11
        session = test_session_resume.ResumeSession(config, self.storage.name, create_run_dir_afresh=source is None,
                                                    source_run_dir_tag=source, tag_postfix=tag if source is None else None)
        self.addCleanup(session.writer.close)
        return session

    def assert_nested_equal(self, actual, expected):
        test_session_resume.TrainingBaseSessionResumeUnitTest.assert_nested_equal(self, actual, expected)

    def test_configuration_defaults_and_bounds(self):
        session = test_session_resume.ResumeSession.get_config()["session"]
        defaults = TrainingConfigSessionDict(session)
        self.assertIsNone(defaults.training_profile)
        self.assertIsNone(defaults.gpu_utilization_interval)
        for value in (True, 0, -2, 1.5):
            with self.subTest(interval=value), self.assertRaisesRegex(ValueError, "gpu_utilization_interval"):
                TrainingConfigSessionDict(dict(session, gpu_utilization_interval=value))
        for value in (False, {}, {"start_batch": 0, "num_batches": 1}, {"start_batch": 1, "num_batches": 21}):
            with self.subTest(profile=value), self.assertRaisesRegex(ValueError, "training_profile"):
                TrainingConfigSessionDict(dict(session, training_profile=value))
        profile = {"start_batch": 1, "num_batches": 20}
        config = TrainingConfigSessionDict(dict(session, training_profile=profile))
        profile["start_batch"] = 2
        self.assertEqual(config.training_profile, {"start_batch": 1, "num_batches": 20})

    @staticmethod
    def trace_events(run_dir):
        return json.loads(Path(run_dir, "profiles", "training.json").read_text())["traceEvents"]

    @unittest.skipUnless(CPU_PROFILER, "requires PyTorch CPU profiler")
    def test_trace_window_resumes_without_changing_training_state(self):
        test_session_resume.TrainingBaseSessionResumeUnitTest.seed()
        expected = self.make_session(tag="expected")
        expected.train()
        expected_rng = RandomnessGeneratorStates().to_dict()
        self.assertFalse(Path(expected.run_dir, "profiles").exists())

        test_session_resume.TrainingBaseSessionResumeUnitTest.seed()
        original = self.make_session()
        save = original._save_checkpoint

        def interrupt_after_save(**kwargs):
            save(**kwargs)
            if original.progress_train.iter_total == 1:
                raise KeyboardInterrupt

        with patch.object(original, "_save_checkpoint", side_effect=interrupt_after_save):
            with self.assertRaises(KeyboardInterrupt):
                original()

        resumed = self.make_session(source=Path(original.run_dir).name, gpu_utilization_interval=2, performance_interval=2,
                                    training_profile={"start_batch": 1, "num_batches": 3})
        with self.assertLogs("torchbase.utils.profiling", "WARNING") as warnings, \
                patch.object(resumed.writer, "add_scalar", wraps=resumed.writer.add_scalar) as writer:
            resumed.train()
        self.assertTrue(any("requires an NVIDIA CUDA session" in entry for entry in warnings.output))
        availability = [entry.args for entry in writer.call_args_list if entry.args[0].startswith(PREFIX + "/utilization")]
        self.assertEqual(availability, [(f"{PREFIX}/utilization_available", 0, step) for step in (2, 4)])
        tags = [event.get("name") for event in self.trace_events(resumed.run_dir)]
        self.assertEqual(tags.count("torchbase/train_batch"), 2)
        self.assertEqual(tags.count("torchbase/checkpoint"), 2)
        self.assertIn("torchbase/data_wait", tags)
        self.assertEqual(list(Path(resumed.run_dir, "profiles").iterdir()), [Path(resumed.run_dir, "profiles/training.json")])
        states = [torch.load(Path(session.run_dir, "states/checkpoint.pth"), weights_only=True)
                  for session in (resumed, expected)]
        self.assert_nested_equal(*states)
        self.assertEqual(RandomnessGeneratorStates().to_dict(), expected_rng)

    def test_interrupted_training_stops_profiler_and_closes_sampler(self):
        session = self.make_session(gpu_utilization_interval=1, training_profile={"start_batch": 1, "num_batches": 2})
        profile = Mock()
        with patch("torch.profiler.profile", return_value=profile), \
                patch("torchbase.session.GPUUtilization") as utilization, \
                patch.object(session, "do_one_training_iteration", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                session()
        profile.start.assert_called_once_with()
        profile.stop.assert_called_once_with()
        profile.export_chrome_trace.assert_not_called()
        utilization.return_value.close.assert_called_once_with()
        self.assertIsNone(session._training_profiler)
        self.assertIsNone(session._gpu_utilization)

    def test_profiler_start_failure_leaves_training_running(self):
        session = self.make_session(training_profile={"start_batch": 1, "num_batches": 2})
        profile = Mock()
        profile.start.side_effect = RuntimeError("profiler unavailable")
        with patch("torch.profiler.profile", return_value=profile), \
                self.assertLogs("torchbase.utils.profiling", "WARNING") as warnings:
            session.train()
        self.assertTrue(any("Could not start the training profiler" in entry for entry in warnings.output))
        self.assertEqual(session.progress_train.iter_total, 4)
        profile.start.assert_called_once_with()
        self.assertFalse(Path(session.run_dir, "profiles").exists())

    def test_short_epoch_exports_one_trace_and_failed_export_keeps_it(self):
        settings = {"start_batch": 2, "num_batches": 3}
        profiler = TrainingProfiler(settings, torch.device("cpu"), self.storage.name)
        progress = ProgressManager()
        profile = Mock()
        profile.export_chrome_trace.side_effect = lambda path: Path(path).write_text('{"traceEvents": []}')

        with patch("torch.profiler.profile", return_value=profile):
            for epoch in range(2):
                for _ in profiler.measure_batches([1, 2], progress):
                    progress.increment_iter(1)
        profile.start.assert_called_once_with()
        profile.export_chrome_trace.assert_called_once()
        saved = profiler.path.read_bytes()

        profiler = TrainingProfiler(settings, torch.device("cpu"), self.storage.name)
        profile.export_chrome_trace.side_effect = OSError("disk full")
        with patch("torch.profiler.profile", return_value=profile), self.assertLogs("torchbase.utils.profiling", "WARNING"):
            for _ in profiler.measure_batches([1, 2], ProgressManager(iter_total=1)):
                pass
        self.assertEqual(profiler.path.read_bytes(), saved)

    @unittest.skipUnless(CUDA_PROFILER and importlib.util.find_spec("pynvml") is not None,
                         "requires CUDA profiling and nvidia-ml-py")
    def test_cuda_trace_and_device_utilization(self):
        config = test_amp.MixedPrecisionTests.config("cuda:0")
        config["session"].update(gpu_utilization_interval=2, training_profile={"start_batch": 2, "num_batches": 2})
        session = test_amp.PrecisionSession(config, self.storage.name)
        self.addCleanup(session.writer.close)
        with patch.object(session.writer, "add_scalar", wraps=session.writer.add_scalar) as writer:
            session.train()
        values = [entry.args[1:] for entry in writer.call_args_list
                  if entry.args[0] == f"{PREFIX}/utilization_percent"]
        self.assertEqual([step for _, step in values], [2, 4])
        self.assertTrue(all(0 <= value <= 100 for value, _ in values))
        self.assertTrue(any(event.get("cat") == "kernel" for event in self.trace_events(session.run_dir)))
