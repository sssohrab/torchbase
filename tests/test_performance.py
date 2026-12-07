"""Verify timing windows, CUDA reporting and recovery with reporting enabled."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import torch

from tests import test_session_resume
from torchbase.session import SAVED_CHECKPOINT_NAME
from torchbase.utils.logger import ProgressManager
from torchbase.utils.performance import TrainingPerformance
from torchbase.utils.session import RandomnessGeneratorStates, TrainingConfigSessionDict


PREFIX = "training/performance/"


class PerformanceTests(unittest.TestCase):
    def assert_nested_equal(self, actual, expected):
        test_session_resume.TrainingBaseSessionResumeUnitTest.assert_nested_equal(self, actual, expected)

    def test_interval_validation(self):
        config = test_session_resume.ResumeSession.get_config()["session"]
        self.assertIsNone(TrainingConfigSessionDict(config).performance_interval)
        self.assertEqual(TrainingConfigSessionDict(dict(config, performance_interval=2)).performance_interval, 2)
        for interval in (True, 0, -1, 1.5, "2"):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "performance_interval"):
                TrainingConfigSessionDict(dict(config, performance_interval=interval))

    def test_window_tags_timing_and_short_tail_without_cuda(self):
        now = 0.0

        def batches():
            nonlocal now
            for size in (4, 4, 1):
                now += 2.0
                yield size
            now += 1.0

        progress = ProgressManager()
        progress.increment_iter(11)
        writer = Mock()
        with patch("torch.cuda.is_available", return_value=False), patch("torch.cuda.synchronize") as synchronize, \
                patch("torchbase.utils.performance.perf_counter", side_effect=lambda: now):
            performance = TrainingPerformance(2, torch.device("cuda:0"), writer)
            for size in performance.measure_batches(batches, progress):
                self.assertFalse(performance.record_cuda_batch_start())
                progress.increment_iter(size)
                performance.metrics_seconds += 1
                performance.logging_seconds += 2
                performance.checkpoint_seconds += 3
                now += 8.0
        synchronize.assert_not_called()
        by_step = {3: {}, 4: {}}
        for event in writer.add_scalar.call_args_list:
            tag, value, step = event.args
            by_step[step][tag.removeprefix(PREFIX)] = value
        self.assertEqual(writer.add_scalar.call_count, 14)
        self.assertEqual(by_step, {
            3: {"batches": 2, "wall_seconds": 20, "samples_per_second": 8 / 20, "data_wait_seconds": 4,
                "metrics_seconds": 2, "logging_seconds": 4, "checkpoint_seconds": 6},
            4: {"batches": 1, "wall_seconds": 11, "samples_per_second": 1 / 11, "data_wait_seconds": 3,
                "metrics_seconds": 1, "logging_seconds": 2, "checkpoint_seconds": 3},
        })

    def test_cuda_uses_configured_device_and_synchronizes_at_report_boundaries(self):
        device = torch.device("cuda:1")
        writer = Mock()
        stream = Mock()
        start, end = Mock(), Mock()
        start.elapsed_time.return_value = 12.5
        progress = ProgressManager()
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.Event", side_effect=[start, end]) as events, \
                patch("torch.cuda.current_stream", return_value=stream) as current_stream, \
                patch("torch.cuda.synchronize") as synchronize, \
                patch("torch.cuda.memory_allocated", return_value=11) as allocated, \
                patch("torch.cuda.memory_reserved", return_value=23) as reserved, \
                patch("torch.cuda.max_memory_allocated", return_value=37) as peak_allocated, \
                patch("torch.cuda.max_memory_reserved", return_value=41) as peak_reserved:
            performance = TrainingPerformance(2, device, writer)
            for size in performance.measure_batches(lambda: (4, 4, 1), progress):
                if performance.record_cuda_batch_start():
                    performance.record_cuda_batch_end()
                progress.increment_iter(size)
        self.assertEqual(events.call_args_list, [call(enable_timing=True)] * 2)
        self.assertEqual(synchronize.call_args_list, [call(device)] * 3)
        self.assertEqual(current_stream.call_args_list, [call(device)] * 4)
        self.assertEqual(start.record.call_args_list, [call(stream)] * 2)
        self.assertEqual(end.record.call_args_list, [call(stream)] * 2)
        self.assertEqual(start.elapsed_time.call_args_list, [call(end)] * 2)
        for reader, tag, value in (
            (allocated, "allocated_bytes", 11), (reserved, "reserved_bytes", 23),
            (peak_allocated, "peak_allocated_bytes", 37), (peak_reserved, "peak_reserved_bytes", 41),
        ):
            self.assertEqual(reader.call_args_list, [call(device)] * 2)
            for step in (2, 3):
                writer.add_scalar.assert_any_call(f"{PREFIX}cuda/{tag}", value, step)
        writer.add_scalar.assert_any_call(f"{PREFIX}cuda/first_batch_stream_ms", 12.5, 2)
        writer.add_scalar.assert_any_call(f"{PREFIX}cuda/first_batch_stream_ms", 12.5, 3)

    def test_reporting_preserves_rng_and_exact_resume(self):
        self.addCleanup(RandomnessGeneratorStates().apply)
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)

        def make_session(interval, tag, source=None):
            config = test_session_resume.ResumeSession.get_config(num_epochs=2)
            config["session"].update(checkpoint_interval=1, accumulation_steps=2, performance_interval=interval)
            config["data"]["size"] = 14
            session = test_session_resume.ResumeSession(config, storage.name, create_run_dir_afresh=source is None,
                                                        source_run_dir_tag=source, tag_postfix=tag)
            self.addCleanup(session.writer.close)
            return session

        def checkpoint(session):
            return torch.load(Path(session.run_dir, "states", SAVED_CHECKPOINT_NAME), weights_only=True)

        test_session_resume.TrainingBaseSessionResumeUnitTest.seed()
        reference = make_session(None, "reference")
        with patch.object(reference.writer, "add_scalar", wraps=reference.writer.add_scalar) as writer:
            reference.train()
        self.assertFalse(any(event.args[0].startswith(PREFIX) for event in writer.call_args_list))
        expected_rng = RandomnessGeneratorStates().to_dict()

        test_session_resume.TrainingBaseSessionResumeUnitTest.seed()
        interrupted = make_session(2, "interrupted")
        save = interrupted._save_checkpoint

        def stop_after_third_batch(**kwargs):
            save(**kwargs)
            if interrupted.progress_train.iter_current_epoch == 3:
                raise KeyboardInterrupt

        with patch.object(interrupted, "_save_checkpoint", side_effect=stop_after_third_batch):
            with self.assertRaises(KeyboardInterrupt):
                interrupted()
        self.assertIsNone(interrupted._training_performance)
        self.assertEqual(checkpoint(interrupted)["accumulation"]["batches"], 1)

        resumed = make_session(3, None, source=Path(interrupted.run_dir).name)
        with patch.object(resumed.writer, "add_scalar", wraps=resumed.writer.add_scalar) as writer:
            resumed.train()
        self.assertEqual(RandomnessGeneratorStates().to_dict(), expected_rng)
        self.assert_nested_equal(checkpoint(resumed), checkpoint(reference))
        window_batches = [event.args[1:] for event in writer.call_args_list
                          if event.args[0] == f"{PREFIX}batches"]
        self.assertEqual(window_batches, [(2, 5), (3, 8), (2, 10)])
        for name in ("data_wait_seconds", "checkpoint_seconds", "metrics_seconds", "logging_seconds"):
            measurements = [event.args[1] for event in writer.call_args_list if event.args[0] == PREFIX + name]
            self.assertEqual(len(measurements), 3)
            self.assertTrue(all(value > 0 for value in measurements))

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    def test_native_cuda_events_and_allocator_statistics(self):
        device = torch.device("cuda:0")
        writer = Mock()
        progress = ProgressManager()
        performance = TrainingPerformance(2, device, writer)
        for _ in performance.measure_batches(lambda: (0,), progress):
            self.assertTrue(performance.record_cuda_batch_start())
            buffer = torch.ones(1024, device=device)
            performance.record_cuda_batch_end()
            progress.increment_iter(1)
        values = {tag: value for tag, value, _ in (event.args for event in writer.add_scalar.call_args_list)}
        self.assertGreater(values[f"{PREFIX}cuda/first_batch_stream_ms"], 0)
        self.assertGreaterEqual(values[f"{PREFIX}cuda/allocated_bytes"], buffer.nbytes)
        self.assertGreaterEqual(values[f"{PREFIX}cuda/peak_allocated_bytes"], values[f"{PREFIX}cuda/allocated_bytes"])
        self.assertGreaterEqual(values[f"{PREFIX}cuda/reserved_bytes"], values[f"{PREFIX}cuda/allocated_bytes"])
