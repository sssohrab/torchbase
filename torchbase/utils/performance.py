"""Windowed, opt-in measurements for the training mini-batch loop."""

from time import perf_counter

import torch


class TrainingPerformance:
    def __init__(self, interval: int, device: torch.device, writer):
        self.interval = interval
        self.writer = writer
        self.cuda_device = device if device.type == "cuda" and torch.cuda.is_available() else None
        self.cuda_events = None
        if self.cuda_device is not None:
            self.cuda_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        self._reset_window()

    def _reset_window(self):
        self.batches = 0
        self.data_wait_seconds = 0.0
        self.metrics_seconds = 0.0
        self.logging_seconds = 0.0
        self.checkpoint_seconds = 0.0
        self._cuda_sample_recorded = False

    def _synchronize_cuda(self):
        if self.cuda_device is not None:
            torch.cuda.synchronize(self.cuda_device)

    def record_cuda_batch_start(self) -> bool:
        if self.cuda_events is None or self.batches != 0 or self._cuda_sample_recorded:
            return False
        self.cuda_events[0].record(torch.cuda.current_stream(self.cuda_device))
        return True

    def record_cuda_batch_end(self):
        self.cuda_events[1].record(torch.cuda.current_stream(self.cuda_device))
        self._cuda_sample_recorded = True

    def measure_batches(self, make_batches, progress):
        """Wrap one epoch's iterator without reading ahead or changing its state."""
        self._synchronize_cuda()
        started = waiting_since = perf_counter()
        previous_samples = progress.samples_total
        for batch in make_batches():
            self.data_wait_seconds += perf_counter() - waiting_since
            yield batch
            self.batches += 1
            if self.batches == self.interval:
                self._report(started, progress.samples_total - previous_samples, progress.iter_total)
                self._reset_window()
                previous_samples = progress.samples_total
                started = perf_counter()
            waiting_since = perf_counter()

        if self.batches:
            self.data_wait_seconds += perf_counter() - waiting_since
            self._report(started, progress.samples_total - previous_samples, progress.iter_total)

    def _report(self, started: float, samples: int, step: int):
        self._synchronize_cuda()
        elapsed = perf_counter() - started
        values = {
            "samples_per_second": samples / max(elapsed, 1e-9),
            "wall_seconds": elapsed,
            "batches": self.batches,
            "data_wait_seconds": self.data_wait_seconds,
            "metrics_seconds": self.metrics_seconds,
            "logging_seconds": self.logging_seconds,
            "checkpoint_seconds": self.checkpoint_seconds,
        }
        if self.cuda_device is not None:
            values.update({
                "cuda/allocated_bytes": torch.cuda.memory_allocated(self.cuda_device),
                "cuda/reserved_bytes": torch.cuda.memory_reserved(self.cuda_device),
                "cuda/peak_allocated_bytes": torch.cuda.max_memory_allocated(self.cuda_device),
                "cuda/peak_reserved_bytes": torch.cuda.max_memory_reserved(self.cuda_device),
            })
            if self._cuda_sample_recorded:
                values["cuda/first_batch_stream_ms"] = self.cuda_events[0].elapsed_time(self.cuda_events[1])
        for name, value in values.items():
            self.writer.add_scalar(f"training/performance/{name}", value, step)
