"""Opt-in device sampling and bounded PyTorch traces."""

from contextlib import nullcontext
from importlib import import_module
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import torch


_log = logging.getLogger(__name__)
_END_OF_BATCHES = object()


class GPUUtilization:
    """Read NVIDIA device-wide utilization without synchronizing CUDA."""

    def __init__(self, interval: int, device: torch.device, writer):
        self.interval = interval
        self.device = device
        self.writer = writer
        self._nvml = self._handle = None
        self._initialized = self._attempted = self._warned = False

    def _warn(self, error):
        if not self._warned:
            _log.warning("GPU utilization unavailable on %s: %s", self.device, error)
            self._warned = True

    def _initialize(self):
        self._attempted = True
        if self.device.type != "cuda" or torch.version.cuda is None:
            self._warn("requires an NVIDIA CUDA session")
            return
        try:
            self._nvml = import_module("pynvml")
        except (ImportError, OSError) as error:
            self._warn(f"could not load nvidia-ml-py ({error})")
            return
        try:
            properties = torch.cuda.get_device_properties(self.device)
            # CUDA ordinals can be reordered or hidden. Query the physical GPU
            # by UUID and never fall back to using an NVML ordinal.
            uuid = UUID(str(getattr(properties, "uuid", "")).removeprefix("GPU-"))
            self._nvml.nvmlInit()
            self._initialized = True
            self._handle = self._nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        except (self._nvml.NVMLError, RuntimeError, ValueError) as error:
            self._warn(f"could not resolve an NVIDIA GPU by UUID ({error})")
            self.close()

    def sample(self, step: int):
        if step % self.interval:
            return
        if not self._attempted:
            self._initialize()
        value = None
        if self._handle is not None:
            try:
                value = self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                if not 0 <= value <= 100:
                    self._warn("NVML returned an invalid utilization reading")
                    value = None
            except self._nvml.NVMLError as error:
                self._warn(error)
        prefix = "training/performance/cuda"
        self.writer.add_scalar(f"{prefix}/utilization_available", int(value is not None), step)
        if value is not None:
            self.writer.add_scalar(f"{prefix}/utilization_percent", value, step)

    def close(self):
        if self._initialized:
            self._initialized = False
            self._handle = None
            try:
                self._nvml.nvmlShutdown()
            except self._nvml.NVMLError as error:
                _log.warning("Could not shut down NVML: %s", error)


class TrainingProfiler:
    """Capture one short batch window, with at most one exported trace per run."""

    def __init__(self, settings: dict[str, int], device: torch.device, run_dir: str):
        self.first_batch = settings["start_batch"]
        self.end_batch = self.first_batch + settings["num_batches"]
        self.device = device
        self.path = Path(run_dir, "profiles", "training.json")
        self._profile = None
        self._remaining = self._captured = 0
        self._finished = False

    @property
    def active(self):
        return self._profile is not None

    def _start(self, batch: int):
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            if torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            else:
                _log.warning("CUDA profiler activity is unavailable. Capturing CPU activity.")
        try:
            profile = torch.profiler.profile(activities=activities)
            profile.start()
        except RuntimeError as error:
            _log.warning("Could not start the training profiler: %s", error)
            self._finished = True
            return
        self._profile = profile
        self._remaining = self.end_batch - batch
        self._captured = 0

    def region(self, name: str):
        return torch.profiler.record_function(f"torchbase/{name}") if self.active else nullcontext()

    def measure_batches(self, batches, progress):
        iterator = None
        while not self._finished:
            batch_number = progress.iter_total + 1
            if batch_number >= self.end_batch:
                break
            # Initialize the loader before profiling. Creating its first
            # iterator can fork workers, which must not inherit a live trace.
            first_fetch = iterator is None
            if not first_fetch and not self.active and batch_number >= self.first_batch:
                self._start(batch_number)
            with self.region("data_wait"):
                if iterator is None:
                    iterator = iter(batches)
                batch = next(iterator, _END_OF_BATCHES)
            if batch is _END_OF_BATCHES:
                self.finish(publish=True)
                return
            if first_fetch and batch_number >= self.first_batch:
                self._start(batch_number)
            yield batch
            if self.active:
                self._captured += 1
                self._remaining -= 1
                if not self._remaining:
                    self.finish(publish=True)
        yield from batches if iterator is None else iterator

    def finish(self, *, publish: bool):
        if not self.active:
            return
        profile, self._profile = self._profile, None
        try:
            profile.stop()
            if publish and self._captured:
                self._finished = True
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".trace-", dir=self.path.parent) as directory:
                    temporary = Path(directory, "training.json")
                    profile.export_chrome_trace(str(temporary))
                    temporary.replace(self.path)
        except (OSError, RuntimeError) as error:
            self._finished = True
            _log.warning("Could not finish the training profiler: %s", error)
