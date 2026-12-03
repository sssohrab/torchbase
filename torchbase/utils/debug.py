"""Options and finite-value checks for numerical diagnostics."""

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields
import random

import numpy as np
import torch


@dataclass(frozen=True)
class DebugOptions:
    seed: int | None = None
    deterministic: bool = False
    anomaly_detection: bool = False
    check_inputs: bool = False
    check_outputs: bool = False
    check_parameters: bool = False
    capture_failure: bool = False
    max_batches: int | None = None
    overfit_batches: int | None = None

    @classmethod
    def from_dict(cls, config: dict | None) -> "DebugOptions | None":
        if config is None:
            return None
        if not isinstance(config, dict):
            raise ValueError("debug must be a dictionary or None.")
        unknown = config.keys() - {option.name for option in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown debug options: {', '.join(sorted(map(str, unknown)))}.")
        options = cls(**config)
        for name in ("deterministic", "anomaly_detection", "check_inputs", "check_outputs", "check_parameters",
                     "capture_failure"):
            if type(getattr(options, name)) is not bool:
                raise ValueError(f"debug.{name} must be a boolean.")
        if options.seed is not None and (type(options.seed) is not int or not 0 <= options.seed < 2**32):
            raise ValueError("debug.seed must be an integer in [0, 2**32).")
        for name in ("max_batches", "overfit_batches"):
            limit = getattr(options, name)
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"debug.{name} must be a positive integer.")
        if options.max_batches is not None and options.overfit_batches is not None:
            raise ValueError("Choose either debug.max_batches or debug.overfit_batches.")
        return options

    @property
    def bounded(self) -> bool:
        return self.max_batches is not None or self.overfit_batches is not None

    def seed_fresh_run(self) -> None:
        seed = 0 if self.seed is None and self.deterministic else self.seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

    @contextmanager
    def execution(self, device_name: str):
        device = torch.device(device_name)
        # The checkpoint RNG helpers capture the current CUDA device.
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            if not self.deterministic:
                yield
                return
            enabled = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            benchmark = torch.backends.cudnn.benchmark
            try:
                torch.use_deterministic_algorithms(True)
                torch.backends.cudnn.benchmark = False
                yield
            finally:
                torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
                torch.backends.cudnn.benchmark = benchmark


def check_finite(value, location: str, name: str) -> None:
    """Check numerical leaves without modifying the batch or its autograd graph."""
    if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
        tensor = value.detach()
        if tensor.layout == torch.sparse_coo:
            tensor = tensor.coalesce().values()
        elif tensor.layout in (torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc):
            tensor = tensor.values()
        elif tensor.layout != torch.strided:
            tensor = tensor.to_dense()
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"{location}: non-finite {name} (NaN or infinity).")
    elif isinstance(value, (float, complex, np.inexact)) or (isinstance(value, np.ndarray) and value.dtype.kind in "fc"):
        if not np.isfinite(value).all():
            raise FloatingPointError(f"{location}: non-finite {name} (NaN or infinity).")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            check_finite(item, location, f"{name}[{key!r}]")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            check_finite(item, location, f"{name}[{index}]")
