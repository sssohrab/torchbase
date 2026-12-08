"""Single-node torchrun setup and collectives for a training session."""

from contextlib import contextmanager
from datetime import timedelta
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class DistributedRun:
    def __init__(self, rank: int, world_size: int, device: torch.device):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.primary = rank == 0
        self.active = False

    @classmethod
    def from_environment(cls, enabled: bool, device: torch.device):
        try:
            world = int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError as error:
            raise ValueError("WORLD_SIZE must be an integer.") from error
        if not enabled:
            if world > 1:
                raise ValueError("Set session.distributed=True for a multi-process torchrun launch.")
            return None
        try:
            rank = int(os.environ["RANK"])
            local_rank = int(os.environ["LOCAL_RANK"])
            local_world = int(os.environ["LOCAL_WORLD_SIZE"])
        except (KeyError, ValueError) as error:
            raise ValueError("Distributed sessions require torchrun with at least two local workers.") from error
        if world < 2 or world != local_world or rank != local_rank or not 0 <= rank < world:
            raise ValueError("Distributed sessions require a fixed, single-node torchrun launch with at least two workers.")
        if device.type == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() < world:
                raise ValueError("DDP requires one visible CUDA GPU per worker.")
            if device.index is not None and device.index != local_rank:
                raise ValueError("Set device_name='cuda' or use the CUDA device matching LOCAL_RANK.")
            device = torch.device("cuda", local_rank)
        elif device.type != "cpu":
            raise ValueError("Distributed sessions support CUDA/NCCL and CPU/Gloo.")
        return cls(rank, world, device)

    def initialize(self):
        backend = "nccl" if self.device.type == "cuda" else "gloo"
        if not dist.is_available() or not (dist.is_nccl_available() if backend == "nccl" else dist.is_gloo_available()):
            raise RuntimeError(f"This PyTorch build does not support the {backend} distributed backend.")
        if dist.is_initialized():
            raise RuntimeError("The training session must own its distributed process group.")
        options = {"device_id": self.device} if backend == "nccl" else {}
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=60), **options)
        self.active = True

    def close(self):
        if self.active:
            self.active = False
            dist.destroy_process_group()

    def wrap(self, model):
        options = {"device_ids": [self.device.index]} if self.device.type == "cuda" else {}
        return DistributedDataParallel(model, find_unused_parameters=True, **options)

    def collect(self, value):
        values = [None] * self.world_size
        dist.all_gather_object(values, value)
        return values

    def sum(self, values, *, dtype):
        tensor = torch.tensor(values, dtype=dtype, device=self.device)
        dist.all_reduce(tensor)
        return tensor.tolist()

    def barrier(self):
        options = {"device_ids": [self.device.index]} if self.device.type == "cuda" else {}
        dist.barrier(**options)

    def broadcast_buffers(self, model):
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)

    def primary_call(self, action):
        original_error = None
        result = [None, None]
        if self.primary:
            try:
                result[0] = action()
            except Exception as error:
                original_error = error
                result[1] = f"{type(error).__name__}: {error}"
        dist.broadcast_object_list(result, src=0)
        if original_error is not None:
            raise original_error
        if result[1] is not None:
            raise RuntimeError(f"DDP rank 0 failed: {result[1]}")
        return result[0]

    @contextmanager
    def check_ranks(self, location):
        """Surface local errors before entering the next shared operation."""
        error = None
        try:
            yield
        except Exception as caught:
            error = caught
        if self.sum(int(error is not None), dtype=torch.int32):
            errors = self.collect(None if error is None else f"{type(error).__name__}: {error}")
            if error is not None:
                raise error
            rank = next(index for index, message in enumerate(errors) if message is not None)
            raise RuntimeError(f"DDP rank {rank} failed in {location}: {errors[rank]}")

    def seed_training(self, seed, loaders):
        rank_seed = seed + self.rank
        torch.random.default_generator.manual_seed(rank_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(rank_seed)
        np.random.seed(rank_seed % 2**32)
        random.seed(rank_seed)
        for index, loader in enumerate(loaders, start=1):
            loader.generator.manual_seed(rank_seed + index * self.world_size)


class SilentWriter:
    """Discard TensorBoard output on ranks that do not own the run directory."""

    def __init__(self, log_dir):
        self.log_dir = log_dir

    def __getattr__(self, name):
        if name.startswith("add_") or name in ("flush", "close"):
            return self._discard
        raise AttributeError(name)

    @staticmethod
    def _discard(*args, **kwargs):
        pass
