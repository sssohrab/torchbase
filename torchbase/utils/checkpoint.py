"""Atomic checkpoint writes and publication of distributed generations."""

import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

import torch


TRAINING_CHECKPOINT_VERSION = 1
DISTRIBUTED_CHECKPOINT_NAME = "distributed-checkpoint.pth"
_GENERATION_NAME = re.compile(r"generation-[0-9a-f]{32}")
_log = logging.getLogger(__name__)
_REQUIRED_TRAINING_STATE = {
    "network", "optimizer", "progress_train", "values_logger_train", "validation", "validation_names",
    "best_validation_loss_dict", "best_model", "best_model_epoch", "rng_state", "phase", "validation_index",
    "dataloader_train",
}


def validate_training_checkpoint(checkpoint: dict, resume_settings: dict) -> dict | None:
    """Validate the training envelope and return the settings when recorded."""
    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint: expected a dictionary of training state.")
    if "format_version" in checkpoint:
        version = checkpoint["format_version"]
        if type(version) is not int or version != TRAINING_CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported training checkpoint format version {version!r}.")
    missing = _REQUIRED_TRAINING_STATE - checkpoint.keys()
    if missing:
        raise ValueError(f"Incomplete checkpoint: missing training state ({', '.join(sorted(missing))}).")
    if "format_version" not in checkpoint and "resume_settings" not in checkpoint:
        # Releases through v0.3.0 used an unversioned single-process format.
        return None

    saved = checkpoint.get("resume_settings")
    if "format_version" not in checkpoint or not isinstance(saved, dict) or not resume_settings.keys() <= saved.keys():
        raise ValueError("Incomplete checkpoint: missing format version or resume settings.")
    if not {"scheduler", "optimizer_updates"} <= checkpoint.keys():
        raise ValueError("Incomplete checkpoint: required scheduling state is missing.")
    steps = saved["accumulation_steps"]
    if type(steps) is not int or steps < 1:
        raise ValueError("Invalid checkpoint: invalid saved accumulation_steps.")
    if steps > 1 and "accumulation" not in checkpoint:
        raise ValueError("Incomplete checkpoint: missing accumulation state for the recorded accumulation_steps.")
    return saved


def atomic_torch_save(state, path: str) -> None:
    # The temporary file must be on the same filesystem as its destination.
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=os.path.dirname(path),
                                         prefix=".checkpoint-", suffix=".tmp", delete=False) as file:
            temporary_path = file.name
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


class DistributedCheckpointStore:
    """The manifest is the only entry point for a completed set of rank files."""

    def __init__(self, states_dir, world_size):
        self.manifest = Path(states_dir, DISTRIBUTED_CHECKPOINT_NAME)
        self.generations = Path(states_dir, "distributed-checkpoints")
        self.world_size = world_size

    def read_generation(self):
        if not self.manifest.is_file():
            raise FileNotFoundError(f"No committed distributed checkpoint found in {self.manifest.parent}.")
        manifest = torch.load(self.manifest, map_location="cpu", weights_only=True)
        if (not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int
                or manifest["format_version"] != TRAINING_CHECKPOINT_VERSION):
            raise ValueError("Unsupported distributed checkpoint manifest format.")
        world_size = manifest.get("world_size")
        if type(world_size) is not int or world_size != self.world_size:
            raise ValueError(f"Distributed checkpoint world_size {world_size!r} does not match {self.world_size}.")
        generation = manifest.get("generation")
        if not isinstance(generation, str) or _GENERATION_NAME.fullmatch(generation) is None:
            raise ValueError("Invalid distributed checkpoint generation name.")
        return self.generations / generation

    def create_generation(self):
        generation = self.generations / f"generation-{uuid4().hex}"
        generation.mkdir(parents=True, exist_ok=False)
        return generation

    def publish(self, generation):
        required = ["shared.pth", *(f"rank-{rank}.pth" for rank in range(self.world_size))]
        missing = [name for name in required if not (generation / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Cannot publish an incomplete distributed checkpoint: {', '.join(missing)}.")
        atomic_torch_save({"format_version": TRAINING_CHECKPOINT_VERSION, "world_size": self.world_size,
                           "generation": generation.name}, self.manifest)
        # Only the manifest's generation must survive. A failed save may leave
        # files here until a later successful commit can remove them.
        try:
            for previous in self.generations.iterdir():
                if (previous != generation and _GENERATION_NAME.fullmatch(previous.name)
                        and previous.is_dir() and not previous.is_symlink()):
                    shutil.rmtree(previous)
        except OSError as error:
            _log.warning("Could not clean up old distributed checkpoint generations: %s", error)
