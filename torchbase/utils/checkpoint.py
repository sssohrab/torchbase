"""Single-file checkpoint writes that leave the previous save intact on failure."""

import os
import tempfile

import torch


TRAINING_CHECKPOINT_VERSION = 1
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
