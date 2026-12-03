"""Capture and replay one training iteration, without a recovery checkpoint."""

from contextlib import contextmanager, nullcontext
from io import BytesIO
import logging
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import torch

from torchbase.utils.checkpoint import atomic_torch_save
from torchbase.utils.session import RandomnessGeneratorStates


_FORMAT = "torchbase.training_failure.v1"
_log = logging.getLogger(__name__)


def _qualified_name(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def _encode(value):
    # Serialize before running the iteration so in-place mutations cannot affect the snapshot.
    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def _snapshot(session, batch):
    rng = RandomnessGeneratorStates().to_dict()
    device = session.device
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    parameters = dict(session.network.named_parameters())
    model_parameters = set(parameters.values())
    state = {
        "config": session._config_dict(),
        "network": session.network.state_dict(),
        "buffers": dict(session.network.named_buffers()),
        "module_modes": {name: module.training for name, module in session.network.named_modules()},
        "gradients": {name: parameter.grad for name, parameter in parameters.items()},
        "optimizer_only_parameters": {index: (parameter.detach(), parameter.grad)
                                      for index, parameter in enumerate(session._optimizer_parameters())
                                      if parameter not in model_parameters},
        **session._optimizer_state(),
        "accumulated_batches": session._accumulated_batches,
        "accumulated_samples": session._accumulated_samples,
        "phase": session._phase,
        "validation_index": session._validation_index,
        "progress_train": session.progress_train.state_dict(),
        "values_logger_train": session.value_logger_train.state_dict(),
        "validation": {name: {"progress": progress.state_dict(),
                              "values_logger": session.value_logger_valid_dict[name].state_dict()}
                       for name, progress in session.progress_valid_dict.items()},
        "best_validation_loss_dict": session.best_validation_loss_dict,
        "best_model_epoch": session.best_model_epoch,
        "setup_rng": session._failure_setup_rng,
        "rng": rng,
    }
    return {
        "format": _FORMAT,
        "metadata": {"session_class": _qualified_name(type(session)), "location": session._batch_location(),
                     "device": str(device), "python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": str(np.__version__), "deterministic_mode": torch.get_deterministic_debug_mode(),
                     "cudnn_benchmark": torch.backends.cudnn.benchmark, "grad_enabled": torch.is_grad_enabled(),
                     "anomaly_enabled": torch.is_anomaly_enabled(), "anomaly_check_nan": torch.is_anomaly_check_nan_enabled()},
        # Model and optimizer tensors can load on CPU. The batch retains its original devices and tensor views.
        "state": _encode(state),
        "batch": _encode(batch),
    }


@contextmanager
def capture_training_failure(session, batch):
    try:
        artifact = _snapshot(session, batch)
    except Exception as error:
        _log.warning("Could not snapshot %s for failure replay: %s", session._batch_location(), error)
        artifact = None
    try:
        yield
    except Exception as failure:
        if artifact is not None:
            try:
                directory = Path(session.run_dir, "failures")
                directory.mkdir(exist_ok=True)
                path = directory / f"training-{uuid4().hex}.pth"
                artifact["metadata"]["exception"] = {"type": _qualified_name(type(failure)), "message": str(failure)}
                atomic_torch_save(artifact, path)
            except Exception as error:
                _log.warning("Could not write the training failure snapshot: %s", error)
            else:
                if hasattr(failure, "add_note"):
                    failure.add_note(f"torchbase failure snapshot saved to {path}")
                _log.warning("Training failure snapshot saved to %s", path)
        raise


def _restore_iteration(session, state):
    session.network.load_state_dict(state["network"])
    session._restore_scheduler(state)
    session.optimizer.load_state_dict(state["optimizer"])

    parameters = dict(session.network.named_parameters())
    buffers = dict(session.network.named_buffers())
    modules = dict(session.network.named_modules())
    optimizer_parameters = session._optimizer_parameters()
    model_parameters = set(parameters.values())
    optimizer_only = {index: parameter for index, parameter in enumerate(optimizer_parameters)
                      if parameter not in model_parameters}
    if (parameters.keys() != state["gradients"].keys() or buffers.keys() != state["buffers"].keys()
            or modules.keys() != state["module_modes"].keys()
            or optimizer_only.keys() != state["optimizer_only_parameters"].keys()):
        raise ValueError("Failure snapshot does not match the replay model or optimizer parameters.")
    with torch.no_grad():
        for name, buffer in buffers.items():
            saved = state["buffers"][name]
            if saved.shape != buffer.shape or saved.dtype != buffer.dtype:
                raise ValueError(f"Failure snapshot buffer {name!r} does not match the replay model.")
            buffer.copy_(saved)
        for name, parameter in parameters.items():
            gradient = state["gradients"][name]
            parameter.grad = None if gradient is None else gradient.to(parameter.device)
        for index, parameter in optimizer_only.items():
            value, gradient = state["optimizer_only_parameters"][index]
            if value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError("Failure snapshot has an incompatible optimizer parameter.")
            parameter.copy_(value)
            parameter.grad = None if gradient is None else gradient.to(parameter.device)
    for name, module in modules.items():
        module.training = state["module_modes"][name]

    session._accumulated_batches = state["accumulated_batches"]
    session._accumulated_samples = state["accumulated_samples"]
    session._phase = state["phase"]
    session._validation_index = state["validation_index"]
    session.progress_train.load_state_dict(state["progress_train"])
    session.value_logger_train.load_state_dict(state["values_logger_train"])
    for name, validation in state["validation"].items():
        session.progress_valid_dict[name].load_state_dict(validation["progress"])
        session.value_logger_valid_dict[name].load_state_dict(validation["values_logger"])
    session.best_validation_loss_dict = state["best_validation_loss_dict"]
    session.best_model_epoch = state["best_model_epoch"]
    session._check_loop_state()


@contextmanager
def _replay_environment(metadata):
    device = torch.device(metadata["device"])
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        rng = RandomnessGeneratorStates()
        deterministic_mode = torch.get_deterministic_debug_mode()
        benchmark = torch.backends.cudnn.benchmark
        try:
            torch.set_deterministic_debug_mode(metadata["deterministic_mode"])
            torch.backends.cudnn.benchmark = metadata["cudnn_benchmark"]
            with torch.set_grad_enabled(metadata["grad_enabled"]), torch.autograd.set_detect_anomaly(
                    metadata["anomaly_enabled"], check_nan=metadata["anomaly_check_nan"]):
                yield
        finally:
            torch.set_deterministic_debug_mode(deterministic_mode)
            torch.backends.cudnn.benchmark = benchmark
            rng.apply()


def replay_training_failure(session_class, path, runs_parent_dir, prepare):
    """Rebuild the experiment and execute the captured iteration without reading a loader."""
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(artifact, dict) or artifact.get("format") != _FORMAT
            or not isinstance(artifact.get("metadata"), dict)
            or not isinstance(artifact.get("state"), bytes) or not isinstance(artifact.get("batch"), bytes)):
        raise ValueError("Expected a torchbase training failure snapshot.")
    metadata = artifact["metadata"]
    if metadata["session_class"] != _qualified_name(session_class):
        raise ValueError(f"This failure snapshot requires the session class {metadata['session_class']}.")
    if metadata["torch"] != str(torch.__version__):
        raise ValueError(f"This failure snapshot requires PyTorch {metadata['torch']}.")

    state = torch.load(BytesIO(artifact["state"]), map_location="cpu", weights_only=True)
    config = state["config"]
    config["session"]["debug"].update(capture_failure=False, max_batches=None, overfit_batches=None)
    with _replay_environment(metadata):
        RandomnessGeneratorStates.from_dict(state["setup_rng"]).apply()
        session = session_class(config, runs_parent_dir=runs_parent_dir, tag_postfix=f"replay-{uuid4().hex[:8]}")
        try:
            _restore_iteration(session, state)
            if prepare is not None:
                prepare(session)
            batch = torch.load(BytesIO(artifact["batch"]), weights_only=True)
            RandomnessGeneratorStates.from_dict(state["rng"]).apply()
            session._run_training_iteration(batch)
        finally:
            session.writer.close()
