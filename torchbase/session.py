from torchbase.utils.session import TrainingConfigSessionDict, _copy_config
from torchbase.utils.session import generate_log_dir_tag, is_custom_scalar_logging_layout_valid
from torchbase.utils.session import RandomnessGeneratorStates
from torchbase.utils.data import ValidationDatasetsDict
from torchbase.utils.metrics import BaseMetricsClass, EpochMetric, _keyword_arguments
from torchbase.utils.logger import ProgressManager, ValuesLogger, LoggableParams
from torchbase.utils.performance import TrainingPerformance
from torchbase.utils.profiling import GPUUtilization, TrainingProfiler
from torchbase.utils.checkpoint import (DISTRIBUTED_CHECKPOINT_NAME, TRAINING_CHECKPOINT_VERSION,
                                        DistributedCheckpointStore, atomic_torch_save, validate_training_checkpoint)
from torchbase.utils.debug import check_finite
from torchbase.utils.failure import capture_training_failure, replay_training_failure
from torchbase.utils.distributed import DistributedRun, SilentWriter

import numpy as np
import torch
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from torchdata.stateful_dataloader import StatefulDataLoader
from torch.utils.data import Dataset as TorchDataset, DistributedSampler, Subset

from datasets import Dataset

from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from itertools import islice
from time import perf_counter
from typing import Dict, List, Tuple, Any, Callable
from uuid import uuid4
import os
import random
import json
import logging
import shutil
import sys

SAVED_NETWORK_NAME = "network.pth"
SAVED_RNG_NAME = "rng_states.json"
SAVED_CHECKPOINT_NAME = "checkpoint.pth"
DO_LOG_HPARAMS = True
_log = logging.getLogger(__name__)


class TrainingBaseSession(ABC):
    def __init__(self, config: Dict,
                 runs_parent_dir: None | str = None,
                 create_run_dir_afresh: bool = True,
                 source_run_dir_tag: None | str = None,
                 tag_postfix: None | str = None):

        self.config_session, self.config_data, self.config_metrics, self.config_network = self.setup_configs(config)
        self.device = torch.device(self.config_session.device_name)
        self._distributed = DistributedRun.from_environment(self.config_session.distributed, self.device)
        self._ddp_network = None
        if self._distributed is not None:
            self.device = self._distributed.device
            if create_run_dir_afresh and source_run_dir_tag is not None:
                raise ValueError("Distributed sessions support exact resume, but do not support warm starts.")
            if not create_run_dir_afresh and source_run_dir_tag is None:
                raise ValueError("Distributed resume requires source_run_dir_tag.")
            if type(self).init_dataloaders is not TrainingBaseSession.init_dataloaders:
                raise ValueError("Distributed sessions require the default init_dataloaders implementation.")
        precision = self.config_session.precision
        if precision != "full" and (self.device.type != "cuda" or not torch.cuda.is_available()):
            raise ValueError(f"precision={precision!r} requires an available CUDA device.")
        self._execution_device = self.device
        if self.device.type == "cuda" and self.device.index is None and torch.cuda.is_available():
            self._execution_device = torch.device("cuda", torch.cuda.current_device())
        if precision != "full" and self._execution_device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {self._execution_device} is unavailable for precision={precision!r}.")
        debug = self.config_session.debug
        if self._distributed is not None and debug is not None and (debug.bounded or debug.capture_failure):
            raise ValueError("Distributed sessions do not support bounded debug runs or failure capture.")
        if (debug is not None and debug.capture_failure
                and self.device.type not in ("cpu", "cuda")):
            raise ValueError("Failure capture requires a CPU or CUDA session.")
        if self._bounded_debug:
            if not create_run_dir_afresh:
                raise ValueError("A bounded debug run requires create_run_dir_afresh=True.")
            if tag_postfix is not None and not isinstance(tag_postfix, str):
                raise TypeError("tag_postfix must be a string.")
            suffix = f"_{tag_postfix}" if tag_postfix else ""
            tag_postfix = f"debug-{uuid4().hex[:8]}{suffix}"
        with self._execution_context():
            if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(f"precision='bf16' requires native bfloat16 support on {self._execution_device}.")
            self._grad_scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
            if self._distributed is None:
                self._initialize_run(runs_parent_dir, create_run_dir_afresh, source_run_dir_tag, tag_postfix)
            else:
                self._distributed.initialize()
                try:
                    self._initialize_run(runs_parent_dir, create_run_dir_afresh, source_run_dir_tag, tag_postfix)
                except BaseException as error:
                    _log.error("DDP rank %s failed during setup: %s", self._distributed.rank, error)
                    if hasattr(self, "writer"):
                        self.writer.close()
                    self._distributed.close()
                    raise

    @property
    def _is_primary(self) -> bool:
        return self._distributed is None or self._distributed.primary

    @property
    def _bounded_debug(self) -> bool:
        debug = self.config_session.debug
        return debug is not None and debug.bounded

    def _execution_context(self):
        debug = self.config_session.debug
        if debug is not None:
            return debug.execution(str(self._execution_device))
        # RNG checkpoints use the current CUDA device, including during run setup.
        return torch.cuda.device(self._execution_device) if self.device.type == "cuda" else nullcontext()

    def _autocast(self):
        precision = self.config_session.precision
        if precision == "full":
            return nullcontext()
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _initialize_run(self, runs_parent_dir: str | None, create_run_dir_afresh: bool,
                        source_run_dir_tag: str | None, tag_postfix: str | None) -> None:
        distributed = self._distributed
        self._checkpoint_generation = None
        if distributed is None:
            self._initialize_run_directory(runs_parent_dir, create_run_dir_afresh, source_run_dir_tag, tag_postfix)
        else:
            def initialize_directory():
                self._initialize_run_directory(runs_parent_dir, create_run_dir_afresh, source_run_dir_tag, tag_postfix)
                store = DistributedCheckpointStore(os.path.join(self.run_dir, "states"), distributed.world_size)
                generation = None if create_run_dir_afresh else store.read_generation()
                return self.run_dir, RandomnessGeneratorStates().to_dict(), generation

            self.run_dir, initial_rng, self._checkpoint_generation = distributed.primary_call(initialize_directory)
            self._checkpoint_store = DistributedCheckpointStore(os.path.join(self.run_dir, "states"),
                                                                distributed.world_size)
            RandomnessGeneratorStates.from_dict(initial_rng).apply()
        seed = torch.initial_seed() % (2**63) if distributed is not None else None

        with distributed.check_ranks("dataset setup") if distributed is not None else nullcontext():
            self.dataset_train, self.datasets_valid_dict = self._init_datasets()
        if distributed is not None:
            self._validate_distributed_datasets()
            self._distributed_sampler_seed = seed
        self.dataloader_train, self.dataloader_valid_dict = self.init_dataloaders()
        loaders = [self.dataloader_train, *self.dataloader_valid_dict.values()]
        for loader in loaders:
            self._dataloader_settings(loader)

        self.network = self._init_network()

        self.optimizer = self.init_optimizer()
        self.scheduler = self._init_scheduler()
        self.optimizer_updates = 0
        self._accumulated_batches = 0
        self._accumulated_samples = 0
        if self.config_session.accumulation_steps > 1:
            self.optimizer.zero_grad(set_to_none=True)

        self._loaded_checkpoint = None
        self.best_model_epoch = None
        self._phase = "training"
        self._validation_index = 0
        self._validation_round = 0
        self._pending_loader_states = {}
        self._training_performance = None
        self._gpu_utilization = self._training_profiler = None
        self.load_network_and_optimizer_states_if_relevant(source_run_dir_tag, create_run_dir_afresh)

        self.writer = SummaryWriter(log_dir=self.run_dir) if self._is_primary else SilentWriter(self.run_dir)
        try:
            with distributed.check_ranks("session setup") if distributed is not None else nullcontext():
                self._initialize_logging()
                self._validate_scheduler_monitor()
                if distributed is not None:
                    self._validate_distributed_training()
            if distributed is not None:
                self._ddp_network = distributed.wrap(self.network)
                distributed.seed_training(seed, loaders)
            if not create_run_dir_afresh:
                self._resume_training()
        except BaseException:
            self.writer.close()
            raise
        self._loaded_checkpoint = None

    def _initialize_run_directory(self, runs_parent_dir, create_run_dir_afresh, source_run_dir_tag, tag_postfix):
        self.run_dir = self.setup_run_dir_for_logging(runs_parent_dir,
                                                      create_run_dir_afresh,
                                                      source_run_dir_tag,
                                                      tag_postfix)

        if create_run_dir_afresh and self.config_session.debug is not None:
            self.config_session.debug.seed_fresh_run()
        if not create_run_dir_afresh and self._distributed is not None:
            RandomnessGeneratorStates.load(os.path.join(self.run_dir, "states", SAVED_RNG_NAME)).apply()
        else:
            self.configure_states_dir_and_randomness_sources(self.run_dir, create_run_dir_afresh)
        if self.config_session.debug is not None and self.config_session.debug.capture_failure:
            self._failure_setup_rng = RandomnessGeneratorStates().to_dict()
        if create_run_dir_afresh:
            self.save_config_to_run_dir(True)

    def _initialize_logging(self):
        metrics_classes = self.init_metrics()
        self.metrics_functionals_dict = self.get_metrics_functionals_dict_from_metrics_classes(metrics_classes)

        def new_epoch_metrics():
            return {name: metric for group in metrics_classes or []
                    for name, metric in group.get_epoch_metrics(self.config_metrics[type(group).__name__]).items()}

        self.progress_train = ProgressManager()
        self.loggable_train = LoggableParams({**{"loss": self.get_loss_value}, **self.metrics_functionals_dict})
        self.value_logger_train = ValuesLogger(self.loggable_train.get_names(), progress_manager=self.progress_train,
                                               epoch_metrics=new_epoch_metrics())

        self.progress_valid_dict = {valid_dataset_name: ProgressManager() for valid_dataset_name in
                                    self.datasets_valid_dict.names}
        self.loggable_valid_dict = {
            valid_dataset_name: LoggableParams({**{"loss": self.get_loss_value}, **self.metrics_functionals_dict})
            for valid_dataset_name in self.datasets_valid_dict.names}
        self.value_logger_valid_dict = {
            valid_dataset_name: ValuesLogger(self.loggable_train.get_names(),
                                             progress_manager=self.progress_valid_dict[valid_dataset_name],
                                             epoch_metrics=new_epoch_metrics()) for
            valid_dataset_name in self.datasets_valid_dict.names}
        accumulators = [metric for logger in [self.value_logger_train, *self.value_logger_valid_dict.values()]
                        for metric in logger.epoch_metrics.values()]
        if len({id(metric) for metric in accumulators}) != len(accumulators):
            raise ValueError("get_epoch_metric must return fresh, independent accumulators for every dataset.")

        self.best_validation_loss_dict = {
            name: (float("inf"), -2) for name, demo in
            zip(self.datasets_valid_dict.names, self.datasets_valid_dict.only_for_demo) if not demo}

        self.hparams_dict = self.init_hparams_dict()

    def _resume_training(self):
        distributed = self._distributed
        # Rebuild loaders and wrap the model before restoring continuation RNG
        # and rank-local buffers. The DDP constructor synchronizes buffers.
        with distributed.check_ranks("checkpoint restore") if distributed is not None else nullcontext():
            self._restore_training_state()

        def restore_run_files():
            best_model = self._loaded_checkpoint["best_model"]
            if best_model is not None:
                atomic_torch_save(best_model, os.path.join(self.run_dir, SAVED_NETWORK_NAME))
            self.save_config_to_run_dir(False)

        if distributed is None:
            restore_run_files()
        else:
            distributed.primary_call(restore_run_files)

    def _validate_distributed_datasets(self):
        distributed = self._distributed
        validation = self.datasets_valid_dict
        session_settings = self.config_session.to_dict()
        for field in ("device_name", "performance_interval", "gpu_utilization_interval", "training_profile"):
            del session_settings[field]
        if any(other != session_settings for other in distributed.collect(session_settings)):
            raise ValueError("Distributed session settings must match across ranks.")
        settings = (len(self.dataset_train), tuple(zip(validation.names, validation.only_for_demo,
                                                       map(len, validation.datasets))))
        if any(other != settings for other in distributed.collect(settings)):
            raise ValueError("Distributed dataset sizes, validation names and flags must match across ranks.")
        if len(self.dataset_train) < distributed.world_size:
            raise ValueError("Distributed training requires at least one sample per rank.")

    def _validate_distributed_training(self):
        if set(self._optimizer_parameters()) - set(self.network.parameters()):
            raise ValueError("Distributed optimizer parameters must belong to the session network.")
        for logger in (self.value_logger_train, *self.value_logger_valid_dict.values()):
            for name, metric in logger.epoch_metrics.items():
                if type(metric).merge_state is EpochMetric.merge_state:
                    raise ValueError(f"Distributed epoch metric {name!r} must implement merge_state().")

    def _message(self, *args, **kwargs):
        if self._is_primary:
            self.print(*args, **kwargs)

    @staticmethod
    def print(report: str, end: str | None = None) -> None:
        # TODO (#13): Maybe using the `logging` package to handle various levels of messages.
        # TODO (#13): A global mechanism to activate/deactivate printing, writing to log files, etc.
        print(report, end=end)

    @staticmethod
    def setup_configs(config: Dict) -> Tuple[TrainingConfigSessionDict, Dict, Dict, Dict]:
        if not isinstance(config, dict):
            raise TypeError("Pass a python dictionary as session `config`.")
        expected_keys = ["session", "data", "network", "metrics"]
        missing = [key for key in expected_keys if key not in config]
        if missing:
            raise ValueError("Missing required config sections: {}".format(", ".join(missing)))
        unknown = config.keys() - set(expected_keys)
        if unknown:
            raise ValueError("Unknown config sections: {}".format(", ".join(sorted(map(str, unknown)))))
        for key in expected_keys:
            if not isinstance(config[key], dict):
                raise TypeError("The `{}` config section must be a dictionary.".format(key))
        architecture = config["network"].get("architecture")
        if not isinstance(architecture, str) or not architecture:
            raise ValueError("The network config requires a nonempty `architecture` class name.")

        return (TrainingConfigSessionDict(config["session"]), _copy_config(config["data"]),
                _copy_config(config["metrics"]), _copy_config(config["network"]))

    @staticmethod
    def setup_run_dir_for_logging(runs_parent_dir: None | str = None,
                                  create_run_dir_afresh: bool = True,
                                  source_run_dir_tag: None | str = None,
                                  tag_postfix: None | str = None) -> str:

        if runs_parent_dir is None:
            runs_parent_dir = os.path.join(os.getcwd(), "runs")
        else:
            if not isinstance(runs_parent_dir, str):
                raise TypeError("You specified `runs_parent_dir` not to be under the default current-working-dir, "
                                "but the passed value is not of type string.")
            else:
                os.makedirs(runs_parent_dir, exist_ok=True)

        if create_run_dir_afresh:
            if tag_postfix is not None:
                if not isinstance(tag_postfix, str):
                    raise TypeError("You specified to post-fix the generated run-tag, "
                                    "but the passed value is not of type string.")

            run_dir_tag = generate_log_dir_tag(tag_postfix)
            os.makedirs(os.path.join(runs_parent_dir, run_dir_tag), exist_ok=False)

            return os.path.join(runs_parent_dir, run_dir_tag)

        else:
            if tag_postfix is not None:
                raise ValueError(
                    "It is asked to recover an existing run (rather than creating a new one), yet a tag to post-fix a"
                    " (presumably new) run name is assigned.")

            if not isinstance(source_run_dir_tag, str):
                raise TypeError("By choosing `create_run_dir_afresh = False`, you requested to take over from an "
                                "existing `run_dir`. However, the passed `source_run_dir_tag` is not a string.")

            if not os.path.exists(os.path.join(runs_parent_dir, source_run_dir_tag)):
                raise ValueError("The source directory for logging `source_run_dir_tag = {}` does not exist "
                                 "under `runs_parent_dir = {}` ".format(source_run_dir_tag, runs_parent_dir))

            run_dir_tag = source_run_dir_tag

            return os.path.join(runs_parent_dir, run_dir_tag)

    @staticmethod
    def check_source_states_dir_is_valid(source_states_dir: str):
        if not os.path.exists(source_states_dir):
            raise FileNotFoundError(
                "Requested to restart from the existing previous run `{}`, "
                "but its states_dir to reload from is missing.".format(os.path.split(source_states_dir)[-2]))
        if not os.path.exists(os.path.join(source_states_dir, SAVED_RNG_NAME)):
            raise FileNotFoundError("The randomness states file does not exist under the source `{}`. "
                                    "This is not a valid source".format(source_states_dir))

        if not os.path.exists(os.path.join(source_states_dir, SAVED_CHECKPOINT_NAME)):
            if os.path.isfile(os.path.join(source_states_dir, DISTRIBUTED_CHECKPOINT_NAME)):
                raise ValueError("Resume this distributed checkpoint with the original torchrun world size.")
            raise FileNotFoundError("No checkpoint.pth found. A complete checkpoint is required to resume an experiment.")

    def add_writer_custom_scalar_logging_layout(self, layout_dict: Dict):
        if is_custom_scalar_logging_layout_valid(layout_dict,
                                                 self.datasets_valid_dict.names,
                                                 tuple(self.metrics_functionals_dict.keys())):
            self.writer.add_custom_scalars(layout_dict)
        else:
            raise TypeError("The provided `layout_dict` is not valid. Debug to see where exactly it fails.")

    @staticmethod
    def configure_states_dir_and_randomness_sources(run_dir: str, create_run_dir_afresh: bool) -> None:
        states_dir = os.path.join(run_dir, "states")

        if create_run_dir_afresh:
            rng = RandomnessGeneratorStates()
            os.makedirs(states_dir, exist_ok=False)
            rng.save(os.path.join(states_dir, SAVED_RNG_NAME))

        else:
            TrainingBaseSession.check_source_states_dir_is_valid(states_dir)
            rng = RandomnessGeneratorStates.load(os.path.join(states_dir, SAVED_RNG_NAME))
            rng.apply()

    def _config_dict(self) -> dict:
        return {
            "session": self.config_session.to_dict(),
            "data": self.config_data,
            "metrics": self.config_metrics,
            "network": self.config_network
        }

    def save_config_to_run_dir(self, create_run_dir_afresh: bool) -> None:
        if create_run_dir_afresh:
            _postfix = ""
        else:
            _postfix = "_{}".format(generate_log_dir_tag(None))

        with open(os.path.join(self.run_dir, "config{}.json".format(_postfix)), "w") as file:
            json.dump(self._config_dict(), file, indent=2)

    @abstractmethod
    def init_datasets(self) -> Tuple[Dataset, ValidationDatasetsDict]:
        pass

    def _init_datasets(self) -> Tuple[Dataset, ValidationDatasetsDict]:

        dataset_train, datasets_valid_dict = self.init_datasets()

        if not isinstance(dataset_train, Dataset):
            raise ValueError("`dataset_train` should be an instance of `datasets.Dataset`.")
        if not isinstance(datasets_valid_dict, ValidationDatasetsDict):
            raise ValueError("`datasets_valid_dict` must be an instance of `ValidationDatasetsDict`.")
        if not datasets_valid_dict.is_valid():
            raise ValueError("Failed to create a valid `datasets_valid_dict`, an instance of `ValidationDatasetsDict`.")

        return dataset_train, datasets_valid_dict

    def init_dataloaders(self) -> Tuple[StatefulDataLoader, Dict[str, StatefulDataLoader]]:
        # TODO (#10): When streaming mode gets support, dataloading and shuffling will get nuanced.
        def make_loader(dataset, *, sampler=None, shuffle=True):
            generator = torch.Generator().manual_seed(torch.empty((), dtype=torch.int64).random_().item())
            return StatefulDataLoader(dataset, batch_size=self.config_session.mini_batch_size, shuffle=shuffle,
                                      sampler=sampler,
                                      num_workers=self.config_session.dataloader_num_workers,
                                      collate_fn=self.dataloader_collate_function, generator=generator)

        if self._distributed is not None:
            rank, world_size = self._distributed.rank, self._distributed.world_size
            sampler = DistributedSampler(self.dataset_train, world_size, rank, drop_last=True,
                                         seed=self._distributed_sampler_seed)
            return make_loader(self.dataset_train, sampler=sampler, shuffle=False), {
                name: make_loader(Subset(dataset, range(rank, len(dataset), world_size)), shuffle=False)
                for name, dataset in zip(self.datasets_valid_dict.names, self.datasets_valid_dict.datasets)
            }

        return make_loader(self.dataset_train), {
            name: make_loader(dataset) for name, dataset in
            zip(self.datasets_valid_dict.names, self.datasets_valid_dict.datasets)}

    @staticmethod
    def dataloader_collate_function(batch: List[Any]) -> Dict[str, List[Any] | torch.Tensor]:
        return torch.utils.data.default_collate(batch)

    @abstractmethod
    def init_network(self) -> torch.nn.Module:
        pass

    def _init_network(self) -> torch.nn.Module:

        network = self.init_network()
        network = network.to(self.device)

        if not isinstance(network, torch.nn.Module):
            raise TypeError("Failed to instantiate a valid `network`, an instance of `torch.nn.Module`.")

        expected_network_class_name = self.config_network["architecture"]
        if network.__class__.__name__ != expected_network_class_name:
            raise TypeError(
                "The loaded network is an instance of `{}`, whereas the network config was assuming"
                " an instance of `{}` to be instantiated. Check the implementation of the abstract method"
                "`init_network()` for errors or modify your network config accordingly.".format(
                    network.__class__.__name__, expected_network_class_name))

        return network

    def init_optimizer(self) -> torch.optim:
        optimizer = torch.optim.Adam(self.network.parameters(),
                                     lr=self.config_session.learning_rate,
                                     weight_decay=self.config_session.weight_decay)

        return optimizer

    def init_scheduler(self) -> LRScheduler | None:
        """Return an optional native PyTorch scheduler bound to self.optimizer."""
        return None

    def _init_scheduler(self) -> LRScheduler | None:
        scheduler = self.init_scheduler()
        interval = self.config_session.scheduler_interval
        monitor = self.config_session.scheduler_monitor
        if (scheduler is None) != (interval is None):
            raise ValueError("An init_scheduler() result and scheduler_interval must be supplied together.")
        if scheduler is not None:
            if not isinstance(scheduler, LRScheduler) or scheduler.optimizer is not self.optimizer:
                raise ValueError("init_scheduler() must return a PyTorch LRScheduler bound to self.optimizer.")
            if isinstance(scheduler, ReduceLROnPlateau) != (monitor is not None):
                raise ValueError("scheduler_monitor is required for ReduceLROnPlateau and allowed only for it.")
        return scheduler

    def _validate_scheduler_monitor(self) -> None:
        monitor = self.config_session.scheduler_monitor
        if monitor is not None:
            dataset, metric = monitor["dataset"], monitor["metric"]
            if dataset not in self.value_logger_valid_dict:
                raise ValueError(f"scheduler_monitor refers to an unknown validation dataset: {dataset!r}.")
            logger = self.value_logger_valid_dict[dataset]
            available = logger.epoch_metrics if monitor["aggregation"] == "epoch" else logger.average_of_epoch
            if metric not in available:
                raise ValueError(f"scheduler_monitor metric {metric!r} is unavailable with "
                                 f"{monitor['aggregation']!r} aggregation for validation dataset {dataset!r}.")

    def _scheduler_settings(self) -> dict | None:
        if self.scheduler is None:
            return None
        scheduler_type = type(self.scheduler)
        return {"type": f"{scheduler_type.__module__}.{scheduler_type.__qualname__}",
                "interval": self.config_session.scheduler_interval, "monitor": self.config_session.scheduler_monitor}

    def _optimizer_state(self) -> dict:
        state = {"optimizer": self.optimizer.state_dict(), "optimizer_updates": self.optimizer_updates,
                 "scheduler": (None if self.scheduler is None else
                               {"settings": self._scheduler_settings(), "state": self.scheduler.state_dict()})}
        if self._grad_scaler is not None:
            state["grad_scaler"] = self._grad_scaler.state_dict()
        return state

    def _restore_optimizer_state(self, checkpoint: dict) -> None:
        if self._grad_scaler is not None:
            state = checkpoint.get("grad_scaler")
            if not isinstance(state, dict) or not self._grad_scaler.state_dict().keys() <= state.keys():
                raise ValueError("Invalid checkpoint: required gradient scaler state is missing.")
            self._grad_scaler.load_state_dict(state)
        # Restore the scheduler before loading the optimizer's saved learning rates.
        self._restore_scheduler(checkpoint)
        self.optimizer.load_state_dict(checkpoint["optimizer"])

    def _restore_scheduler(self, checkpoint: dict) -> None:
        if self.scheduler is None and "scheduler" not in checkpoint and "optimizer_updates" not in checkpoint:
            # Checkpoints predating schedulers used one optimizer update per training mini-batch.
            updates = checkpoint["progress_train"]["iter_total"]
        else:
            if "scheduler" not in checkpoint or "optimizer_updates" not in checkpoint:
                raise ValueError("Invalid checkpoint: required scheduling state is missing.")
            updates = checkpoint["optimizer_updates"]
            saved = checkpoint["scheduler"]
            if self.scheduler is not None:
                if (not isinstance(saved, dict) or saved.get("settings") != self._scheduler_settings()
                        or not isinstance(saved.get("state"), dict)
                        or not self.scheduler.state_dict().keys() <= saved["state"].keys()):
                    raise ValueError("Checkpoint scheduler type, settings or state do not match the current session.")
                self.scheduler.load_state_dict(saved["state"])
            elif saved is not None:
                raise ValueError("Checkpoint scheduler does not match the current session without a scheduler.")
        if type(updates) is not int or updates < 0:
            raise ValueError("Invalid checkpoint optimizer update count.")
        self.optimizer_updates = updates

    def _checkpoint_resume_settings(self) -> dict:
        config = self.config_session
        optimizer = type(self.optimizer)
        settings = {
            "world_size": 1,
            "precision": config.precision,
            "device": str(self.device if config.precision == "full" else self._execution_device),
            "optimizer_type": f"{optimizer.__module__}.{optimizer.__qualname__}",
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "max_grad_norm": config.max_grad_norm,
            "accumulation_steps": config.accumulation_steps,
            # Normalize tuples the same way as the saved JSON configuration.
            "loss_function_params": json.loads(json.dumps(config.loss_function_params)),
        }
        if self._distributed is not None:
            session_settings = config.to_dict()
            for field in ("device_name", "num_epochs", "checkpoint_interval", "performance_interval",
                          "gpu_utilization_interval", "training_profile"):
                del session_settings[field]
            settings.update(world_size=self._distributed.world_size, device=self.device.type,
                            config=json.loads(json.dumps({"session": session_settings, "data": self.config_data,
                                                         "network": self.config_network, "metrics": self.config_metrics})))
        return settings

    def load_network_and_optimizer_states_if_relevant(self, source_run_dir_tag: None | str,
                                                      create_run_dir_afresh: bool) -> None:
        if self._distributed is not None:
            if not create_run_dir_afresh:
                with self._distributed.check_ranks("checkpoint load"):
                    self._load_distributed_checkpoint()
            return
        if source_run_dir_tag is None:
            if not create_run_dir_afresh:
                raise ValueError("This cannot happen anyway.")
            return

        source_states_dir_path = os.path.join(os.path.dirname(self.run_dir), source_run_dir_tag, "states")
        checkpoint_path = os.path.join(source_states_dir_path, SAVED_CHECKPOINT_NAME)
        if (not os.path.isfile(checkpoint_path)
                and os.path.isfile(os.path.join(source_states_dir_path, DISTRIBUTED_CHECKPOINT_NAME))):
            raise ValueError("This run has a distributed checkpoint. Use torchrun to resume it.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        settings = self._checkpoint_resume_settings()
        saved_settings = validate_training_checkpoint(checkpoint, settings)
        if not create_run_dir_afresh:
            if saved_settings is None:
                saved_settings = {"precision": "full"}
            for name, value in saved_settings.items():
                if name in settings and settings[name] != value:
                    raise ValueError(f"Incompatible checkpoint setting {name!r}. "
                                     "Use the original setting or start a fresh run from the saved weights.")
        self.network.load_state_dict(checkpoint["network"])
        if not create_run_dir_afresh:
            self._restore_optimizer_state(checkpoint)
            self._loaded_checkpoint = checkpoint

    def _load_distributed_checkpoint(self):
        shared = self._read_distributed_shared_state()
        settings = self._checkpoint_resume_settings()
        if (not isinstance(shared, dict) or type(shared.get("format_version")) is not int
                or shared["format_version"] != TRAINING_CHECKPOINT_VERSION):
            raise ValueError("Unsupported distributed shared checkpoint format.")
        saved_settings = shared.get("resume_settings")
        if not isinstance(saved_settings, dict):
            raise ValueError("Distributed checkpoint resume settings are missing.")
        for name, value in settings.items():
            if name not in saved_settings or saved_settings[name] != value:
                raise ValueError(f"Incompatible distributed checkpoint setting {name!r}.")
        rank = self._distributed.rank
        local = torch.load(self._checkpoint_generation / f"rank-{rank}.pth", map_location="cpu", weights_only=True)
        if (not isinstance(local, dict) or type(local.get("rank")) is not int or local["rank"] != rank
                or local.keys() & shared.keys()):
            raise ValueError(f"Invalid distributed checkpoint state for rank {rank}.")
        self.network.load_state_dict(shared["network"])
        self._restore_optimizer_state(shared)
        self._loaded_checkpoint = {**shared, **local}

    def _read_distributed_shared_state(self):
        return torch.load(self._checkpoint_generation / "shared.pth", map_location="cpu", weights_only=True)

    def _restore_training_state(self) -> None:
        """Restore one completed iteration, including the active loop and loader positions."""
        checkpoint = self._loaded_checkpoint
        if (checkpoint["validation_names"] != list(self.datasets_valid_dict.names)
                or set(checkpoint["validation"]) != set(self.datasets_valid_dict.names)):
            raise ValueError("Checkpoint validation datasets do not match the current session.")
        if set(checkpoint["best_validation_loss_dict"]) != set(self.best_validation_loss_dict):
            raise ValueError("Checkpoint model-selection datasets do not match the current session.")
        self.best_validation_loss_dict = checkpoint["best_validation_loss_dict"]
        self.progress_train.load_state_dict(checkpoint["progress_train"])
        self.value_logger_train.load_state_dict(checkpoint["values_logger_train"])
        self._restore_dataloader(self.dataloader_train, checkpoint["dataloader_train"], self.progress_train)
        for name, state in checkpoint["validation"].items():
            self.progress_valid_dict[name].load_state_dict(state["progress"])
            self.value_logger_valid_dict[name].load_state_dict(state["values_logger"])
            self._restore_dataloader(self.dataloader_valid_dict[name], state["dataloader"],
                                     self.progress_valid_dict[name])
        self._phase = checkpoint["phase"]
        self._validation_index = checkpoint["validation_index"]
        if self._distributed is not None:
            self._validation_round = checkpoint["validation_round"]
            self._restore_rank_buffers(checkpoint["buffers"])
        self._restore_accumulation(checkpoint)
        self._check_loop_state()
        self.best_model_epoch = checkpoint["best_model_epoch"]
        RandomnessGeneratorStates.from_dict(checkpoint["rng_state"]).apply()

    def _restore_rank_buffers(self, saved_buffers):
        buffers = dict(self.network.named_buffers())
        if not isinstance(saved_buffers, dict) or buffers.keys() != saved_buffers.keys():
            raise ValueError("Distributed checkpoint buffers do not match the model.")
        with torch.no_grad():
            for name, buffer in buffers.items():
                saved = saved_buffers[name]
                if not isinstance(saved, torch.Tensor) or saved.shape != buffer.shape or saved.dtype != buffer.dtype:
                    raise ValueError(f"Distributed checkpoint buffer {name!r} does not match the model.")
                buffer.copy_(saved)

    def _optimizer_parameters(self) -> list[torch.Tensor]:
        return list(dict.fromkeys(parameter for group in self.optimizer.param_groups for parameter in group["params"]))

    def _restore_accumulation(self, checkpoint: dict) -> None:
        steps = self.config_session.accumulation_steps
        if steps == 1 and "accumulation" not in checkpoint:
            return
        state = checkpoint.get("accumulation")
        if (steps == 1 or not isinstance(state, dict)
                or not {"steps", "batches", "samples", "gradients"} <= state.keys()
                or type(state["steps"]) is not int or state["steps"] != steps):
            raise ValueError("Checkpoint accumulation state does not match the configured accumulation_steps.")

        batches, samples, gradients = state["batches"], state["samples"], state["gradients"]
        if type(batches) is not int or type(samples) is not int:
            raise ValueError("Invalid checkpoint accumulation progress.")
        self._accumulated_batches = batches
        self._accumulated_samples = samples
        if batches == 0:
            if gradients is not None:
                raise ValueError("Invalid checkpoint gradients for an empty accumulation window.")
            return

        parameters = self._optimizer_parameters()
        if not isinstance(gradients, list) or len(gradients) != len(parameters):
            raise ValueError("Invalid checkpoint gradients for the optimizer parameters.")
        for parameter, gradient in zip(parameters, gradients):
            if gradient is not None and (not isinstance(gradient, torch.Tensor)
                                         or gradient.shape != parameter.shape or gradient.dtype != parameter.dtype):
                raise ValueError("A checkpoint gradient does not match its optimizer parameter.")
            parameter.grad = None if gradient is None else gradient.to(parameter.device)

    @staticmethod
    def _dataloader_settings(loader) -> Dict:
        if not isinstance(loader, StatefulDataLoader) or loader.generator is None or not loader.in_order:
            raise ValueError("Recovery requires StatefulDataLoader with an explicit generator and in_order=True.")
        if loader.persistent_workers:
            raise ValueError("Recovery currently requires persistent_workers=False.")
        return {"dataset_size": len(loader.dataset), "batch_size": loader.batch_size,
                "num_workers": loader.num_workers, "drop_last": loader.drop_last,
                "persistent_workers": loader.persistent_workers, "prefetch_factor": loader.prefetch_factor}

    def _dataloader_state(self, loader, progress) -> Dict:
        if id(loader) in self._pending_loader_states:
            return self._pending_loader_states[id(loader)]
        return {"settings": self._dataloader_settings(loader),
                # Do not create iterators (or start workers) for inactive loaders.
                "iterator": loader.state_dict() if progress.iter_current_epoch else None,
                "generator": loader.generator.get_state()}

    def _restore_dataloader(self, loader, state, progress) -> None:
        if state["settings"] != self._dataloader_settings(loader):
            raise ValueError("Checkpoint dataloader settings do not match the current session.")
        if (state["iterator"] is None) != (progress.iter_current_epoch == 0):
            raise ValueError("Checkpoint dataloader position is inconsistent with its progress.")
        loader.generator.set_state(state["generator"])
        if state["iterator"] is not None:
            self._pending_loader_states[id(loader)] = state

    def _dataloader_iterator(self, loader):
        state = self._pending_loader_states.pop(id(loader), None)
        if state is None:
            return iter(loader)
        # StatefulDataLoader restores lazily in iter(). Reconstructing its
        # sampler and worker seed consumes RNG; that setup is not a training step.
        rng = RandomnessGeneratorStates()
        loader.load_state_dict(state["iterator"])
        iterator = iter(loader)
        loader.generator.set_state(state["generator"])
        rng.apply()
        return iterator

    def _check_loop_state(self) -> None:
        count = len(self.datasets_valid_dict.names)
        index = self._validation_index
        if (self._phase not in ("training", "validation", "selection") or type(index) is not int
                or not 0 <= index <= count
                or (self._phase == "training" and index != 0)
                or (self._phase == "validation" and index == count)
                or (self._phase == "selection" and index != count)):
            raise ValueError("Inconsistent checkpoint execution phase.")
        epoch = self.progress_train.epoch
        if any(type(value) is not int or value < 0 for progress in
               [self.progress_train, *self.progress_valid_dict.values()] for value in progress.state_dict().values()):
            raise ValueError("Invalid checkpoint progress counters.")
        if self._phase != "training" and (epoch == 0 or self.progress_train.iter_current_epoch != 0
                                          or self.progress_train.samples_current_epoch != 0):
            raise ValueError("Inconsistent checkpoint training progress.")
        batches, samples = self._accumulated_batches, self._accumulated_samples
        if (batches != self.progress_train.iter_current_epoch % self.config_session.accumulation_steps
                or (samples == 0) != (batches == 0)
                or not batches <= samples <= self.progress_train.samples_current_epoch):
            raise ValueError("Inconsistent checkpoint accumulation progress.")
        for ind, name in enumerate(self.datasets_valid_dict.names):
            progress = self.progress_valid_dict[name]
            expected_epoch = epoch - int(self._phase == "validation" and ind >= index)
            active = self._phase == "validation" and ind == index
            if progress.epoch != expected_epoch or (not active and
                    (progress.iter_current_epoch != 0 or progress.samples_current_epoch != 0)):
                raise ValueError("Inconsistent checkpoint validation progress.")
        if self._distributed is not None:
            rounds = self._validation_round
            if type(rounds) is not int or rounds < 0 or (self._phase != "validation" and rounds != 0):
                raise ValueError("Invalid distributed checkpoint validation round.")
            if self._phase == "validation":
                name = self.datasets_valid_dict.names[index]
                if (rounds > self._validation_rounds(name) or self.progress_valid_dict[name].iter_current_epoch !=
                        min(rounds, len(self.dataloader_valid_dict[name]))):
                    raise ValueError("Distributed checkpoint validation ranks disagree with the batch round.")

    def _save_checkpoint(self, *, is_best: bool = False) -> None:
        """Commit one recovery point, including the selected inference model."""
        if self._distributed is not None:
            self._save_distributed_checkpoint(is_best)
            return
        self._check_loop_state()
        best_path = os.path.join(self.run_dir, SAVED_NETWORK_NAME)
        checkpoint_path = os.path.join(self.run_dir, "states", SAVED_CHECKPOINT_NAME)
        network_state = self.network.state_dict()
        if is_best:
            best_model = network_state
            best_model_epoch = self.progress_train.epoch - 1
        elif os.path.exists(checkpoint_path):
            # The export is only a convenience copy: it may have been removed
            # or its write interrupted. Carry forward the authoritative best.
            previous = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            best_model = previous["best_model"]
            best_model_epoch = previous["best_model_epoch"]
            del previous
        else:
            best_model = None
            best_model_epoch = None
        checkpoint = {**self._shared_training_state(network_state, best_model, best_model_epoch),
                      **self._rank_training_state()}
        atomic_torch_save(checkpoint, checkpoint_path)
        self.best_model_epoch = best_model_epoch
        if is_best:
            atomic_torch_save(best_model, best_path)

    def _shared_training_state(self, network_state, best_model, best_model_epoch):
        return {
            "format_version": TRAINING_CHECKPOINT_VERSION,
            "resume_settings": self._checkpoint_resume_settings(),
            "phase": self._phase,
            "validation_index": self._validation_index,
            "validation_names": list(self.datasets_valid_dict.names),
            "network": network_state,
            **self._optimizer_state(),
            "best_validation_loss_dict": self.best_validation_loss_dict,
            "best_model": best_model,
            "best_model_epoch": best_model_epoch,
        }

    def _rank_training_state(self):
        checkpoint = {
            "progress_train": self.progress_train.state_dict(),
            "values_logger_train": self.value_logger_train.state_dict(),
            "dataloader_train": self._dataloader_state(self.dataloader_train, self.progress_train),
            "validation": {name: {"progress": self.progress_valid_dict[name].state_dict(),
                                  "values_logger": self.value_logger_valid_dict[name].state_dict(),
                                  "dataloader": self._dataloader_state(self.dataloader_valid_dict[name],
                                                                        self.progress_valid_dict[name])}
                           for name in self.datasets_valid_dict.names},
            "rng_state": RandomnessGeneratorStates().to_dict(),
        }
        if self.config_session.accumulation_steps > 1:
            gradients = None
            if self._accumulated_batches:
                gradients = [parameter.grad for parameter in self._optimizer_parameters()]
            checkpoint["accumulation"] = {"steps": self.config_session.accumulation_steps,
                                          "batches": self._accumulated_batches, "samples": self._accumulated_samples,
                                          "gradients": gradients}
        return checkpoint

    def _save_distributed_checkpoint(self, is_best):
        distributed = self._distributed
        generation = distributed.primary_call(self._checkpoint_store.create_generation)
        best_model_epoch = self.progress_train.epoch - 1 if is_best else self.best_model_epoch
        best_model = None
        with distributed.check_ranks("checkpoint write"):
            self._check_loop_state()
            local = {**self._rank_training_state(), "rank": distributed.rank,
                     "buffers": dict(self.network.named_buffers())}
            atomic_torch_save(local, generation / f"rank-{distributed.rank}.pth")
            if distributed.primary:
                network_state = self.network.state_dict()
                if is_best:
                    best_model = network_state
                elif self._checkpoint_generation is not None:
                    best_model = self._read_distributed_shared_state()["best_model"]
                shared = self._shared_training_state(network_state, best_model, best_model_epoch)
                shared["validation_round"] = self._validation_round
                atomic_torch_save(shared, generation / "shared.pth")

        def publish():
            self._checkpoint_store.publish(generation)
            if is_best:
                atomic_torch_save(best_model, os.path.join(self.run_dir, SAVED_NETWORK_NAME))

        distributed.primary_call(publish)
        self._checkpoint_generation = generation
        self.best_model_epoch = best_model_epoch

    @abstractmethod
    def init_metrics(self) -> List[BaseMetricsClass] | None:
        pass

    def get_metrics_functionals_dict_from_metrics_classes(self,
                                                          metrics_classes:
                                                          List[BaseMetricsClass] | None) -> (
            Dict[str, Callable[..., Any]] | Dict[None, None]):
        if metrics_classes is None:
            return {}

        if not isinstance(metrics_classes, list) or not all(
                [isinstance(metrics_class, BaseMetricsClass) for metrics_class in metrics_classes]):
            raise TypeError(
                "The abstract `init_metrics_module` should implement a list of valid `BaseMetricsClass` instances.")

        if set(self.config_metrics.keys()) != set([_class.__class__.__name__ for _class in metrics_classes]):
            raise ValueError("The requested set of metrics classes from the metrics config does not match the "
                             "implemented metrics classes within the abstract `init_metrics_module` method.")

        metrics_functionals_dict: Dict[str, Callable[..., Any]] = {}
        for metrics_class in metrics_classes:
            requested_metrics_list = self.config_metrics[metrics_class.__class__.__name__]
            implemented_metrics = metrics_class.get_all_metric_functionals_dict()
            for metric in requested_metrics_list:
                if metric == "loss":
                    raise ValueError("Metric name `loss` is reserved for the session's loss function.")
                if metric not in implemented_metrics:
                    raise ValueError("The metrics config requested to use `{}`, which is not available in the "
                                     "set of metrics implemented at `{}`".format(metric, type(metrics_class).__name__))

            if len(requested_metrics_list) > 0:
                _metrics_functionals_dict = metrics_class.get_metrics(requested_metrics_list)
                if set(metrics_functionals_dict.keys()) & set(_metrics_functionals_dict):
                    raise ValueError(
                        "Duplicate keys found across the metrics from different `BaseMetricsClass` instances.")
                metrics_functionals_dict = {**metrics_functionals_dict, **_metrics_functionals_dict}

        return metrics_functionals_dict

    def init_hparams_dict(self) -> Dict[str, float | int]:
        hparams_dict = {
            "learning_rate": self.config_session.learning_rate,
            "mini_batch_size": self.config_session.mini_batch_size,
            "num_epochs": self.config_session.num_epochs,
            "weight_decay": self.config_session.weight_decay,
            "num_network_params": sum(p.numel() for p in self.network.parameters() if p.requires_grad)
        }

        return hparams_dict

    def append_hparams_dict(self, optional_hparams_dict: Dict) -> None:
        if not isinstance(optional_hparams_dict, dict) or not all(
                [isinstance(key, str) for key in optional_hparams_dict.keys()]):
            raise TypeError("Invalid `optional_hparams_dict` to be appended to the default one.")
        self.hparams_dict = {**self.hparams_dict, **optional_hparams_dict}

    def cleanup_previous_hparam_events_if_any(self):
        hparams_event_dir = os.path.join(self.run_dir, "hparams")
        if os.path.exists(hparams_event_dir):
            shutil.rmtree(hparams_event_dir)

    @abstractmethod
    def forward_pass(self, mini_batch: Dict[str, Any | torch.Tensor]) -> Dict[str, Any | torch.Tensor]:
        inp = mini_batch["some_key"].to(self.device)
        out = self.network(inp)

        _dict = {"input": inp,
                 "output": out}  # Keys corresponding to anything the loss function or metrics calculation would need.

        return _dict

    @abstractmethod
    def loss_function(self, **kwargs: Any) -> torch.Tensor:
        # Implement a keyword-only function with keys included in `self.forward_pass` output dictionary.
        # Optionally use some params from  self.config_session.loss_function_params

        return torch.empty(requires_grad=True)

    @staticmethod
    def get_loss_value(*, loss_tensor: torch.Tensor) -> float:
        # Override if `self.loss_function` provides non-scalar outputs.
        return loss_tensor.item()

    @staticmethod
    def infer_mini_batch_size(mini_batch: Dict[str, Any | torch.Tensor]) -> int:
        mini_batch_size = None
        for key, val in mini_batch.items():
            if isinstance(val, torch.Tensor):
                if mini_batch_size is None:
                    mini_batch_size = val.shape[0]  # Assuming PyTorch convention.
                else:
                    this_mini_batch_size = val.shape[0]
                    if this_mini_batch_size != mini_batch_size:
                        raise RuntimeError("Inconsistent sizes between different fields of the mini-batch.")

        if mini_batch_size is None:
            raise RuntimeError("Did not manage to infer the mini-batch size from the provided `mini_batch`. Check"
                               "the implementation of `self.dataloader_collate_function`")

        return mini_batch_size

    def _step_scheduler(self, step: int) -> None:
        monitor = self.config_session.scheduler_monitor
        if monitor is None:
            self.scheduler.step()
        else:
            logger = self.value_logger_valid_dict[monitor["dataset"]]
            values = logger.epoch_values if monitor["aggregation"] == "epoch" else logger.average_of_epoch
            self.scheduler.step(values[monitor["metric"]])
        for index, group in enumerate(self.optimizer.param_groups):
            self.writer.add_scalar(f"training/optimizer/lr_group_{index}", group["lr"], step)

    def _batch_location(self, valid_dataset_name: str | None = None, *, offset: int = 1) -> str:
        if valid_dataset_name is None:
            phase, progress = "training", self.progress_train
        else:
            phase, progress = f"validation {valid_dataset_name!r}", self.progress_valid_dict[valid_dataset_name]
        return f"{phase}, epoch {progress.epoch + 1}, mini-batch {progress.iter_current_epoch + offset}"

    def _check_debug_parameters(self, location: str, *, gradients: bool = False) -> None:
        parameters = {param: name for name, param in self.network.named_parameters()}
        for index, param in enumerate(self._optimizer_parameters()):
            parameters.setdefault(param, f"optimizer parameter {index}")
        for param, name in parameters.items():
            if gradients:
                check_finite(param.grad, location, f"gradient for {name!r}")
            else:
                check_finite(param, location, f"parameter {name!r}")

    def _forward_pass_checked(self, mini_batch, location):
        debug = self.config_session.debug
        if debug is None:
            return self.forward_pass(mini_batch)
        if debug.check_parameters:
            self._check_debug_parameters(location)
        if debug.check_inputs:
            check_finite(mini_batch, location, "input")
        try:
            outputs = self.forward_pass(mini_batch)
        except RuntimeError as error:
            raise RuntimeError(f"{location}: forward failed: {error}") from error
        if debug.check_outputs:
            check_finite(outputs, location, "output")
        return outputs

    def _backward_checked(self, loss, location):
        if self._grad_scaler is not None:
            loss = self._grad_scaler.scale(loss)
        debug = self.config_session.debug
        if debug is None:
            loss.backward()
            return
        try:
            loss.backward()
        except RuntimeError as error:
            raise RuntimeError(f"{location}: backward failed: {error}") from error
        self._check_debug_parameters(location, gradients=True)

    def _step_optimizer(self, location: str, *, samples: int | None = None) -> None:
        debug = self.config_session.debug
        scaler = self._grad_scaler
        parameters = self._optimizer_parameters() if (
            scaler is not None or samples is not None or self.config_session.max_grad_norm is not None) else []
        if scaler is not None:
            if not any(parameter.grad is not None for parameter in parameters):
                return
            scaler.unscale_(self.optimizer)
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if samples is not None:
            normalizer = samples
            if self._distributed is not None:
                # DDP averages each local sum across ranks before it reaches the optimizer.
                normalizer = self._distributed.sum(samples, dtype=torch.int64) / self._distributed.world_size
            with torch.no_grad():
                for gradient in gradients:
                    gradient.div_(normalizer)
        if debug is not None and (samples is not None or scaler is not None):
            self._check_debug_parameters(location, gradients=True)

        grad_norm = None
        if self.config_session.max_grad_norm is not None:
            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters,
                                                          self.config_session.max_grad_norm, error_if_nonfinite=True)
            except RuntimeError as error:
                if debug is not None:
                    raise RuntimeError(f"{location}: gradient clipping failed: {error}") from error
                if scaler is None:
                    raise
                try:
                    check_finite(gradients, location, "optimizer gradients")
                except FloatingPointError:
                    # Let the scaler skip the update on overflow.
                    pass
                else:
                    raise
        if scaler is None:
            self.optimizer.step()
        else:
            scale = scaler.get_scale()
            scaler.step(self.optimizer)
            scaler.update()
            updated_scale = scaler.get_scale()
            if updated_scale == 0:
                raise FloatingPointError(f"{location}: FP16 gradient scale underflowed to zero.")
            if updated_scale < scale:
                if samples is None:
                    self.optimizer.zero_grad(set_to_none=True)
                return
        if debug is not None and debug.check_parameters:
            self._check_debug_parameters(location)
        self.optimizer_updates += 1
        if self.config_session.scheduler_interval == "update":
            self._step_scheduler(self.optimizer_updates)
        if grad_norm is not None:
            self.writer.add_scalar("training/optimizer/grad_norm", grad_norm, self.optimizer_updates)

    def _finish_accumulation(self, location: str) -> None:
        self._step_optimizer(location, samples=self._accumulated_samples)
        self.optimizer.zero_grad(set_to_none=True)
        self._accumulated_batches = 0
        self._accumulated_samples = 0

    def do_one_training_iteration(self, mini_batch: Dict[str, Any | torch.Tensor]) -> None:
        debug = self.config_session.debug
        if debug is not None and debug.capture_failure:
            with capture_training_failure(self, mini_batch):
                self._run_training_iteration(mini_batch)
        else:
            self._run_training_iteration(mini_batch)

    @classmethod
    def replay_failure(cls, artifact, *, runs_parent_dir: str | None = None,
                       prepare: Callable[["TrainingBaseSession"], None] | None = None) -> None:
        """Replay one saved training mini-batch in a fresh run of this subclass."""
        replay_training_failure(cls, artifact, runs_parent_dir, prepare)

    def _run_training_iteration(self, mini_batch: Dict[str, Any | torch.Tensor]) -> None:
        performance = self._training_performance
        record_cuda_batch = performance is not None and performance.record_cuda_batch_start()
        self.network.train()
        location = self._batch_location()
        debug = self.config_session.debug
        distributed = self._distributed
        accumulate = self.config_session.accumulation_steps > 1
        with torch.autograd.set_detect_anomaly(True) if debug is not None and debug.anomaly_detection else nullcontext():
            with distributed.check_ranks(location) if distributed is not None else nullcontext():
                outs_dict, loss = self._training_loss(mini_batch, location)
                if debug is not None:
                    check_finite(loss, location, "loss")
                elif torch.isnan(loss).any().item():
                    raise FloatingPointError(f"{location}: NaN loss.")
                if distributed is not None or accumulate:
                    mini_batch_size = self.infer_mini_batch_size(mini_batch)
                    if mini_batch_size <= 0:
                        raise ValueError("Gradient accumulation requires a nonempty mini-batch.")

            if not accumulate:
                self.optimizer.zero_grad()
                if distributed is None:
                    self._backward_checked(loss, location)
                    self._step_optimizer(location)
                    mini_batch_size = self.infer_mini_batch_size(mini_batch)
                else:
                    self._backward_checked(loss * mini_batch_size, location)
                    self._step_optimizer(location, samples=mini_batch_size)
            else:
                # Accumulate summed gradients for the sample-mean loss.
                self._backward_checked(loss * mini_batch_size, location)
                self._accumulated_batches += 1
                self._accumulated_samples += mini_batch_size
                if self._accumulated_batches == self.config_session.accumulation_steps:
                    self._finish_accumulation(location)
        if record_cuda_batch:
            performance.record_cuda_batch_end()
        metrics_started = perf_counter() if performance is not None else None
        self.progress_train.increment_iter(mini_batch_size)
        # `outs_dict` is supposed to have all key-value pairs required by functionals in metrics.
        self.value_logger_train.update(self.loggable_train(**{"loss_tensor": loss}, **outs_dict),
                                       metric_inputs=outs_dict)
        if performance is not None:
            logging_started = perf_counter()
            performance.metrics_seconds += logging_started - metrics_started

        for param in self.value_logger_train.names:
            self.writer.add_scalar("training/{}/iterations".format(param),
                                   self.value_logger_train.current_values[param],
                                   self.progress_train.iter_total)
        if performance is not None:
            performance.logging_seconds += perf_counter() - logging_started

    def _training_loss(self, mini_batch, location):
        with self._autocast():
            if self._ddp_network is None:
                outputs = self._forward_pass_checked(mini_batch, location)
            else:
                raw_network = self.network
                self.network = self._ddp_network
                try:
                    outputs = self._forward_pass_checked(mini_batch, location)
                finally:
                    self.network = raw_network
            return outputs, self.loss_function(**_keyword_arguments(self.loss_function, outputs))

    def do_one_validation_iteration(self, mini_batch: Dict[str, Any | torch.Tensor], valid_dataset_name: str) -> None:
        self.network.eval()
        location = self._batch_location(valid_dataset_name)
        with self._autocast():
            with torch.no_grad():
                outs_dict = self._forward_pass_checked(mini_batch, location)
            loss = self.loss_function(**_keyword_arguments(self.loss_function, outs_dict))
        if self.config_session.debug is not None:
            check_finite(loss, location, "loss")
            self._check_debug_parameters(location, gradients=True)
        self.progress_valid_dict[valid_dataset_name].increment_iter(self.infer_mini_batch_size(mini_batch))
        self.value_logger_valid_dict[valid_dataset_name].update(
            self.loggable_valid_dict[valid_dataset_name](**{"loss_tensor": loss}, **outs_dict), metric_inputs=outs_dict)

        for param in self.value_logger_valid_dict[valid_dataset_name].names:
            self.writer.add_scalar("validation-{}/{}/iterations".format(valid_dataset_name, param),
                                   self.value_logger_valid_dict[valid_dataset_name].current_values[param],
                                   self.progress_valid_dict[valid_dataset_name].iter_total)

    def _write_epoch_metrics(self, logger: ValuesLogger, prefix: str, epoch: int) -> None:
        # A sample-weighted average of batch scores is not generally a dataset metric.
        for name, value in logger.average_of_epoch.items():
            suffix = "epochs" if name == "loss" else "batch_means"
            self.writer.add_scalar("{}/{}/{}".format(prefix, name, suffix), value, epoch)
        for name, value in logger.epoch_values.items():
            self.writer.add_scalar("{}/{}/epochs".format(prefix, name), value, epoch)

    def _reduce_epoch_metrics(self, logger: ValuesLogger) -> None:
        distributed = self._distributed
        if distributed is None:
            return
        count = logger.progress_manager.samples_current_epoch
        totals = distributed.sum([count, *(logger.average_of_epoch[name] * count for name in logger.names)],
                                 dtype=torch.float64)
        logger.average_of_epoch = {name: total / totals[0] for name, total in zip(logger.names, totals[1:])}
        if logger.epoch_metrics:
            states = distributed.collect({name: metric.state_dict() for name, metric in logger.epoch_metrics.items()})
            for name, metric in logger.epoch_metrics.items():
                metric.reset()
                for state in states:
                    metric.merge_state(state[name])

    def _limit_debug_batches(self, batches):
        debug = self.config_session.debug
        if debug is not None and debug.max_batches is not None:
            return islice(batches, min(debug.max_batches, sys.maxsize))
        return batches

    def _training_batches(self):
        batches = self._dataloader_iterator(self.dataloader_train)
        debug = self.config_session.debug
        if debug is not None and debug.overfit_batches is not None:
            first = next(batches, None)
            if first is None:
                raise RuntimeError("A fixed-batch debug run requires at least one training mini-batch.")
            return (deepcopy(first) for _ in range(debug.overfit_batches))
        return self._limit_debug_batches(batches)

    def _report_batch_progress(self, phase: str, progress: ProgressManager, logger: ValuesLogger, batches: int) -> None:
        if not self._is_primary:
            return
        debug = self.config_session.debug
        epochs = self.config_session.num_epochs
        if self._bounded_debug:
            epochs = 1
            batches = debug.overfit_batches if debug.overfit_batches is not None else min(batches, debug.max_batches)
        epoch_width = len(str(max(1, epochs - 1)))
        batch_width = len(str(max(1, batches - 1)))
        self.print(f"{phase} | epoch = {progress.epoch + 1:0{epoch_width}d}/{epochs}\t"
                   f"iter = {progress.iter_current_epoch:0{batch_width}d}/{batches}\t"
                   f"loss = {logger.current_values['loss']:.5f}")

    def do_one_training_epoch(self) -> None:
        interval = self.config_session.performance_interval
        if interval is not None and self._is_primary:
            self._training_performance = TrainingPerformance(interval, self._execution_device, self.writer)
        try:
            self._run_training_epoch()
        finally:
            self._training_performance = None
            if self._training_profiler is not None:
                self._training_profiler.finish(publish=False)

    def _run_training_epoch(self) -> None:
        if self._distributed is not None:
            self.dataloader_train.sampler.set_epoch(self.progress_train.epoch)
        performance = self._training_performance
        profiler, utilization = self._training_profiler, self._gpu_utilization
        make_batches = self._training_batches
        if profiler is not None:
            def profiled_batches():
                return profiler.measure_batches(self._training_batches(), self.progress_train)

            make_batches = profiled_batches
        batches = (make_batches() if performance is None else
                   performance.measure_batches(make_batches, self.progress_train))
        # TODO (#13): Progress bar à la tqdm?
        for mini_batch in batches:
            with profiler.region("train_batch") if profiler is not None else nullcontext():
                self.do_one_training_iteration(mini_batch)
            if (not self._bounded_debug
                    and self.progress_train.iter_current_epoch % self.config_session.checkpoint_interval == 0):
                checkpoint_started = perf_counter() if performance is not None else None
                with profiler.region("checkpoint") if profiler is not None else nullcontext():
                    self._save_checkpoint()
                if performance is not None:
                    performance.checkpoint_seconds += perf_counter() - checkpoint_started
            logging_started = perf_counter() if performance is not None else None
            self._report_batch_progress("training", self.progress_train, self.value_logger_train,
                                        len(self.dataloader_train))
            if performance is not None:
                performance.logging_seconds += perf_counter() - logging_started
            if utilization is not None:
                utilization.sample(self.progress_train.iter_total)

        # The last mini-batch checkpoint can still contain a partial window. On
        # recovery the exhausted loader leads back here to apply that update once.
        if self._accumulated_batches:
            self._finish_accumulation(self._batch_location(offset=0))
        self._reduce_epoch_metrics(self.value_logger_train)
        self._write_epoch_metrics(self.value_logger_train, "training", self.progress_train.epoch + 1)
        self.progress_train.increment_epoch()

    def do_one_validation_epoch(self, valid_dataset_name: str) -> None:
        loader = self.dataloader_valid_dict[valid_dataset_name]
        progress = self.progress_valid_dict[valid_dataset_name]
        logger = self.value_logger_valid_dict[valid_dataset_name]
        if self._distributed is None:
            for mini_batch in self._limit_debug_batches(self._dataloader_iterator(loader)):
                self.do_one_validation_iteration(mini_batch, valid_dataset_name)
                if not self._bounded_debug and progress.iter_current_epoch % self.config_session.checkpoint_interval == 0:
                    self._save_checkpoint()
                self._report_batch_progress(f"validation-{valid_dataset_name}", progress, logger, len(loader))
        else:
            self._run_distributed_validation(valid_dataset_name, loader, progress, logger)

        self._reduce_epoch_metrics(logger)
        self._write_epoch_metrics(logger, f"validation-{valid_dataset_name}", progress.epoch + 1)
        progress.increment_epoch()

    def _validation_rounds(self, name):
        dataset = self.datasets_valid_dict.datasets[self.datasets_valid_dict.names.index(name)]
        world_size = self._distributed.world_size
        longest_shard = (len(dataset) + world_size - 1) // world_size
        batch_size = self.config_session.mini_batch_size
        return (longest_shard + batch_size - 1) // batch_size

    def _run_distributed_validation(self, name, loader, progress, logger):
        distributed = self._distributed
        if self._validation_round == 0:
            distributed.broadcast_buffers(self.network)
        local_batches = len(loader)
        location = f"validation {name!r}"
        with distributed.check_ranks(location):
            batches = self._dataloader_iterator(loader) if self._validation_round < local_batches else None
        rounds = self._validation_rounds(name)
        interval = self.config_session.checkpoint_interval
        while self._validation_round < rounds:
            next_checkpoint = (self._validation_round // interval + 1) * interval
            end = min(next_checkpoint, rounds)
            with distributed.check_ranks(location):
                for index in range(self._validation_round, min(end, local_batches)):
                    self.do_one_validation_iteration(next(batches), name)
                    self._report_batch_progress(f"validation-{name}", progress, logger, local_batches)
                    if index + 1 == local_batches and next(batches, None) is not None:
                        raise ValueError("Validation loader produced more batches than expected.")
            self._validation_round = end
            if end == next_checkpoint:
                self._save_checkpoint()
        self._pending_loader_states.pop(id(loader), None)
        self._validation_round = 0

    def _run_bounded_debug(self):
        self.value_logger_train.reset_epoch()
        self.do_one_training_epoch()
        if self.config_session.debug.overfit_batches is None:
            self._phase = "validation"
            for index, name in enumerate(self.datasets_valid_dict.names):
                self._validation_index = index
                self.value_logger_valid_dict[name].reset_epoch()
                self.do_one_validation_epoch(name)
            if self.config_session.scheduler_interval == "epoch":
                self._step_scheduler(self.progress_train.epoch)
            self._phase = "training"
            self._validation_index = 0

    @contextmanager
    def _training_instrumentation(self):
        config = self.config_session
        if self._is_primary:
            if config.gpu_utilization_interval is not None:
                self._gpu_utilization = GPUUtilization(config.gpu_utilization_interval,
                                                       self._execution_device, self.writer)
            if config.training_profile is not None:
                self._training_profiler = TrainingProfiler(config.training_profile, self._execution_device,
                                                           self.run_dir)
        try:
            yield
        finally:
            if self._training_profiler is not None:
                self._training_profiler.finish(publish=False)
            if self._gpu_utilization is not None:
                self._gpu_utilization.close()
            self._gpu_utilization = self._training_profiler = None

    def train(self):
        with self._execution_context(), self._training_instrumentation():
            if self._distributed is not None:
                self._run_distributed_training()
                return
            if self._bounded_debug:
                try:
                    self._run_bounded_debug()
                finally:
                    self.writer.close()
            else:
                self._run_checkpointed_training()

    def _run_distributed_training(self):
        distributed = self._distributed
        if not distributed.active:
            raise RuntimeError("A distributed session can only train once.")
        try:
            trimmed = len(self.dataset_train) % distributed.world_size
            self._message(f"DDP uses {distributed.world_size} ranks, trimming {trimmed} training samples per epoch.")
            self._run_checkpointed_training()
            distributed.barrier()
        except BaseException as error:
            _log.error("DDP rank %s failed during %s: %s", distributed.rank, self._phase, error)
            raise
        finally:
            try:
                self.writer.close()
            finally:
                distributed.close()

    def _run_checkpointed_training(self):
        # Preserve the initialized state too, so an interrupted first epoch can restart.
        if self._distributed is None:
            has_checkpoint = os.path.exists(os.path.join(self.run_dir, "states", SAVED_CHECKPOINT_NAME))
        else:
            has_checkpoint = self._checkpoint_generation is not None
        if not has_checkpoint:
            self._save_checkpoint()

        while self.progress_train.epoch < self.config_session.num_epochs or self._phase != "training":
            if self._phase == "training":
                if self.progress_train.iter_current_epoch == 0:
                    self.value_logger_train.reset_epoch()
                self.do_one_training_epoch()
                self._message("\t === averaged over this epoch = {:.5f} === ".format(
                    self.value_logger_train.average_of_epoch["loss"]))
                self._phase = "validation"
                self._save_checkpoint()

            while self._validation_index < len(self.datasets_valid_dict.names):
                self._message("\n")
                valid_dataset_name = self.datasets_valid_dict.names[self._validation_index]

                if self.progress_valid_dict[valid_dataset_name].iter_current_epoch == 0:
                    self.value_logger_valid_dict[valid_dataset_name].reset_epoch()
                self.do_one_validation_epoch(valid_dataset_name)
                self._message("\t === averaged over this epoch = {:.5f} === ".format(
                    self.value_logger_valid_dict[valid_dataset_name].average_of_epoch["loss"]))
                self._validation_index += 1
                if self._validation_index == len(self.datasets_valid_dict.names):
                    self._phase = "selection"
                self._save_checkpoint()

            # Individual best records must not change until every validation set
            # has finished, so interrupted validation cannot change the votes.
            self._phase = "selection"
            # The selection checkpoint precedes the epoch scheduler step. The next
            # checkpoint commits both the updated scheduler and the next epoch's phase.
            if self.config_session.scheduler_interval == "epoch":
                self._step_scheduler(self.progress_train.epoch)
            i_epoch = self.progress_train.epoch - 1
            vote_for_epoch_as_successful: List[bool] = []
            for ind_set, valid_dataset_name in enumerate(self.datasets_valid_dict.names):
                if not self.datasets_valid_dict.only_for_demo[ind_set]:
                    best_validation_loss, best_previous_epoch = self.best_validation_loss_dict[valid_dataset_name]
                    current_epoch_valid_loss = self.value_logger_valid_dict[valid_dataset_name].average_of_epoch["loss"]
                    self._message(
                        ".. Best previous loss for Validation-{}  was {:.5f} "
                        "(at epoch {}/{}) and is now {:.5f}.".format(valid_dataset_name, best_validation_loss,
                                                                     best_previous_epoch + 1,
                                                                     self.config_session.num_epochs,
                                                                     current_epoch_valid_loss), end=" --> ")
                    if current_epoch_valid_loss < best_validation_loss:
                        self.best_validation_loss_dict[valid_dataset_name] = (current_epoch_valid_loss, i_epoch)
                        self._message("Voting FOR this model.")
                        vote_for_epoch_as_successful.append(True)
                    else:
                        self._message("Voting AGAINST this model.")
                        vote_for_epoch_as_successful.append(False)

            is_best = all(vote_for_epoch_as_successful)
            self._phase = "training"
            self._validation_index = 0
            self._save_checkpoint(is_best=is_best)

            if is_best and self._is_primary:
                if DO_LOG_HPARAMS:
                    self.cleanup_previous_hparam_events_if_any()
                    self.writer.add_hparams(hparam_dict=self.hparams_dict,
                                            metric_dict={"best_loss_{}".format(_k): _v for _k, (_v, _i) in
                                                         self.best_validation_loss_dict.items()}, run_name="hparams")

                self._message("SAVED the model at the epoch {}/{} ..".format(
                    i_epoch + 1, self.config_session.num_epochs))
            self._message("\n")

        self._message("\nThis is the end of training and validation.")
        if self.best_model_epoch is not None:
            self._message("The best model was saved at epoch {}/{}.".format(self.best_model_epoch + 1,
                                                                             self.config_session.num_epochs))
            # TODO: JIT-compilation of the final saved model.2

        self.writer.close()

    def __call__(self):
        try:
            self.train()
        finally:
            self.writer.close()
