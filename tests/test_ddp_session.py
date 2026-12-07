"""Exercise TrainingBaseSession through torchrun on two local workers."""

import json
from functools import partial
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
import torch.distributed as dist

from torchbase import TrainingBaseSession
from torchbase.utils.checkpoint import DistributedCheckpointStore
from torchbase.utils.data import ValidationDatasetsDict
from torchbase.utils.distributed import DistributedRun
from torchbase.utils.metrics import EpochMetric
from torchbase.utils.metrics_instances import BinaryClassificationMetrics
from torchbase.utils.session import RandomnessGeneratorStates


def examples(ids):
    ids = torch.tensor(ids)
    return {"ids": ids, "inputs": (ids.float() / 16).reshape(-1, 1), "target": (ids % 3 == 0).float().reshape(-1, 1)}


class ParallelSession(TrainingBaseSession):
    def __init__(self, *args, **kwargs):
        self.train_batches = [[], []]
        self.validation_ids = {name: [[], []] for name in ("valid", "tiny")}
        self.reports = []
        super().__init__(*args, **kwargs)

    def init_datasets(self):
        self.setup_randomness = (random.random(), np.random.random(), torch.rand(()).item())

        def dataset(ids):
            result = Dataset.from_dict(examples(ids))
            result.set_format("torch")
            return result

        return dataset(range(11)), ValidationDatasetsDict((dataset(range(5)), dataset([5])),
                                                          (False, False), ("valid", "tiny"))

    def init_network(self):
        layer = torch.nn.Linear(1, 1)
        with torch.no_grad():
            layer.weight.fill_(0.2)
            layer.bias.fill_(-0.1)
        layer.register_buffer("validation_shift", torch.tensor(0.0))
        return layer

    def init_optimizer(self):
        if self.config_data.get("cpu_scaler"):
            self._grad_scaler = torch.amp.GradScaler("cpu")
        return torch.optim.SGD(self.network.parameters(), lr=0.2, momentum=0.3)

    def init_scheduler(self):
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.7)

    def init_metrics(self):
        return [BinaryClassificationMetrics(keyword_maps={"target": "binary_ground_truth",
                                                           "probability": "prediction_probabilities"})]

    def forward_pass(self, mini_batch):
        output = self.network(mini_batch["inputs"].to(self.device))
        if self.network.training:
            assert isinstance(self.network, torch.nn.parallel.DistributedDataParallel)
            self.train_batches[self.progress_train.epoch].append(mini_batch["ids"].tolist())
        else:
            assert not isinstance(self.network, torch.nn.parallel.DistributedDataParallel)
            name = self.datasets_valid_dict.names[self._validation_index]
            self.validation_ids[name][self.progress_valid_dict[name].epoch].extend(mini_batch["ids"].tolist())
            output = output + self.network.validation_shift
        return {"output": output, "target": mini_batch["target"].to(self.device),
                "probability": output.float().sigmoid()}

    def loss_function(self, *, output, target):
        if self.config_data.get("fail") and self._distributed.rank == 1:
            output = output * float("nan")
        return torch.nn.functional.mse_loss(output, target) * 0.01

    def do_one_training_epoch(self):
        super().do_one_training_epoch()
        # Rank one must use rank zero's buffer while evaluating its shard.
        self.network.validation_shift.fill_(100 * self._distributed.rank)

    def do_one_training_iteration(self, mini_batch):
        if self.config_data.get("cpu_scaler") and self._distributed.rank == 1 and not self.progress_train.iter_total:
            with self.network.weight.register_hook(lambda grad: torch.full_like(grad, float("inf"))):
                super().do_one_training_iteration(mini_batch)
        else:
            super().do_one_training_iteration(mini_batch)

    def print(self, report, end=None):
        self.reports.append(report)


def config(device="cpu", accumulation=2, fail=False, cpu_scaler=False):
    return {
        "session": {"distributed": True, "device_name": device, "mini_batch_size": 2, "num_epochs": 2,
                    "learning_rate": 0.2, "checkpoint_interval": 1, "max_grad_norm": 0.004,
                    "scheduler_interval": "update", "accumulation_steps": accumulation,
                    "precision": "fp16" if device == "cuda" else "full"},
        "network": {"architecture": "Linear"},
        "data": {"fail": fail, "cpu_scaler": cpu_scaler},
        "metrics": {"BinaryClassificationMetrics": ["f1_score_macro"]},
    }


def worker(folder, mode, device):
    torch.set_num_threads(1)
    rank = int(os.environ["RANK"])
    torch.manual_seed(42 if rank == 0 else 999)
    try:
        session = ParallelSession(config(device, accumulation=1 if mode == "overflow" else 2, fail=mode == "failure",
                                         cpu_scaler=mode == "overflow"),
                                  runs_parent_dir=str(Path(folder, "runs")))
    except (FileExistsError, RuntimeError) as error:
        if mode != "setup-failure":
            raise
        if rank == 0:
            assert isinstance(error, FileExistsError)
        else:
            assert "DDP rank 0 failed: FileExistsError" in str(error)
        assert not dist.is_initialized()
        return
    assert mode != "setup-failure", "Both workers should fail if rank zero cannot create the runs directory"
    rank_rng = torch.get_rng_state().tolist()
    if mode == "failure":
        try:
            session.train()
        except FloatingPointError as error:
            assert rank == 1 and "NaN loss" in str(error)
        except RuntimeError as error:
            assert rank == 0 and "DDP rank 1 failed" in str(error) and "NaN loss" in str(error)
        else:
            raise AssertionError("Both workers should fail after rank one's NaN loss")
    else:
        session.train()
        try:
            session.train()
        except RuntimeError as error:
            assert "can only train once" in str(error)
        else:
            raise AssertionError("A closed distributed session cannot train again")
    assert not dist.is_initialized()
    with open(Path(folder, f"rank-{rank}.json"), "w") as file:
        json.dump({
            "run_dir": session.run_dir,
            "reports": session.reports,
            "batches": session.train_batches,
            "validation_ids": session.validation_ids,
            "setup_randomness": session.setup_randomness,
            "initial_training_rng": rank_rng,
            "scaler": None if session._grad_scaler is None else session._grad_scaler.state_dict(),
            "validation": {name: [logger.average_of_epoch["loss"], logger.epoch_values["f1_score_macro"]]
                           for name, logger in session.value_logger_valid_dict.items()},
            "best": session.best_validation_loss_dict,
            "best_epoch": session.best_model_epoch,
            "updates": session.optimizer_updates,
            "scheduler": session.scheduler.state_dict(),
        }, file)
    torch.save({name: tensor.cpu() for name, tensor in session.network.state_dict().items()},
               Path(folder, f"state-{rank}.pth"))


GLOO_AVAILABLE = dist.is_available() and dist.is_gloo_available()
NCCL_TEST = (os.environ.get("TORCHBASE_TEST_NCCL") == "1" and dist.is_available()
             and dist.is_nccl_available() and torch.cuda.device_count() >= 2)


class DistributedSessionTests(unittest.TestCase):
    @staticmethod
    def launch(folder, mode, device="cpu"):
        env = {**os.environ, "OMP_NUM_THREADS": "1", "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo"}
        coverage = sys.modules.get("coverage")
        if coverage is not None and (collector := coverage.Coverage.current()) is not None:
            env["TORCHBASE_TEST_COVERAGE_CONFIG"] = collector.config.config_file or "-"
            env["COVERAGE_FILE"] = str(Path(collector.config.data_file).resolve())
        if sys.platform == "darwin" and device == "cpu":
            # Use the same file-based Gloo rendezvous as the prototype on macOS runners.
            command = [sys.executable, "-c",
                       "import sys; from tests.test_ddp_session import spawn_local_gloo; "
                       "spawn_local_gloo(*sys.argv[1:])", folder, mode]
        else:
            command = [sys.executable, "-m", "torch.distributed.run", "--rdzv-backend=c10d",
                       "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1", "--nproc-per-node=2",
                       "-m", "tests.test_ddp_session", folder, mode, device]
        return subprocess.run(command, env=env, capture_output=True, text=True, timeout=110)

    def test_launch_validation(self):
        class CustomLoaderSession(ParallelSession):
            def init_dataloaders(self):
                raise AssertionError("Custom loaders must be rejected before setup")

        with patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "1", "LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"},
                        clear=True):
            with self.assertRaisesRegex(ValueError, "distributed=True"):
                DistributedRun.from_environment(False, torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "CUDA GPU per worker"), patch("torch.cuda.is_available",
                                                                                 return_value=False):
                DistributedRun.from_environment(True, torch.device("cuda"))
            with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=2):
                self.assertEqual(DistributedRun.from_environment(True, torch.device("cuda")).device,
                                 torch.device("cuda:1"))
                with self.assertRaisesRegex(ValueError, "matching LOCAL_RANK"):
                    DistributedRun.from_environment(True, torch.device("cuda:0"))
            with self.assertRaisesRegex(ValueError, "CUDA/NCCL and CPU/Gloo"):
                DistributedRun.from_environment(True, torch.device("mps"))
            with self.assertRaisesRegex(ValueError, "requires source_run_dir_tag"):
                ParallelSession(config(), create_run_dir_afresh=False)
            with self.assertRaisesRegex(ValueError, "do not support warm starts"):
                ParallelSession(config(), source_run_dir_tag="source")
            debug_config = config()
            debug_config["session"]["debug"] = {"max_batches": 1}
            with self.assertRaisesRegex(ValueError, "bounded debug"):
                ParallelSession(debug_config)
            with self.assertRaisesRegex(ValueError, "default init_dataloaders"):
                CustomLoaderSession(config())
            with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1"}):
                with self.assertRaisesRegex(ValueError, "single-node"):
                    DistributedRun.from_environment(True, torch.device("cpu"))
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "require torchrun"):
                DistributedRun.from_environment(True, torch.device("cpu"))
        with patch.dict(os.environ, {"WORLD_SIZE": "not-a-number"}):
            with self.assertRaisesRegex(ValueError, "WORLD_SIZE must be an integer"):
                DistributedRun.from_environment(True, torch.device("cpu"))

    def test_custom_epoch_metric_without_merge_is_rejected(self):
        self.addCleanup(RandomnessGeneratorStates().apply)
        with tempfile.TemporaryDirectory() as folder:
            local_config = config()
            local_config["session"]["distributed"] = False
            session = ParallelSession(local_config, folder)
            try:
                metric = session.value_logger_train.epoch_metrics["f1_score_macro"]
                with patch.object(type(metric), "merge_state", EpochMetric.merge_state):
                    with self.assertRaisesRegex(ValueError, "epoch metric 'f1_score_macro' must implement merge_state"):
                        session._validate_distributed_training()
            finally:
                session.writer.close()

    def check_training(self, folder, accumulation, device):
        outcomes = [json.loads(Path(folder, f"rank-{rank}.json").read_text()) for rank in range(2)]
        states = [torch.load(Path(folder, f"state-{rank}.pth"), weights_only=True) for rank in range(2)]
        primary, secondary = outcomes
        self.assertEqual(primary["run_dir"], secondary["run_dir"])
        self.assertEqual(primary["setup_randomness"], secondary["setup_randomness"])
        self.assertNotEqual(primary["initial_training_rng"], secondary["initial_training_rng"])
        self.assertEqual(len(list(Path(folder, "runs").iterdir())), 1)
        self.assertFalse(secondary["reports"])
        self.assertTrue(any("trimming 1 training samples" in report for report in primary["reports"]))
        self.assertEqual(primary["validation"], secondary["validation"])
        self.assertEqual(primary["best"], secondary["best"])
        self.assertEqual(primary["scheduler"], secondary["scheduler"])
        inject_overflow = accumulation == 1
        self.assertEqual(primary["updates"], 5 if inject_overflow else 4)
        self.assertEqual(primary["scaler"], secondary["scaler"])
        if inject_overflow:
            self.assertEqual(primary["scaler"]["scale"], 32768)

        run_dir = Path(primary["run_dir"])
        self.assertTrue((run_dir / "config.json").is_file())
        generation = DistributedCheckpointStore(run_dir / "states", 2).read_generation()
        self.assertEqual({file.name for file in generation.iterdir()}, {"shared.pth", "rank-0.pth", "rank-1.pth"})
        self.assertEqual(len(list(run_dir.glob("events.out.tfevents.*"))), 1)
        exported = torch.load(run_dir / "network.pth", weights_only=True, map_location="cpu")
        self.assertEqual(set(exported), {"weight", "bias", "validation_shift"})
        events = EventAccumulator(str(run_dir)).Reload()
        norms = events.Scalars("training/optimizer/grad_norm")
        self.assertEqual([event.step for event in norms], list(range(1, primary["updates"] + 1)))
        self.assertTrue(any(event.value > 0.004 for event in norms))

        model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            model.weight.fill_(0.2)
            model.bias.fill_(-0.1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)
        metric = BinaryClassificationMetrics().get_epoch_metric("f1_score_macro")
        orders = []
        for epoch, (first_rank, second_rank) in enumerate(zip(primary["batches"], secondary["batches"])):
            self.assertEqual([len(batch) for batch in first_rank], [2, 2, 1])
            self.assertEqual([len(batch) for batch in second_rank], [2, 2, 1])
            combined = [left + right for left, right in zip(first_rank, second_rank)]
            ids = sum(combined, [])
            self.assertEqual(len(set(ids)), 10)
            sampler_order = torch.randperm(11, generator=torch.Generator().manual_seed(42 + epoch)).tolist()[:10]
            self.assertEqual(sum(first_rank, []), sampler_order[::2])
            self.assertEqual(sum(second_rank, []), sampler_order[1::2])
            orders.append(ids)
            self.assertEqual(primary["validation_ids"]["valid"][epoch], [0, 2, 4])
            self.assertEqual(secondary["validation_ids"]["valid"][epoch], [1, 3])
            self.assertEqual(primary["validation_ids"]["tiny"][epoch], [5])
            self.assertEqual(secondary["validation_ids"]["tiny"][epoch], [])
            for index in range(0, len(combined), accumulation):
                if inject_overflow and epoch == index == 0:
                    continue
                data = examples(sum(combined[index:index + accumulation], []))
                optimizer.zero_grad()
                loss = (model(data["inputs"]) - data["target"]).square().mean() * 0.01
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.004)
                optimizer.step()
                scheduler.step()
        self.assertNotEqual(*orders)
        tolerance = 2e-6 if device == "cpu" else 1e-4
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)
            torch.testing.assert_close(states[0][name], parameter, rtol=0, atol=tolerance)
        for name, ids in (("valid", list(range(5))), ("tiny", [5])):
            data = examples(ids)
            with torch.no_grad():
                output = model(data["inputs"])
                loss = (output - data["target"]).square().mean() * 0.01
                metric.reset()
                metric.update(binary_ground_truth=data["target"], prediction_probabilities=output.sigmoid())
            self.assertAlmostEqual(primary["validation"][name][0], loss.item(), delta=tolerance)
            self.assertAlmostEqual(primary["validation"][name][1], metric.compute())
            self.assertAlmostEqual(events.Scalars(f"validation-{name}/loss/epochs")[-1].value, loss.item(),
                                   delta=tolerance)

    @unittest.skipUnless(GLOO_AVAILABLE, "requires Gloo")
    def test_two_process_gloo_matches_reference(self):
        for mode, accumulation in (("success", 2), ("overflow", 1)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                result = self.launch(folder, mode)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.check_training(folder, accumulation, "cpu")

    @unittest.skipUnless(GLOO_AVAILABLE, "requires Gloo")
    def test_rank_local_loss_failure_reaches_both_workers_and_closes_group(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.launch(folder, "failure")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("DDP rank 1 failed during training", result.stderr)
            self.assertIn("DDP rank 0 failed during training", result.stderr)

    @unittest.skipUnless(GLOO_AVAILABLE, "requires Gloo")
    def test_rank_zero_setup_failure_reaches_both_workers_and_closes_group(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "runs").write_text("The run directory cannot be created here.")
            result = self.launch(folder, "setup-failure")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("DDP rank 0 failed during setup", result.stderr)
            self.assertIn("DDP rank 1 failed during setup", result.stderr)

    @unittest.skipUnless(NCCL_TEST, "requires two CUDA GPUs, NCCL and TORCHBASE_TEST_NCCL=1")
    def test_two_gpu_nccl_fp16_matches_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.launch(folder, "success", "cuda")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.check_training(folder, 2, "cuda")


def run_worker(folder, mode, device):
    run = worker
    if mode.startswith("recovery-"):
        from tests.test_distributed_recovery import recovery_worker

        run = recovery_worker
    elif mode.startswith("example-"):
        from tests.test_examples import distributed_example_worker

        run = distributed_example_worker
    coverage_config = os.environ.get("TORCHBASE_TEST_COVERAGE_CONFIG")
    if coverage_config is None:
        run(folder, mode, device)
    else:
        from coverage import Coverage

        collector = Coverage(config_file=coverage_config if coverage_config != "-" else True, data_suffix=True)
        try:
            with collector.collect():
                run(folder, mode, device)
        finally:
            collector.save()


def _local_gloo_worker(rank, folder, mode, rendezvous):
    os.environ.update({"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "RANK": str(rank), "LOCAL_RANK": str(rank)})
    initialize_process_group = partial(dist.init_process_group, init_method=rendezvous, rank=rank, world_size=2)
    with patch.object(dist, "init_process_group", initialize_process_group):
        run_worker(folder, mode, "cpu")


def spawn_local_gloo(folder, mode):
    with tempfile.TemporaryDirectory() as store_dir:
        rendezvous = Path(store_dir, "gloo-store").as_uri()
        torch.multiprocessing.spawn(_local_gloo_worker, args=(folder, mode, rendezvous), nprocs=2)


if __name__ == "__main__":
    run_worker(*sys.argv[1:])
