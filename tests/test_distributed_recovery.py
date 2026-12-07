"""Restart a full two-worker session at training and validation boundaries."""

import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from tests import test_ddp_session, test_session_resume
from torchbase import TrainingBaseSession
from torchbase import session as session_module
from torchbase.utils.checkpoint import DistributedCheckpointStore, atomic_torch_save
from torchbase.utils.data import ValidationDatasetsDict


class RecoverySession(test_ddp_session.ParallelSession):
    def __init__(self, *args, stop=None, **kwargs):
        self.stop = stop
        self.trace = []
        super().__init__(*args, **kwargs)

    def init_datasets(self):
        # Include a dataset where rank one finishes a round earlier and a
        # dataset where it never creates a validation iterator.
        train, _ = super().init_datasets()
        return train, ValidationDatasetsDict((train.select(range(9)), train.select([5])),
                                             (False, False), ("valid", "tiny"))

    @staticmethod
    def dataloader_collate_function(batch):
        collated = torch.utils.data.default_collate(batch)
        inputs = collated["inputs"]
        collated["inputs"] = inputs + 0.01 * (torch.rand_like(inputs) + random.random() + np.random.random())
        return collated

    def init_network(self):
        layer = super().init_network()
        layer.register_buffer("scratch", torch.tensor(0.0), persistent=False)
        return layer

    def do_one_training_iteration(self, mini_batch):
        TrainingBaseSession.do_one_training_iteration(self, mini_batch)

    def forward_pass(self, mini_batch):
        outs = super().forward_pass(mini_batch)
        self.trace.append((self._phase, self._validation_index, mini_batch["ids"].tolist(),
                           mini_batch["inputs"].flatten().tolist()))
        if self.network.training:
            self.network.module.scratch.add_(self._distributed.rank + 1)
        else:
            # Mutate rank-specific buffers so a resumed validation round must
            # use the saved buffers instead of broadcasting again.
            self.network.validation_shift.add_(0.01 * (self._distributed.rank + 1))
            self.network.scratch.add_(self._distributed.rank + 1)
        return outs

    def _save_checkpoint(self, *, is_best=False):
        super()._save_checkpoint(is_best=is_best)
        epoch = self.progress_train.epoch
        if self._phase == "training" and epoch == 0:
            stops = {1: "window", 2: "update"}
            if self.stop is not None and self.stop == stops.get(self.progress_train.iter_current_epoch):
                raise KeyboardInterrupt
        if self._phase == "validation" and epoch == 1 and self._validation_index == 0:
            if (self.stop, self._validation_round) in (("validation", 1), ("exhausted", 2)):
                raise KeyboardInterrupt
        if self._phase == "selection" and epoch == 1 and self.stop == "selection":
            raise KeyboardInterrupt
        if self._phase == "training" and epoch == 1 and self.stop == "best" and is_best:
            raise KeyboardInterrupt


def recovery_worker(folder, mode, device):
    rank = int(os.environ["RANK"])
    torch.set_num_threads(1)
    runs = Path(folder, "runs")
    previous = next(runs.iterdir(), None) if runs.exists() else None
    missing_export = previous is not None and not (previous / "network.pth").exists()
    seed = (42 if rank == 0 else 999) + (100 if previous is not None else 0)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    mode = mode.removeprefix("recovery-")
    config = test_ddp_session.config(device, cpu_scaler=device == "cpu")
    config["session"]["scheduler_interval"] = "epoch"
    if mode == "exhausted":
        config["session"]["checkpoint_interval"] = 2
        config["session"]["gpu_utilization_interval"] = 2
        config["session"]["training_profile"] = {"start_batch": 1, "num_batches": 1}
    if mode == "incompatible":
        config["session"]["max_grad_norm"] *= 2
    session = RecoverySession(config, str(runs), create_run_dir_afresh=previous is None,
                              source_run_dir_tag=None if previous is None else previous.name, stop=mode)
    if mode == "incompatible":
        raise AssertionError("A changed clipping limit was accepted")
    if missing_export and session.best_model_epoch is not None:
        assert (previous / "network.pth").is_file()

    def save(state, path):
        if Path(path).name == "rank-1.pth":
            if mode == "write-error":
                raise OSError("injected rank-one checkpoint write failure")
            if mode == "lost-rank":
                atomic_torch_save(state, path)
                Path(folder, "lost-rank-after-write").touch()
                os._exit(77)
        atomic_torch_save(state, path)

    try:
        with patch.object(session_module, "atomic_torch_save", side_effect=save):
            session.train()
    except KeyboardInterrupt:
        assert mode not in ("finish", "write-error", "lost-rank")
    else:
        assert mode == "finish", f"{mode} did not interrupt the run"
    assert not dist.is_initialized()
    Path(folder, f"{mode}-trace-{rank}.json").write_text(json.dumps(session.trace))


class DistributedRecoveryTests(unittest.TestCase):
    def launch(self, folder, mode, device="cpu", *, fail=False):
        result = test_ddp_session.DistributedSessionTests.launch(folder, f"recovery-{mode}", device)
        if fail:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def assert_nested_equal(self, actual, expected):
        test_session_resume.TrainingBaseSessionResumeUnitTest.assert_nested_equal(self, actual, expected)

    @staticmethod
    def store(folder):
        return DistributedCheckpointStore(next(Path(folder, "runs").iterdir()) / "states", 2)

    @staticmethod
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def compare_trajectories(self, baseline, interrupted, modes):
        expected = self.store(baseline).read_generation()
        actual = self.store(interrupted).read_generation()
        self.assert_nested_equal(self.load(actual / "shared.pth"), self.load(expected / "shared.pth"))
        for rank in range(2):
            self.assert_nested_equal(self.load(actual / f"rank-{rank}.pth"), self.load(expected / f"rank-{rank}.pth"))
            expected_trace = json.loads(Path(baseline, f"finish-trace-{rank}.json").read_text())
            actual_trace = []
            for mode in (*modes, "finish"):
                actual_trace.extend(json.loads(Path(interrupted, f"{mode}-trace-{rank}.json").read_text()))
            self.assertEqual(actual_trace, expected_trace)
        self.assertEqual(list(self.store(interrupted).generations.iterdir()), [actual])

    @unittest.skipUnless(test_ddp_session.GLOO_AVAILABLE, "requires Gloo")
    def test_exact_recovery_across_training_validation_and_selection(self):
        with tempfile.TemporaryDirectory() as baseline, tempfile.TemporaryDirectory() as interrupted:
            self.launch(baseline, "finish")
            self.launch(interrupted, "window")
            generation = self.store(interrupted).read_generation()
            local = self.load(generation / "rank-1.pth")
            self.assertEqual(local["accumulation"]["batches"], 1)
            self.assertTrue(any(grad is not None for grad in local["accumulation"]["gradients"]))
            self.assertNotEqual(local["buffers"]["scratch"].item(),
                                self.load(generation / "rank-0.pth")["buffers"]["scratch"].item())

            for mode, message in (("write-error", "injected rank-one checkpoint write failure"),
                                  ("lost-rank", None),
                                  ("incompatible", "Incompatible distributed checkpoint setting")):
                with self.subTest(failure=mode):
                    result = self.launch(interrupted, mode, fail=True)
                    if mode == "lost-rank":
                        self.assertTrue(Path(interrupted, "lost-rank-after-write").exists(), result.stderr)
                    else:
                        self.assertIn(message, result.stderr)
                    self.assertEqual(self.store(interrupted).read_generation(), generation)
            self.assertGreater(len(list(self.store(interrupted).generations.iterdir())), 1)

            stages = ("update", "validation", "exhausted", "selection", "best")
            for mode in stages:
                with self.subTest(stop=mode):
                    self.launch(interrupted, mode)
                    snapshot = self.store(interrupted).read_generation()
                    if mode == "exhausted":
                        self.assertEqual(self.load(snapshot / "shared.pth")["validation_round"], 2)
                        self.assertEqual(self.load(snapshot / "rank-1.pth")["validation"]["valid"]
                                         ["progress"]["iter_current_epoch"], 2)
            exported = next(Path(interrupted, "runs").iterdir()) / "network.pth"
            exported.unlink()
            self.launch(interrupted, "finish")
            self.assertTrue(exported.is_file())
            self.compare_trajectories(baseline, interrupted, ("window", *stages))

    @unittest.skipUnless(test_ddp_session.NCCL_TEST, "requires two CUDA GPUs, NCCL and TORCHBASE_TEST_NCCL=1")
    def test_two_gpu_fp16_recovery_inside_accumulation_window(self):
        with tempfile.TemporaryDirectory() as baseline, tempfile.TemporaryDirectory() as interrupted:
            self.launch(baseline, "finish", "cuda")
            self.launch(interrupted, "window", "cuda")
            generation = self.store(interrupted).read_generation()
            failure = self.launch(interrupted, "write-error", "cuda", fail=True)
            self.assertIn("injected rank-one checkpoint write failure", failure.stderr)
            self.assertEqual(self.store(interrupted).read_generation(), generation)
            lost = self.launch(interrupted, "lost-rank", "cuda", fail=True)
            self.assertTrue(Path(interrupted, "lost-rank-after-write").exists(), lost.stderr)
            self.assertEqual(self.store(interrupted).read_generation(), generation)
            self.launch(interrupted, "finish", "cuda")
            # Collective order can affect low floating-point bits on CUDA.
            expected = self.load(self.store(baseline).read_generation() / "shared.pth")
            actual = self.load(self.store(interrupted).read_generation() / "shared.pth")
            self.assertEqual(actual["optimizer_updates"], expected["optimizer_updates"])
            self.assertEqual(actual["grad_scaler"], expected["grad_scaler"])
            self.assertEqual(actual["best_model_epoch"], expected["best_model_epoch"])
            for name, tensor in actual["network"].items():
                torch.testing.assert_close(tensor, expected["network"][name], rtol=1e-5, atol=1e-6)
            for name, (loss, epoch) in actual["best_validation_loss_dict"].items():
                reference_loss, reference_epoch = expected["best_validation_loss_dict"][name]
                self.assertEqual(epoch, reference_epoch)
                self.assertAlmostEqual(loss, reference_loss, delta=1e-6)

    def test_manifest_publication_failure_keeps_previous_generation(self):
        def populate(generation):
            for name in ("shared.pth", "rank-0.pth", "rank-1.pth"):
                (generation / name).touch()

        with tempfile.TemporaryDirectory() as folder:
            store = DistributedCheckpointStore(folder, 2)
            with self.assertRaisesRegex(FileNotFoundError, "No committed distributed checkpoint"):
                store.read_generation()
            first = store.create_generation()
            populate(first)
            store.publish(first)
            second = store.create_generation()
            with self.assertRaisesRegex(FileNotFoundError, "incomplete distributed checkpoint"):
                store.publish(second)
            self.assertEqual(store.read_generation(), first)
            populate(second)
            with patch("torchbase.utils.checkpoint.atomic_torch_save", side_effect=OSError("pointer write failed")):
                with self.assertRaisesRegex(OSError, "pointer write failed"):
                    store.publish(second)
            self.assertEqual(store.read_generation(), first)
            with self.assertRaisesRegex(ValueError, "world_size"):
                DistributedCheckpointStore(folder, 3).read_generation()
            store.publish(second)
            self.assertEqual(store.read_generation(), second)
            self.assertFalse(first.exists())

    def test_invalid_manifest_and_single_process_resume_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            store = DistributedCheckpointStore(folder, 2)
            (Path(folder) / "rng_states.json").touch()
            atomic_torch_save({"format_version": True}, store.manifest)
            with self.assertRaisesRegex(ValueError, "manifest format"):
                store.read_generation()
            atomic_torch_save({"format_version": 1, "world_size": 2, "generation": "../outside"}, store.manifest)
            with self.assertRaisesRegex(ValueError, "generation name"):
                store.read_generation()
            with self.assertRaisesRegex(ValueError, "original torchrun world size"):
                TrainingBaseSession.check_source_states_dir_is_valid(folder)

    def test_invalid_rank_state_is_rejected_before_loading_weights(self):
        session = RecoverySession.__new__(RecoverySession)
        session._distributed = SimpleNamespace(rank=1)
        settings = {"world_size": 2}
        with tempfile.TemporaryDirectory() as folder, patch.object(session, "_checkpoint_resume_settings",
                                                                    return_value=settings):
            session._checkpoint_generation = Path(folder)
            atomic_torch_save({"rank": 0}, Path(folder, "rank-1.pth"))
            for shared, message in (
                ({"format_version": 0}, "Unsupported distributed shared checkpoint format"),
                ({"format_version": 1}, "resume settings are missing"),
                ({"format_version": 1, "resume_settings": settings}, "state for rank 1"),
            ):
                with self.subTest(shared=shared), patch.object(session, "_read_distributed_shared_state",
                                                               return_value=shared):
                    with self.assertRaisesRegex(ValueError, message):
                        session._load_distributed_checkpoint()

    def test_invalid_rank_buffers_are_rejected(self):
        session = RecoverySession.__new__(RecoverySession)
        session.network = torch.nn.Module()
        session.network.register_buffer("scratch", torch.zeros(1))
        for state, message in (({}, "buffers do not match"), ({"scratch": torch.zeros(2)}, "buffer 'scratch'")):
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, message):
                session._restore_rank_buffers(state)
