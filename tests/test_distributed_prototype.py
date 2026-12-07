"""A two-rank CPU test of the decisions in docs/distributed-training.md."""

from copy import deepcopy
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from torchbase.utils.metrics_instances import BinaryClassificationMetrics
from torchbase.utils.session import RandomnessGeneratorStates


def check_training_restart(rank, world_size):
    dataset = torch.arange(13, dtype=torch.float64).view(-1, 1) / 13

    def loader():
        sampler = DistributedSampler(dataset, shuffle=True, seed=21, drop_last=True)
        sampler.set_epoch(2)
        return StatefulDataLoader(dataset, batch_size=4, sampler=sampler, num_workers=0,
                                  generator=torch.Generator().manual_seed(31 + rank))

    def model():
        layer = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.fill_(0.5)
        return DistributedDataParallel(layer)

    def backward(network, batch):
        inputs = batch + torch.rand_like(batch)
        network(inputs).square().sum().backward()
        return inputs

    network = model()
    torch.manual_seed(41 + rank)
    batches = loader()
    iterator = iter(batches)
    first = backward(network, next(iterator))
    saved_loader = deepcopy(batches.state_dict())
    saved_parameters = deepcopy(network.module.state_dict())
    pending_gradient = network.module.weight.grad.clone()
    saved_rng = RandomnessGeneratorStates()

    original_tail = next(iterator)
    second = backward(network, original_tail)
    global_samples = torch.tensor(first.shape[0] + second.shape[0], dtype=torch.long)
    dist.all_reduce(global_samples)

    def finish(network):
        network.module.weight.grad.mul_(world_size / global_samples.item())
        torch.optim.SGD(network.parameters(), lr=0.1).step()

    finish(network)
    resumed = model()
    resumed.module.load_state_dict(saved_parameters)
    resumed.module.weight.grad = pending_gradient
    restored_loader = loader()
    restored_loader.load_state_dict(saved_loader)
    restored_iterator = iter(restored_loader)
    saved_rng.apply()
    restored_tail = next(restored_iterator)
    torch.testing.assert_close(restored_tail, original_tail, rtol=0, atol=0)
    torch.testing.assert_close(backward(resumed, restored_tail), second, rtol=0, atol=0)
    assert next(restored_iterator, None) is None
    finish(resumed)
    torch.testing.assert_close(resumed.module.weight, network.module.weight, rtol=0, atol=0)

    # Compare against one update over the actual samples seen by both ranks.
    local_inputs = torch.cat((first, second))
    all_inputs = [torch.empty_like(local_inputs) for _ in range(world_size)]
    dist.all_gather(all_inputs, local_inputs)
    reference = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    reference.load_state_dict(saved_parameters)
    reference(torch.cat(all_inputs)).square().mean().backward()
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    torch.testing.assert_close(resumed.module.weight, reference.weight, rtol=1e-12, atol=1e-12)


def check_uneven_validation(rank, world_size):
    truth = torch.tensor([0, 0, 1, 1, 1])
    scores = torch.tensor([0.1, 0.9, 0.9, 0.1, 0.9])
    factory = BinaryClassificationMetrics()
    local = factory.get_epoch_metric("f1_score_macro")
    local.update(binary_ground_truth=truth[rank::world_size], prediction_probabilities=scores[rank::world_size])
    counts = torch.tensor(local.state_dict()["counts"], dtype=torch.long)
    dist.all_reduce(counts)
    assert counts.sum().item() == len(truth)
    local.load_state_dict({**local.state_dict(), "counts": counts.tolist()})

    reference = factory.get_epoch_metric("f1_score_macro")
    reference.update(binary_ground_truth=truth, prediction_probabilities=scores)
    assert local.compute() == reference.compute()


class DistributedPrototypeTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "PyTorch Gloo unavailable")
    def test_two_process_loader_recovery_and_validation(self):
        result = subprocess.run(
            [sys.executable, "-c", "from tests.test_distributed_prototype import run_workers; run_workers()"],
            env={**os.environ, "OMP_NUM_THREADS": "1", "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo"},
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        check_training_restart(dist.get_rank(), dist.get_world_size())
        check_uneven_validation(dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()


def run_workers():
    # A temporary file and loopback avoid runner-specific hostname resolution.
    with tempfile.TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "gloo-store").as_uri()
        torch.multiprocessing.spawn(worker, args=(rendezvous,), nprocs=2)
