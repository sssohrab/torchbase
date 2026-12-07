# Single-node distributed training design

Set `config["session"]["distributed"] = True` and `config["session"]["device_name"] = "cuda"` before constructing
your session in a script's main entry point. Run `torchrun --standalone --nnodes=1 --nproc-per-node=2 train.py`
on a node with two visible GPUs and a PyTorch build with NCCL. Set the device to `"cpu"` to use Gloo locally.
The launch must have at least two workers and a fixed local world size. Every worker uses the same configuration.

Torchbase owns the process group and closes it when training finishes or raises an error. A distributed session
supports a single training call. Unexpected rank failures are reported through `torchrun`, and collectives have a
60-second timeout. Increase the resources available to a lagging worker or check whether its batch hooks have
entered an unmatched collective if peers report a timeout.

Fresh runs write the selected raw model weights to `network.pth`. Training checkpoints, exact resume, and warm
starts for distributed sessions are tracked in [#55](https://github.com/sssohrab/torchbase/issues/55). Rank-zero
batch metrics and performance charts describe that worker. Epoch loss and batch-mean scalars combine all workers'
sample-weighted results. Epoch metrics such as binary F1 are computed from combined counts.

Custom whole-epoch metrics must implement `EpochMetric.merge_state(state)` to combine another worker's compact
CPU state with their own. The state returned by `state_dict()` must support an empty accumulator, and merging
must produce the same state as accumulating the underlying samples together. Torchbase calls `reset()`, merges
every worker's state exactly once, then computes the metric. Metrics without this contract are rejected at setup.

Use native PyTorch `DistributedDataParallel` (DDP) with `torchrun`, one process per GPU and a fixed process count. Use NCCL on CUDA and Gloo for portable two-process tests. PyTorch owns gradient communication. Torchbase owns the training loop, data partitions, metrics and checkpoint commits. `StatefulDataLoader` already saves worker state within each process, so torchbase can save one loader state per rank. [PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [TorchData loader state](https://meta-pytorch.org/data/beta/torchdata.stateful_dataloader.html)

Accelerate can wrap models, optimizers, schedulers and stateful loaders and provides its own checkpoint lifecycle. Even with that integration, torchbase would still need to coordinate training and validation progress, per-rank snapshots and best-model selection. Native DDP keeps those responsibilities in one place and avoids a second training-state API. [Accelerate migration guide](https://huggingface.co/docs/accelerate/en/basic_tutorials/migration)

## Launch and training

- Make DDP opt-in through a session setting. Read rank, local rank and process count from `torchrun`. Set the local CUDA device before initializing CUDA state, and validate the requested device and topology. On a distributed launch, fail clearly if the session has not enabled DDP. Ordinary single-process sessions keep their existing entry point.
- Rank zero creates the run directory, writes configuration, owns TensorBoard and exports inference weights. Other ranks reuse the run directory. Build matching datasets and splits on every rank from shared initialization state, then give each rank its own RNG and loader generators for training.
- Keep model construction and optimizer setup on the raw module. During training, route the existing `self.network(...)` call in `forward_pass` through DDP and restore the raw module afterwards. Use raw module names for model checkpoints and inference exports. Hooks that cache the unwrapped training callable or run their own distributed collectives require an explicit integration.
- Interpret mini-batch size as per rank. Use a deterministic, epoch-seeded `DistributedSampler` with `drop_last=True` at the sampler to trim extra training samples that cannot be divided evenly among ranks. Keep the loader's final smaller batch, so all ranks take the same number of steps. Report how many samples were trimmed. Start with indexable datasets and equal per-rank batch counts.
- For a mean-per-sample loss, backpropagate the local sum. In the first implementation, let DDP average gradients on every mini-batch. At an update, multiply the accumulated gradients by the process count divided by the number of samples in the global window. Apply the same rule to partial windows. When scaling is enabled, keep its scale fixed inside the window, unscale before clipping, and keep overflow and skipped-update decisions consistent across ranks. Advance update-based schedulers only on successful updates. Consider `no_sync` after the baseline passes recovery tests.

## Validation and recovery

- Assign validation indices by rank without padding. Synchronize model buffers from rank zero when starting a validation dataset, then evaluate the raw module so a rank with fewer batches can finish its local forwards safely. A mid-dataset resume restores the saved buffers and skips the initial broadcast. Ranks with no batch left still participate in checkpoint coordination and record that their loader is exhausted. Keep per-dataset progress and make every rank use the same global result for scheduling and best-model selection.
- For loss and existing batch averages, reduce sample-weighted sums and counts. For whole-epoch binary metrics, sum the confusion counts and compute the score once from the combined state. A custom whole-epoch metric needs an explicit merge operation over its state. Reject metrics without a supported merge rule when configured for distributed execution.
- Save replicated model, optimizer, scheduler and scaler state once. Save rank-local loader positions, RNG, progress, metric accumulators, mutable buffers and any pending gradients and sample counts at the same completed mini-batch boundary. Write into a new checkpoint generation and publish it atomically only after all rank files are complete. Keep the last complete generation available after a failed save or a lost rank. Version the format with #66 and check process count and compatible settings before resuming.
- Use finite process-group timeouts and allow launcher failures to stop the peer processes. Coordinate numerical checks that can safely reach a collective boundary. Start with a clear error for distributed fixed-batch diagnostics and individual-batch failure replay. Record the failing rank and phase in errors.

## Verification

`python -m unittest tests.test_ddp_session` runs the actual session with two Gloo workers and compares model
updates and validation to a deterministic single-process reference. It uses `torchrun` on Linux and a file-based
rendezvous on macOS CI. It also exercises a rank-local NaN and CPU gradient scaling with an overflow on one rank.
To run the same reference comparison with NCCL and native FP16 on a two-GPU node, use a CUDA-enabled Python
environment and run:

```sh
TORCHBASE_TEST_NCCL=1 python -m unittest tests.test_ddp_session.DistributedSessionTests.test_two_gpu_nccl_fp16_matches_reference
```

The NCCL verification is pending. Recovery verification on two GPUs is tracked in
[#56](https://github.com/sssohrab/torchbase/issues/56).

`python -m unittest tests.test_distributed_prototype` launches two local Gloo workers. It checks that each rank can resume a stateful loader with the correct tail batch, restore RNG and pending gradients, and match a single-process update over the combined samples. It also checks a global F1 calculation over uneven validation partitions using the existing torchbase metric state. The test reconstructs models and loaders within each worker. Process restarts and failed multi-file saves are covered by the #55 implementation plan.

On UniGe Slurm, request one node with two CUDA GPUs in the same allocation. Run one `torchrun` launcher on that node with two workers, so each worker can bind to its own allocated device. Use the same locked environment for the uninterrupted and resumed runs. Verify uneven validation, clipping, accumulation, scheduling and supported mixed precision, then inject an interruption within a window, restart the launcher and compare the result with the uninterrupted run. Test a rank failure and a failed checkpoint write before marking #56 complete. Record the node's GPU model, PyTorch and CUDA versions, commands and outcomes.
