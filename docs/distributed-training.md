# Single-node distributed training design

Set `config["session"]["distributed"] = True` and `config["session"]["device_name"] = "cuda"` before constructing
your session in a script's main entry point. Run `torchrun --standalone --nnodes=1 --nproc-per-node=2 train.py`
on a node with two visible GPUs and a PyTorch build with NCCL. Set the device to `"cpu"` to use Gloo locally.
The launch must have at least two workers and a fixed local world size. Every worker uses the same configuration.

Torchbase owns the process group and closes it when training finishes or raises an error. A distributed session
supports a single training call. Unexpected rank failures are reported through `torchrun`, and collectives have a
60-second timeout. Increase the resources available to a lagging worker or check whether its batch hooks have
entered an unmatched collective if peers report a timeout.

Runs write the selected raw model weights to `network.pth`. Rank-zero batch metrics and performance charts
describe that worker. Epoch loss and batch-mean scalars combine all workers'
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

### Resuming a run

Relaunch the same script with `torchrun` on one node, use the original world size and device type, and pass the
original run directory tag when you construct the session:

```python
session = MyTrainingSession(config, runs_parent_dir="runs",
                            create_run_dir_afresh=False, source_run_dir_tag=run_tag)
session()
```

Keep the experiment code, dataset contents and order, device mapping, precision, dependencies, and run settings
the same. You can increase `num_epochs` or change `checkpoint_interval` and `performance_interval`. The checkpoint
checks settings and dataloader shapes. It cannot verify the contents of a rebuilt dataset or the behavior of a custom
hook. Distributed warm starts and changing the world size are unsupported.

During training, `checkpoint_interval` counts completed local mini-batches. During validation it counts batch
rounds across ranks. A worker that finishes early still participates in each save. Torchbase also saves before
training and at phase boundaries, including before and after the epoch scheduler and best-model decisions.

Each save stages one shared file and one file per worker under `states/distributed-checkpoints/`. The shared file
holds model, optimizer, scheduler, scaler, and best-model state. Each worker's file holds the dataloader positions,
RNG state, progress, metric state, buffers, and any gradients pending inside an accumulation window. Rank zero
updates `states/distributed-checkpoint.pth` atomically once every required file has been written. An interrupted
write leaves the old manifest in place. The next successful save removes superseded and incomplete generations.
When resuming, Torchbase can rebuild a missing `network.pth` export from the checkpoint.

Use a run directory visible to every worker on a filesystem that supports atomic replacement, and run one
launcher at a time against that directory. Work after the most recent committed checkpoint is repeated. TensorBoard
may retain events from repeated work. Per-rank random transforms running in the main process recover with the
rank RNG. Transforms running in dataloader workers need compatible state hooks if they depend on mutable or
random state beyond what TorchData tracks. Numerical results can vary across hardware, PyTorch versions, or
CUDA collective implementations. [TorchData loader state](https://meta-pytorch.org/data/beta/torchdata.stateful_dataloader.html)

## Verification

`python -m unittest tests.test_ddp_session` runs the actual session with two Gloo workers and compares model
updates and validation to a deterministic single-process reference. It uses `torchrun` on Linux and a file-based
rendezvous on macOS CI. It also exercises a rank-local NaN and CPU gradient scaling with an overflow on one rank.
To run the same reference comparison with NCCL and native FP16 on a two-GPU node, use a CUDA-enabled Python
environment and run:

```sh
TORCHBASE_TEST_NCCL=1 python -m unittest tests.test_ddp_session.DistributedSessionTests.test_two_gpu_nccl_fp16_matches_reference
```

The restart suite compares uninterrupted and relaunched sessions across training, uneven validation, and
model selection. It also exercises an interrupted publication and a process lost after its rank write.

```sh
python -m unittest tests.test_distributed_recovery
TORCHBASE_TEST_NCCL=1 python -m unittest tests.test_distributed_recovery.DistributedRecoveryTests.test_two_gpu_fp16_recovery_inside_accumulation_window
```

The FP16 training comparison and mid-accumulation restart both passed on Baobab with two GeForce RTX 2080 Ti
GPUs, PyTorch 2.9.0+cu128, CUDA 12.8, and NCCL 2.27.5. The end-to-end example and hardware failure-injection
verification are tracked in [#56](https://github.com/sssohrab/torchbase/issues/56).

`python -m unittest tests.test_distributed_prototype` launches two local Gloo workers. It checks that each rank can resume a stateful loader with the correct tail batch, restore RNG and pending gradients, and match a single-process update over the combined samples. It also checks a global F1 calculation over uneven validation partitions using the existing torchbase metric state. The test reconstructs models and loaders within each worker. Process restarts and failed multi-file saves are covered by the #55 implementation plan.

On UniGe Slurm, request one node with two CUDA GPUs in the same allocation. Run one `torchrun` launcher on that node with two workers, so each worker can bind to its own allocated device. Use the same locked environment for the uninterrupted and resumed runs. Verify uneven validation, clipping, accumulation, scheduling and supported mixed precision, then inject an interruption within a window, restart the launcher and compare the result with the uninterrupted run. Test a rank failure and a failed checkpoint write before marking #56 complete. Record the node's GPU model, PyTorch and CUDA versions, commands and outcomes.
