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

The [image reconstruction example](../examples/README.md#run-on-two-gpus) has commands for one GPU, two
local CPU workers, and two GPUs. Its focused CPU tests exercise setup, the loss, metrics, and one optimizer
step. The longer tests run two Gloo workers and check the example's launch and resume commands. They also
compare a deterministic training run with a single-process reference and exercise a rank-local NaN, skipped
updates, and checkpoint recovery. Linux tests use `torchrun`; macOS CI uses a file-based Gloo rendezvous.

```sh
uv run --locked python -m unittest examples.tests.test_image_reconstruction
uv run --locked python -m unittest tests.test_examples tests.test_ddp_session tests.test_distributed_recovery
```

### Two-GPU verification on Slurm

Request one node, one Slurm task, and two CUDA GPUs. The one task runs the Python
test suite, which launches both workers through `torchrun`. On UniGe Baobab,
use the `shared-gpu` partition or a GPU partition available to your account.
From the repository root on the allocated node, use an environment with matching
CUDA-enabled PyTorch and torchvision:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHBASE_TEST_NCCL=1
python -m unittest -v \
  tests.test_ddp_session.DistributedSessionTests.test_two_gpu_nccl_fp16_matches_reference \
  tests.test_distributed_recovery.DistributedRecoveryTests.test_two_gpu_fp16_recovery_inside_accumulation_window \
  tests.test_examples.DistributedImageExampleTest.test_cuda_example_starts_and_resumes_with_two_workers
```

The training comparison allows an absolute error of `1e-4` against the FP32 reference to account for FP16
rounding and collective order. The same-environment FP16 restart comparison uses `rtol=1e-5` and
`atol=1e-6` for the model, `1e-6` absolute tolerance for validation loss, and exact agreement for update
counts, scaler state, and best-model epochs. It forces a write error on rank one and then an exit after
rank one's file is written. Both failed launches must leave the same generation committed before the
final restart. The example test launches the documented CLI options, resumes the same directory, and
checks update counts and per-rank validation progress.

Check that all three tests report success. If they skip or fail at device discovery, verify that the
job sees two GPUs and that the Python environment provides CUDA and NCCL. For a failed rank, check the
first worker error in the launcher log. Wait for the Slurm job to finish before resuming against the
same run directory. The tests use temporary run directories. Keep the Slurm log for the hardware
and software versions and the result. Ordinary CI continues to run without GPUs.

The Baobab verification used two GeForce RTX 2080 Ti GPUs on one node, NVIDIA driver 620.70.10,
PyTorch 2.9.0+cu128, torchvision 0.24.0+cu128, CUDA 12.8, and NCCL 2.27.5. The job and result
are recorded in the pull request linked from [#56](https://github.com/sssohrab/torchbase/issues/56).
