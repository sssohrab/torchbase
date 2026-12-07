# Single-node distributed training

Enable DDP before creating the session:

```python
config["session"].update(distributed=True, device_name="cuda")
```

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=2 train.py
```

Use one worker per visible GPU and a PyTorch build with CUDA and NCCL. For local CPU testing, set
`device_name="cpu"` to use Gloo. All workers use the same configuration. See the
[image reconstruction example](../examples/README.md#run-on-two-gpus) for runnable commands.

## Training and validation

Use the default dataloaders and call `self.network(...)` once in `forward_pass`. Mini-batch size is
per worker. The training sampler trims up to one fewer sample than the worker count each epoch so
that every worker takes the same number of steps. Validation uses every sample once, even when
workers have different numbers of batches.

PyTorch DDP synchronizes gradients. Torchbase normalizes accumulated gradients by the global
sample count, clips after unscaling, and advances update-based schedulers after successful updates.
Rank zero owns the run directory, TensorBoard, and the selected weights in `network.pth`. Batch
metrics describe rank zero's batches. Epoch loss and batch means are sample-weighted across ranks.

Whole-epoch metrics combine state before scoring. For example, binary F1 combines confusion
counts. Custom metrics must implement `EpochMetric.merge_state(state)` to merge the compact CPU
state returned by another rank's `state_dict()`.

## Resume a run

Use the original worker count, run tag, device mapping, and precision:

```python
session = MyTrainingSession(config, runs_parent_dir="runs",
                            create_run_dir_afresh=False, source_run_dir_tag=run_tag)
session()
```

Keep the code, dependencies, and dataset contents and order the same. You can increase
`num_epochs` or change `checkpoint_interval` and `performance_interval`. Distributed warm starts
and world-size changes are unsupported.

Checkpoints count local mini-batches during training and batch rounds during validation. Rank
zero publishes `states/distributed-checkpoint.pth` after all workers finish writing their files
under `states/distributed-checkpoints/`. If a write or worker fails, the previous checkpoint
remains recoverable. Keep the whole run directory on a filesystem visible to all workers that
supports atomic replacement. Wait for the previous launcher to exit before resuming.
Torchbase removes superseded and incomplete generations after a successful save.

Work after the last commit is repeated, and TensorBoard can retain events from that work.
Checkpoint recovery preserves per-rank RNG; custom random transforms in dataloader workers
may need their own state hooks. Numerical results can vary across environments.
[TorchData loader state](https://meta-pytorch.org/data/beta/torchdata.stateful_dataloader.html)

## Verification

The CPU tests cover global validation, checkpoint recovery, and the example's launch and resume
commands:

```sh
uv run --locked python -m unittest tests.test_examples tests.test_ddp_session tests.test_distributed_recovery
```

On a node with two visible CUDA GPUs, use one launcher process in an environment with CUDA-enabled
PyTorch and matching torchvision. Run the opt-in FP16 checks from the repository root:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHBASE_TEST_NCCL=1 python -m unittest -v \
  tests.test_ddp_session.DistributedSessionTests.test_two_gpu_nccl_fp16_matches_reference \
  tests.test_distributed_recovery.DistributedRecoveryTests.test_two_gpu_fp16_recovery_inside_accumulation_window \
  tests.test_examples.DistributedImageExampleTest.test_cuda_example_starts_and_resumes_with_two_workers
```

The tests compare FP16 training with a single-process reference, inject a failed checkpoint write
and worker exit, then verify recovery. They also start and resume the example. The reference uses
an absolute tolerance of `1e-4` for FP16 rounding. The restart check uses `rtol=1e-5` and
`atol=1e-6` for weights and requires exact update counts and scaler state.

If the launcher reports a failure or timeout, look for the first worker error and check that
all workers launched, the expected GPUs are visible, and the run directory is accessible.
