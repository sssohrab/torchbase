# Changelog

## 0.4.0 - 2026-12-08

- Require Python 3.11 or newer. Python 3.10 has reached end of life. Refresh the locked dependencies,
  including Pillow, aiohttp, filelock, and urllib3, to pick up security fixes.
- Add opt-in NVIDIA GPU utilization samples and short PyTorch training traces.
- Extend the image reconstruction example to demonstrate starting and resuming a distributed run.
- Add opt-in single-node DDP training, global validation, and rank-zero model export.
- Resume a distributed run from a committed checkpoint with all ranks' loader, RNG, and accumulation state.
- Add opt-in TensorBoard reporting for training throughput, timing breakdowns, and CUDA memory.
- Add opt-in CUDA FP16 and BF16 autocast, with checkpointed FP16 scaling and overflow-aware optimizer updates.
- Version training checkpoints, validate resume settings, and preserve recovery from unversioned `v0.3.0` checkpoints.

## 0.3.0 - 2026-12-03

- Add optional global L2 gradient-norm clipping before optimizer updates and log the pre-clipping norm to TensorBoard.
- Add checkpointed PyTorch learning-rate schedulers with per-update or per-epoch stepping, explicit validation monitoring,
  and TensorBoard learning rates for each optimizer parameter group.
- Add sample-weighted gradient accumulation, including partial end-of-epoch updates and checkpoint recovery inside a window.
- Add opt-in numerical checks, autograd anomaly detection, strict determinism, and isolated smoke and fixed-batch runs.
- Add opt-in capture and replay of a failed training mini-batch from its pre-forward state.
- Update locked `certifi` and use Pillow 13 on Python 3.11 and newer. The Python 3.10 lock resolves Pillow 12.3.
- Existing `0.2.0` runs can resume with the new training controls disabled. Start a new run from the old weights to
  add a scheduler or change the accumulation window.

## 0.2.0 - 2026-09-14

- Demonstrate testing the experimental setup with a user-facing `unittest` suite
  for the image-reconstruction example, and include it in normal CI discovery.
- Add a runnable version of the README's image-reconstruction example, with a
  start/resume interface and a walkthrough of validation, metrics and recovery.
  Test interrupted runs against uninterrupted training using the actual example.
- Preserve every sample when splitting with fractional portions, including aligned
  dictionary columns and trailing zero-sized splits.
- Pass extra keyword arguments to losses, batch metrics and epoch accumulators
  that accept `**kwargs`. Keep explicit-argument filtering and keyword mappings.
- Reserve the metric name `loss` for the session loss, and report unknown metrics
  with the name of their metrics class.
- Keep custom binary scoring or preprocessing as batch statistics unless a matching
  epoch accumulator is supplied; unchanged inherited metrics retain built-in accumulators.
- Separate sample-weighted batch metric averages (`batch_means` in TensorBoard)
  from whole-epoch metrics (`epochs`). Keep iteration values and `loss/epochs`
  unchanged; loss aggregation assumes mean-reduced batch losses. Custom layouts
  using the old metric `epochs` tags need updating.
- Write aggregate summaries once at epoch completion, including when recovering
  a checkpoint saved after the last batch but before its summary was written.
- Compute exact binary micro/macro precision, recall and F1 from bounded confusion
  counts. Keep AUC, reconstruction, segmentation and other stateless metrics as
  explicitly labeled batch statistics, without retaining predictions.
- Add the optional `EpochMetric` interface for custom accumulators, with independent
  state and reset behavior for training and each validation dataset. Preserve this
  state during mid-epoch recovery. `ValuesLogger.epoch_values` holds exact scores;
  `average_of_epoch` and `average_overall` remain averages of batch scores.
- Test uneven batches against whole-dataset references, dataset isolation, resets
  and interrupted checkpoint saves.
- Preserve unmapped metric arguments and defaults when applying partial keyword
  mappings. Handle each metric's signature separately and reject conflicting
  mappings or duplicate inputs. Test both training and validation invocation.
- Copy configuration settings without modifying the caller's dictionary or sharing
  nested values. Reject unknown top-level and session fields instead of dropping
  them when saving; retain custom settings in the supported sections.
- Name missing or invalid configuration fields, and reject values that cannot be
  saved reliably as JSON before creating a run directory. Test saved configurations
  when starting and recovering experiments; tuples still load from JSON as lists.
- Require nonempty validation datasets with matching tuple lengths and unique
  names. Reject invalid validation setups before dataloader initialization.
- Make `TypedDictIterable` reject one-shot and unsized inputs without consuming
  them; accepted collections are preserved. Splitting still supports generators,
  and an empty dictionary now produces empty splits rather than raising `KeyError`.
- Recover the training and validation progress counters and logged values when
  continuing an existing experiment, instead of resetting them. Starting a new
  experiment from existing weights still leaves these values and the optimizer fresh.
- Keep separate randomness states for reconstructing the experimental setup and
  continuing training. Add CPU tests comparing uninterrupted and recovered runs.
- Use TorchData's `StatefulDataLoader` and save all recovery states every
  `checkpoint_interval` completed iterations (default 100), as well as at phase
  boundaries. Resume inside training or validation without repeating completed
  batches or resetting the current epoch's accumulated metrics. Require
  `torchdata>=0.11` and `torch>=2.6`.
- Atomically replace the latest checkpoint so a failed save leaves the previous
  recovery point intact, including an initial save before the first epoch.
- Save updated best-validation losses and their epochs alongside the latest
  training state. Keep the selected model's weights and epoch separately within
  the checkpoint, and restore its inference export on recovery if needed.
- Test interrupted runs, last-batch and phase boundaries, loader randomness,
  worker prefetching, and failed saves against uninterrupted training.
- Use one unversioned checkpoint structure in v0.2.x, with no backward compatibility
  or migration support. Remove the separate-file saving methods and reject missing
  or inconsistent recovery state. Keep interrupted run directories and document
  the recovery assumptions.

## 0.1.4 - 2026-09-09

- Adopt standard project metadata and uv for development, with a committed
  dependency lock. Retain `poetry-core` for builds.
- Consolidate CI with conservative Ruff checks, Python 3.10–3.14 Linux tests,
  a macOS job, a current-dependency job, and tests against the built wheel.
- Validate distribution contents and release tags before publishing.
- Make the invalid-probability test deterministic to prevent intermittent failures.
- Publish tested artifacts through TestPyPI and PyPI Trusted Publishing, with
  production approval controlled by the GitHub environment.
- Document contributor commands and the recurring release process.

Training code, public imports, runtime dependency requirements, and checkpoint
behavior are unchanged.
