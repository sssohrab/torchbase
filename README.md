# `torchbase`

A minimalist base for ML projects in PyTorch


![Coverage](https://codecov.io/gh/sssohrab/torchbase/branch/main/graph/badge.svg)
![PyPI](https://img.shields.io/pypi/v/torchbase.svg)

## Installation

Torchbase requires Python 3.11 or newer. Install it in the environment you use for your ML project.

```shell
pip install torchbase
```

## How it works

`torchbase` is built around the `TrainingBaseSession` class. Import it with:

```python
from torchbase import TrainingBaseSession
```

This is an abstract class, meaning that you should subclass it and implement some of its methods yourself. In
particular, you should implement how you would like to shape your training and validation databases, what network you
want to train, how a forward pass of a mini-batch of the data to the network looks like, what the loss function is and
which arguments it requires and whether or not you would like to log certain values with certain metrics.

This may look something like:

The example reconstructs binary images and uses `torchvision` for augmentation (`pip install torchvision`).
See [the runnable version and its walkthrough](https://github.com/sssohrab/torchbase/blob/main/examples/README.md)
for starting, inspecting and recovering a run.

```python
from torchbase import TrainingBaseSession
from torchbase.utils import ValidationDatasetsDict, BaseMetricsClass, split_iterables

from torchbase.utils.metrics_instances import BinaryClassificationMetrics, ImageReconstructionMetrics

import torch
from datasets import Dataset

from typing import Tuple, Dict, Any, List


class MyTrainingSession(TrainingBaseSession):
    def init_datasets(self) -> Tuple[Dataset, ValidationDatasetsDict]:
        """
        Here you define and return your training dataset, as well as validation datasets. 
        They all should be instances of the Huggingface's dataset library, i.e., `datasets.Dataset` objects.
        
        The validation datasets should be wrapped around a `torchbase.utils.ValidationDatasetsDict` object. This forces
        you to do some extra work, but having multiple validation datasets can be very useful, e.g., to monitor 
        the effect of data augmentation. 
        Provide at least one nonempty validation dataset, with equally sized tuples of datasets, demo flags and
        unique names; invalid combinations are rejected before dataloaders are created.
        
        You can mark some of the validation datasets as "only for demo". In this case they will not be used for 
        the actual validation process but only logged. This can be useful, e.g., if you are curious how your network
        behaves on external datasets, or the test dataset that you are not allowed to touch, or even the training 
        dataset itself that you would want to monitor and compare under the exact conditions as the validation set 
        (i.e., when a training epoch has finished).
        
        Note that you can have access to a config file to set some parameters outside of this code block if you need. 
        This is explained right after this code block.
        """

        def augment(image):
            from torchvision.transforms import RandomRotation
            return RandomRotation(degrees=(-10, 10))(image)

        data_train, data_valid = split_iterables([torch.rand((self.config_network["num_ch"],
                                                             *self.config_data["image_size"])).round()
                                                 for _ in range(20)],
                                                 portions=tuple(self.config_data["split_portions"]),
                                                 shuffle=True)

        dataset_train = Dataset.from_dict({"image": data_train}).with_format("torch").map(
            lambda x: {"image": augment(x["image"])})
        dataset_valid = Dataset.from_dict({"image": data_valid}).with_format("torch")
        dataset_valid_aug = Dataset.from_dict({"image": data_valid}).with_format("torch").map(
            lambda x: {"image": augment(x["image"])})

        return dataset_train, ValidationDatasetsDict(datasets=(
            dataset_train, dataset_valid, dataset_valid_aug), only_for_demo=(True, False, False),
            names=("train", "valid", "valid-aug"))

    def init_network(self) -> torch.nn.Module:
        class MyFavoriteNetwork(torch.nn.Module):
            def __init__(self, num_ch, num_layers):
                super().__init__()
                layers = []
                for i in range(num_layers):
                    layers.append(torch.nn.Conv2d(num_ch, num_ch, 3, padding=1))
                    if i < num_layers - 1:
                        layers.append(torch.nn.ReLU())

                self.layers = torch.nn.Sequential(*layers)

            def forward(self, x):
                return self.layers(x)

        return MyFavoriteNetwork(self.config_network["num_ch"], self.config_network["num_layers"])

    def forward_pass(self, mini_batch: Dict[str, Any | torch.Tensor]) -> Dict[str, Any | torch.Tensor]:
        """
        Here you specify a forward pass of the data to the network, however you like to prepare or pass it, and from
        the network output(s) before being consumed by the loss function and the optional loggable metrics. 
        
        The mini_batch, expected to be a dictionary, is created by the `torch.utils.data.Dataloader` object that the 
        `TrainingBaseSession` internally creates for the train and validation datasets. For this, you may need to 
        re-implement the `self.dataloader_collate_function(batch: List[Any]) -> Dict[str, List[Any] | torch.Tensor]`
        of the class, if the default behavior is not appropriate for you.
        
        Importantly, the `forward_pass` function should return a dictionary with keys that the loss function and
        metrics understand.
        """
        input_image = mini_batch["image"].to(self.device)
        target_image = mini_batch["image"].to(self.device)

        output_image = self.network(input_image)

        return {"output": output_image, "target": target_image,
                "gt_for_metrics": target_image, "predictions_for_metrics": output_image.sigmoid()}

    def loss_function(self, *, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        The loss function only receives keyword-based arguments. This should be a subset of what the above 
        `self.forward_pass` method returns with the keys matching exactly.
        """
        criterion = torch.nn.BCEWithLogitsLoss()

        return criterion(output, target)

    def init_metrics(self) -> List[BaseMetricsClass] | None:
        """
        Other than the loss function that is always logged, you may sometimes need to log other parameters or
        some metrics based on them. This function should return a list of subclasses of the `utils.BaseMetricsCLass`, which
        is a way to encapsulate similar metrics together in a unified way. Several subclasses of this class are implemented 
        for common tasks such as binary classification or image segmentation. You can create your own metrics by 
        subclassing the `BaseMetricsClass` as a wrapper around concrete metric implementations such as `sklearn.metrics`.
        
        Similarly to the `loss_function` above, this function receives all its inputs from the key-value pairs of the 
        `forward_pass`. The `keyword_maps` argument of the `BaseMetricsClass` can translate the keywords between the two,
        in case they are different. You only need to map the names that differ; other arguments and their defaults
        are kept. Ambiguous mappings are rejected.
        
        While you specify the subclasses of `BaseMetricsClass` in this function, which are essentially groups of similar 
        metrics around one particular task, which metrics from every family to log for any particular experiment run is
        specified under the `metrics` field of the config dictionary, as is shown in the example of the next code block.
        So the metrics in the config will specify a task, and a list of concrete metrics that are already implemented 
        for each. 
        """
        metrics_class_binary_classification = BinaryClassificationMetrics(keyword_maps={
            "gt_for_metrics": "binary_ground_truth",
            "predictions_for_metrics": "prediction_probabilities"})

        metrics_class_image_reconstruction = ImageReconstructionMetrics(keyword_maps={
            "gt_for_metrics": "target_image",
            "predictions_for_metrics": "output_image"
        })

        metrics_classes_list = [metrics_class_binary_classification, metrics_class_image_reconstruction]
        return metrics_classes_list
```

Before instantiating this class and creating the session, you will need to set up a configuration dictionary that could
look like this:

```python
config = {
    "session": {
        "device_name": "cpu",
        "num_epochs": 10,
        "mini_batch_size": 6,
        "learning_rate": 0.01
    },
    "data": {
        "image_size": (32, 32),
        "split_portions": (0.8, 0.2)
    },
    "metrics": {
        "BinaryClassificationMetrics": [
            "precision_micro", "f1_score_micro"
        ],
        "ImageReconstructionMetrics": [
            "psnr"
        ]
    },
    "network": {
        "architecture": "MyFavoriteNetwork",
        "num_ch": 2,
        "num_layers": 3
    }
}
```

- The `"session"` field configures general attributes of the training session. All subfields in the above example are
  necessary, and some others exist with default values.
- The `"data"` field does not have any necessary subfield, but you may specify any configuration that
  the `self.init_datasets()` method would need to access, e.g., the dataset splitting portions, data augmentation
  hyperparameters or any other setting that your datasets may require.
- The `"metrics"` field has no necessary subfield and can be left empty. It can be used to specify configurations
  related to anything you want to log other than the loss function and any metrics related to them.
  The `self.init_metrics()` method has access to this field.
- The `"network"` field has only the `"architecture"` subfield as necessary, where you should just specify the name of
  your network. Here you can specify any hyperparameter your network instantiation would need.

The session keeps its own copy of these settings without changing your dictionary. Unknown top-level or `"session"`
fields are rejected; custom settings belong in the other sections or in `"loss_function_params"`.
Use JSON-compatible values and string dictionary keys. Tuples are also accepted, but load from JSON as lists.

Why do we need this separate config dictionary while we can have it all implemented within the abstract methods of the
class? The idea is that the part of the implementation that is less likely to change very frequently will go to the
methods implementations as python code. You would want to version-control this part using `git` as the main components
of your experimental setup. On the other hand, whatever you want to fiddle with frequently at every experiment should go
to the config dictionary. You don't want to git-commit every time you change the learning rate or add more layers to
your network. Yet you want every single experiment to be exactly reproducible. Therefore, the config dictionary
corresponding to every experiment is saved as a `json` file and could be accessed and inspected later if needed.

Having implemented the abstract methods of session class and once the config dictionary is set up, you are ready to
initialize your training session as:

```python
session = MyTrainingSession(config)
```

This will create a time-tagged directory where the artefacts of the experiment like the config file, the randomness
seeds, the network weights, the intermediate logging variables or the tensorboard-formatted loggable parameters are
saved.

To actually launch the training process itself, you will simply call your session object as:

```python
session()
```

This will run all the training and validation loops following the standard deep learning practice and accordingly to
your specified setup, and will keep saving the network with the lowest validation loss it would have seen during the
execution of the training epochs.

```shell
tensorboard --logdir="path/to/some/parent/dir/of/my/experiments"
```

Other than some reports generated at the standard output, running a tensorboard service as above referring to the parent
directory of your experiment runs will launch the web-service from where you could track your experiments, check the
logged parameters, judge whether you are going over- or under-fit, or decide the best set of hyperparameters across
experiments.

Iteration metrics describe each mini-batch. At epoch completion, their sample-weighted averages are logged under
`batch_means`, not as whole-dataset scores. Binary precision, recall and F1 also have `epochs` scores computed from four accumulated
confusion counts, independently for training and each validation dataset. Other metrics, including AUC and PSNR,
remain batch statistics; no predictions are buffered. `loss/epochs` remains the sample-weighted mean of batch losses
and assumes a mean-reduced loss.

For a custom whole-epoch metric, override `BaseMetricsClass.get_epoch_metric(name)` to return a fresh `EpochMetric`
with keyword-only `update`, `compute`, `reset`, `state_dict` and `load_state_dict` methods. Its state is checkpointed
and resets at the start of its dataset's next epoch, not when resuming inside an epoch.

Set `config["session"]["max_grad_norm"] = 1.0` to clip dense gradients by their global L2 norm immediately before each
optimizer step. The limit must be a positive finite number and defaults to `None` (disabled). With clipping enabled,
TensorBoard shows the pre-clipping norm under `training/optimizer/grad_norm`, and a non-finite norm raises a
`RuntimeError` before the optimizer step. Use the same limit when resuming the run.

### Learning-rate schedules

Scheduling is disabled by default. To enable it, override `init_scheduler()` and choose a cadence in the session config:

```python
class ScheduledSession(MyTrainingSession):
    def init_scheduler(self):
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.5)

config["session"]["scheduler_interval"] = "epoch"
```

Use `"update"` to step immediately after each optimizer update or `"epoch"` to step after all validation datasets
finish for an epoch. For `ReduceLROnPlateau`, use `"epoch"` and configure `scheduler_monitor` in the `session` section:

```python
config["session"]["scheduler_monitor"] = {
    "dataset": "valid",           # name from ValidationDatasetsDict
    "metric": "loss",
    "aggregation": "batch_mean",
}
```

`"batch_mean"` selects the sample-weighted mean of mini-batch values, including loss. `"epoch"` selects the result of
a registered whole-epoch metric. TensorBoard logs each group's learning rate after the scheduler step, under
`training/optimizer/lr_group_0`, `training/optimizer/lr_group_1`, and so on. The step axis counts optimizer updates
or completed epochs according to the configured cadence.

Checkpoints restore the scheduler, optimizer, and update count together. Use the same scheduler setup, cadence, and
monitor when resuming, including any callables used by the scheduler. To apply a new schedule to existing weights,
start a fresh run from those weights.

### Gradient accumulation

Set `config["session"]["accumulation_steps"] = 4` to collect gradients from up to four training mini-batches before
each optimizer update. The setting must be a positive integer and defaults to `1`, which updates on every mini-batch.
The session also updates on any remaining mini-batches before validation. Gradient clipping and update-based learning-rate
schedules run once per optimizer update. Training loss and metrics still describe each mini-batch.

Use a scalar loss that is the mean of equally weighted per-sample losses. Each mini-batch contributes in proportion to
its sample count, including when batch sizes differ or the last window is short. Token- or mask-normalized losses with
varying denominators need a training loop with an explicit normalizer. BatchNorm, batch-dependent losses, and stochastic
operations can produce different results from a single forward pass over the combined batch.

`checkpoint_interval` still counts mini-batches. An in-window checkpoint stores pending optimizer gradients and the
window's mini-batch and sample counts. With dense gradients this can add roughly the size of one gradient tensor per
optimizer parameter. Resume with the same `accumulation_steps` and optimizer parameter groups.

### Automatic mixed precision

Use mixed precision on a CUDA GPU to reduce activation memory and let eligible operations use FP16 or BF16.
The performance benefit depends on the hardware, model, and batch size.

```python
config["session"]["device_name"] = "cuda:0"
config["session"]["precision"] = "fp16"  # Or "bf16" on GPUs with native bfloat16 support.
```

`"full"` is the default. Both mixed-precision modes use PyTorch autocast for the model forward pass and loss in
training and validation. Keep model parameters in their usual precision and let autocast choose operation dtypes.
Set up custom loss functions to support autocast.

FP16 dynamically scales gradients, keeping the scale fixed within each accumulation window and unscaling before
clipping. A gradient overflow discards that update without advancing the update-based learning-rate scheduler.
Numerical debug mode instead raises when it detects a non-finite gradient, including overflow in scaled gradients.
BF16 uses autocast without a gradient scaler. Exact resume uses the original precision and CUDA device, restoring
the FP16 scaler together with any pending scaled gradients. To switch precision when reusing saved weights, start
a fresh run.

### Single-node distributed training

Use one `torchrun` worker per GPU. In the script that constructs and runs your session, enable DDP and let each
worker select its CUDA device.

```python
config["session"].update(distributed=True, device_name="cuda")
```

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=2 train.py
```

Each worker uses the configured mini-batch size. Torchbase shuffles and partitions training data, trimming at most
one fewer sample than the number of workers per epoch to give every rank the same number of batches. Validation
uses every sample once and combines results across ranks. Rank zero owns progress output, TensorBoard, and the
best-model weights export.

Use the default dataloaders and call `self.network(...)` once in `forward_pass` so Torchbase can route training
through DDP. Set `device_name="cpu"` to develop with Gloo on one machine. To resume, launch with the original
number of workers and construct the session with `create_run_dir_afresh=False` and the original `source_run_dir_tag`.
Torchbase recovers the last checkpoint completed by all workers and exports the selected model as `network.pth`.
Distributed warm starts, bounded debug runs, and individual-batch failure capture are unavailable.
[Distributed setup and recovery](https://github.com/sssohrab/torchbase/blob/main/docs/distributed-training.md)

### Training performance

Set `config["session"]["performance_interval"] = 40` to report performance every 40 training mini-batches.
Reporting is disabled by default. The TensorBoard tags share the prefix `training/performance/` and use the
total training mini-batch count as their step. A short window is reported at the end of an epoch. Resuming a
run starts a new measurement window at the recovered position, and you can change the interval when resuming.

| Tag | What it measures |
| --- | --- |
| `samples_per_second` | Samples processed in the window divided by its wall time, including any wait for queued CUDA work at the boundary |
| `batches`, `wall_seconds` | Number of mini-batches and total elapsed time for the window |
| `data_wait_seconds` | Wall time waiting for training batches, including iterator startup in the first window |
| `metrics_seconds` | Wall time spent updating progress and training metrics, including waits for metric values copied to the host |
| `logging_seconds` | Wall time spent writing batch metrics to TensorBoard and reporting batch progress to the console |
| `checkpoint_seconds` | Wall time spent writing the checkpoints triggered inside the window, including serialization and synchronous file I/O |
| `cuda/first_batch_stream_ms` | CUDA event time on the current stream for the first batch's forward, backward, and any optimizer update. It can include idle gaps between operations. |
| `cuda/allocated_bytes`, `cuda/reserved_bytes` | Bytes held by tensors and total bytes managed by PyTorch's allocator on the configured device at the end of the window |
| `cuda/peak_allocated_bytes`, `cuda/peak_reserved_bytes` | Allocator peaks on the configured device since process start or the last external reset |

Windows cover the training mini-batch loop. Validation, epoch-end work, phase-boundary checkpoints, and publishing
the performance report itself are outside the window. CUDA statistics are available on CUDA sessions. Timing
synchronizes CUDA at the start of the epoch and at report boundaries, so shorter intervals can affect throughput.
Use the CUDA memory counters to track allocation and cache pressure. The amount of memory occupied does not tell
you how busy the GPU is. [PyTorch CUDA timing and memory](https://docs.pytorch.org/docs/stable/notes/cuda.html)

To estimate the cost of reporting on a small run, use the benchmark from the repo checkout. It alternates runs
with reporting off and on, uses identical seeded data, and measures the whole training call, including the reports.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked python scripts/benchmark_performance.py
```

On an Intel Core Ultra 7 265 with PyTorch 2.14.0+cpu, five measured pairs of 400 batches (one report per 40 batches)
took median times of 0.384 s with reporting off and 0.377 s with it on. The observed ranges overlapped. The reported
checkpoint and metric costs were 0.099 ms and 0.022 ms per batch, respectively, for this model.
Pass `--device cuda:0` with a CUDA-enabled PyTorch environment to measure the effect of reporting on a GPU run.

#### GPU activity and short traces

Set `config["session"]["gpu_utilization_interval"] = 40` to sample NVIDIA GPU activity every 40 training
mini-batches. Install the optional `nvidia-ml-py` package in the training environment. Torchbase matches the CUDA
device by UUID so remapping devices with `CUDA_VISIBLE_DEVICES` preserves the match. The TensorBoard tags
`training/performance/cuda/utilization_percent` and `training/performance/cuda/utilization_available` report the
reading and its availability. When a reading is unavailable, the availability tag is 0 and the percent tag is
omitted. MIG and non-NVIDIA devices are unsupported. [NVIDIA NVML device queries](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html)

Utilization measures how often kernels are active over the driver's sampling period. It can include other processes
on the same device and does not measure how much of the GPU's peak compute capacity the run uses. In DDP, the
metrics and trace describe rank zero.

For a closer look, set `config["session"]["training_profile"] = {"start_batch": 10, "num_batches": 4}`.
The start is one-based across training epochs. Torchbase captures up to 20 requested batches in one epoch,
including CPU activity and CUDA activity where supported. A trace labels data waits, the training iteration,
and checkpoint writes. The first data fetch of an epoch happens before profiling so dataloader workers start
outside the trace.

Open `profiles/training.json` in a Chrome trace viewer such as Perfetto to inspect the events. The trace lives
in the run directory and a new capture replaces the previous file. On resume, the requested window uses the
restored batch count. Both options default to `None` and can be changed when resuming. [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html)

Use the benchmark above with `--instrumentation profile` to measure a short trace, or with
`--device cuda --instrumentation utilization` in a CUDA-enabled environment with NVML available. Trace overhead
depends on the operations recorded and the length of the window.

### Numerical debugging

In a typical deep learning experiment, the loss can suddenly become `NaN` or infinite. To track down the cause, you
may want to catch the first mini-batch with an invalid loss or gradient and see whether the problem recurs in a short
run. `torchbase` provides a debug mode for these checks.

Set `config["session"]["debug"] = {}` to check training and validation losses for NaN and infinity. Debug mode also
checks parameters' gradient buffers after every backward pass, even inside a gradient accumulation window. Validation
checks any gradients already present and runs its usual forward pass without calculating new gradients. Failures report
the phase, epoch, mini-batch, and value or parameter that failed the check.

- Set `check_inputs`, `check_outputs`, or `check_parameters` to `True` in the `debug` dictionary for extra finite-value
  checks. Parameter checks run before the forward pass and after each optimizer update. Leave the input and output
  checks disabled when those tensors deliberately contain values such as `-inf` attention masks.
- Set `anomaly_detection` to `True` to enable PyTorch autograd anomaly detection during the training forward and
  backward passes. It can show the forward traceback for a failing backward operation. Detection slows training and
  only covers errors PyTorch's autograd can trace. [PyTorch autograd docs](https://docs.pytorch.org/docs/stable/autograd.html#debugging-and-anomaly-detection)
- Set `deterministic` to `True` to require PyTorch deterministic algorithms during session setup and training. Fresh
  runs seed Python, NumPy, and PyTorch once with `seed` (default `0` in deterministic mode). You can also set `seed`
  without enabling strict algorithms. Resuming uses the saved RNG states as usual. PyTorch may require extra backend
  configuration for some operations, and reproducibility depends on the environment. [PyTorch reproducibility docs](https://docs.pytorch.org/docs/stable/notes/randomness.html)

For a short diagnostic run, set one of these options in `debug`:

- `{"max_batches": 2}` runs one training pass and one pass per validation dataset, each capped at two mini-batches.
- `{"overfit_batches": 20}` repeats the first collated training batch 20 times. The count is in mini-batches, so accumulation
  can reduce the number of optimizer updates. Fixed-batch runs skip validation and epoch-based scheduling.

Both modes require `create_run_dir_afresh=True`. They log to a fresh `debug`-marked directory and skip checkpoint and
best-model writes. To start from production weights, pass the production run's `source_run_dir_tag`. Full debug runs
without either limit use normal checkpointing and can resume in place.

### Capturing and replaying a failed training batch

Set `config["session"]["debug"]["capture_failure"] = True` to keep a snapshot before each training mini-batch's
forward pass. If the iteration raises an exception, torchbase writes an artifact under `failures/` in that run
and reports its path. The last recovery checkpoint remains available for normal resumption.

Call `replay_failure()` on the training subclass you used for the run:

```python
MyTrainingSession.replay_failure("path/to/run/failures/training-<id>.pth", runs_parent_dir="replays")
```

Replay runs that one mini-batch in a fresh directory with the saved debug settings. It restores the collated batch,
model parameters and buffers, optimizer and scheduler state, pending gradients, progress, and the RNG states from
before the forward pass. The original seed describes the starting RNG sequence. A later failure can happen after
many draws and in-place mutations, so the seed or the RNG state saved after the failure is insufficient to recreate it.

Capture defaults to disabled. It serializes the batch and state into memory on every training mini-batch, which adds
memory and processing overhead. A failure also incurs a disk write. Artifacts contain the actual batch and model
state. Replay covers single-process CPU or CUDA sessions and requires the same session subclass, compatible code and
data, and the same PyTorch version and device.
Batch and state values must be compatible with PyTorch's `weights_only=True` loader, such as ordinary tensors and
Python containers. Use `prepare(session)` to reinstall experiment-owned hooks, Python state, or custom RNG generators
before replay. The replay boundary is the base training iteration after collation, including forward, loss, backward,
and any update in that iteration. Loader failures, validation, final epoch flushes, and nondeterministic or external
effects are outside this boundary.

### Resuming a run

For various reasons, you may sometimes want to suspend the training process before it is finalized. `torchbase` provides
you with the possibility to take over from the latest saved iteration of a past experiment, whether it was training
or validating:

```python
the_recovered_session = MyTrainingSession(same_config_as_before,
                                          source_run_dir_tag=the_tag_to_the_suspended_experiment,
                                          create_run_dir_afresh=False)

the_recovered_session()  # This will continue after the saved iteration without creating a new run dir.
```

This recovers not only the network weights and the optimizer, but also the dataloader positions, progress counters and
logged values for training and each validation dataset, along with the best validation losses and their epochs. Keep
the experimental setup and its configuration the same, although you may increase `num_epochs` to train for longer.
This specifies the total number of epochs, not additional ones: if you have finished 10 and now specify 15, another 5
will be run. Any pending validation and model selection are completed before the experiment is considered finished.

The session config's `checkpoint_interval` defaults to 100 and must be a positive integer. It specifies the number of
completed mini-batches between saves within each training or validation loop. If an epoch has 10,000 iterations and
the process stops at iteration 9070, an interval of 100 lets you recover at 9000 and continue with 9001, retaining the
averages accumulated so far. Only work after the last successful save is repeated. You may change the interval when
recovering a run.

Checkpoints are also saved before the first epoch, after training and each validation dataset, and after model
selection, so recovery skips completed phases. Saves synchronously replace `states/checkpoint.pth` rather than
accumulating separate files; the interval determines how often serialization and disk I/O interrupt training.

The original `states/rng_states.json` reconstructs the initial setup, e.g., the same random split of the data. Afterwards,
the checkpoint's continuation RNG state takes over. The default dataloaders use TorchData's `StatefulDataLoader`
(`torchdata>=0.11`, `torch>=2.6`), each with its own random generator, to recover the shuffled order and current position,
including prefetched worker batches.

Recovery is tested on CPU with zero or two workers, keeping the data, code and dependencies unchanged. Worker tests
use deterministic, indexable datasets, not arbitrary random augmentation. Custom `init_dataloaders` implementations
must use `StatefulDataLoader` with an explicit `torch.Generator`, `in_order=True` and `persistent_workers=False`.
Changes to recorded settings, including batch size, dataset sizes, worker counts and validation names/order, raise an
error on recovery. Dataset contents and custom sampling behavior must also remain unchanged, but are not checked.

Custom dataset or worker-transform state needs TorchData's `state_dict()` / `load_state_dict()` hooks, using tensors
and basic Python types compatible with `torch.load(..., weights_only=True)`. Custom or accelerator-specific randomness
may require further state handling; these setups are outside the default recovery tests. Worker collation functions
should be module-level functions or static methods. Do not expect identical results across platforms or PyTorch versions.

Checkpoints are written to a temporary file and atomically moved into place, so an interrupted write preserves the
previous save. Leftover temporary files are ignored. This assumes one writer and a filesystem supporting atomic
replacement, and does not replace backups against storage failure. TensorBoard event files may still contain entries
from work repeated after recovery.

The checkpoint keeps both the latest training state and the best model. The weights-only `network.pth` under the run
directory remains available for inference and can be restored from the checkpoint if its export was interrupted.
Each participating validation dataset keeps its own lowest loss and epoch, but a model is selected only when all
improve their records in the same epoch; `only_for_demo` datasets do not vote. The selected model's epoch is
recorded separately as `best_model_epoch` (zero-based, like the loss records). The checkpoint may therefore contain
two sets of weights when the latest and best models differ.

Training checkpoints now record a format version and the settings that affect continuation. Use the original device,
precision, process count, optimizer setup, learning rate, weight decay, loss settings, clipping limit, and accumulation
size when resuming. Keep the same scheduler and data setup as well. You can still extend `num_epochs` or change
`checkpoint_interval`. Torchbase reads older unversioned single-process checkpoints, including those from `v0.3.0`,
using the information they recorded. It reports unsupported formats, incomplete checkpoints, and incompatible settings
separately. Failure-replay artifacts have their own format.

Alternatively, passing the flag `create_run_dir_afresh=True`, but still specifying a `source_run_dir_tag` will create a
new experiment starting from scratch but only initializing the weights of the network with the previously-trained ones
from the source run's latest checkpoint. In this case, you are starting a new experiment rather than continuing
the old one: the optimizer, progress counters, logged values and best-loss tracking start afresh, and the source run's
randomness and dataloader states are not restored.

As a general note, other than the config parameters which are accessible to all member methods, you may want to pass
some new members to the class accessible to all methods. In this case, you can re-implement the `__init__` method with
new variables and call the one from the super-class (`TrainingBaseSession`) accordingly, or even add new methods if you
need:

```python
class MyTrainingSession(TrainingBaseSession):
    def __init__(self, config, some_new_member_variable):
        super().__init__(config)
        self.new_variable = some_new_member_variable

    def some_new_method(self):
        pass
```

For a longer walkthrough, see the [runnable example](https://github.com/sssohrab/torchbase/blob/main/examples/README.md).
The unit-tests and source code provide further details about the different features.

## The idea behind

This project has the following ideas:

### I. Automating repetitive parts, but only to the right amount:

Deep learning is highly modular. The use-cases and applications vary requiring you to reformulate certain modules, yet
some others get repeated over and over again with minimal to no change. This, in fact, is one of the most prominent
reasons behind its widespread adoption: that you do not need to start from scratch when you change your problem domain
from say, computer vision to something very different like text. Instead, you would keep most of your project modules
almost the same, but only change certain details about some of them and accordingly to the new task or domain.

In practice, this means a lot of your ML projects are going to look very similar to each other in certain ways. From
the software development point of view though, this raises an important challenge on how to avoid repeating yourself
across projects by maximizing code re-use. Otherwise, things could get very boring and certainly very error-prone. You
don't want, e.g., to copy-paste that data loading piece of code you wrote at your last job yet once more for your new
project. Or you don't like to take those training-validation loops they taught you at school from that sloppy Jupyter
notebook homework block and repeat it in all your projects every single time, only with some little adjustments here and
there.

At the same time though, automating these steps to avoid code redundancy can also be a very tricky business, as the
changes within different ML projects or different trials within the same project may not merely be changing some
known-in-advance hyperparameters of them. Remember the last automation you did where you would launch that sort of
`python train.py -num_layers=3 -lr=0.001` command with all those flags and then all the steps of training, validation
and evaluation would be taken care of? This may no longer hold as nicely, as you should now change the whole code logic
ever since your new loss function now requires to access some of your network internals. In other words, you took the
structure of your project too seriously at its last version, and you automated it too much only to realise that it is
not flexible enough to serve your future use-cases.

`torchbase` is an attempt to automate only the very most repetitive elements within deep learning projects, i.e., the
common denominator to most ML projects, but stay agnostic to others by providing the user with sufficient flexibility on
however they want to implement their project's logic.

### II. Separation of the experimental setup from the experiment:

Parallel to the discussion above and thinking abstractly, you can consider a whole hierarchy of operations performed
and pieces of code running during a typical deep learning experiment. At the lower side of the hierarchy are the
operations like tensor manipulations or matrix multiplications requiring very rigorous implementations and the best
practices of software development and algorithmic efficiency. Then there is the computational graphs, normalizations,
the neural modules and architectures, etc.

Fortunately, a lot of these abstraction layers are taken care of by deep learning frameworks such as PyTorch (which are
themselves based on various lower-level resources), ensuring that implementations are efficient and properly tested and
verified. This lifts the burden of the tedious works from the users allowing them to focus on their specific use-cases.

At the other end of the hierarchy though, there is your tentative prototypes and trials to experiment with different
configurations and hyperparameters. Obviously, you do not need the same level of rigor and care
here as you did for the lower-level stuff. While you would still want to stick to good software development practice to
maintain your project's code base with proper versioning, you don't want, e.g., to git-commit the number of
convolutional blocks of that candidate architecture just for this run of the experiment, knowing that you are likely to
change it a couple of times before it gets a stable value.

Since deep learning experiments can vary largely across different applications, there cannot be a standard solution for
the more user-facing layers as there is for the lower-level ones (i.e., frameworks like PyTorch). Nevertheless, it still
is very useful to think of every project as various layers of abstraction and treat each layer accordingly to its
nature.

`torchbase` helps you shape your projects in a more modular way. It sits somewhere between PyTorch and your project code
that you write yourself, and furthermore pushes your code to be developed in a layered way. Think of it as a sort of
**experimentation framework** that comes before the **experimental setup** and the **experiment run** itself. While you
write the latter two yourself, it still pushes you to make this separation explicit.

In particular and on top of PyTorch itself, basic operations such as training loops and the validation logic which are
common to most deep learning experiments are taken care of by `torchbase` without the need for user intervention. The
user, however, is responsible for setting up and maintaining their own experimental setup. This would include the exact
specification of the forward pass of a data mini-batch to a user-defined network, the loss function and the data itself.
Since the experimental setup is meant to be re-used multiple times, some level of version controlling, testing and
maintenance would be needed from the user side. Finally, as for the experiment itself, the specification of the exact
configurations are supposed to be regarded as separate config values that would generate the outcomes of the experiment.
These outcomes, along with the configurations used and other artefacts are saved under an experiment-specific
**run directory**. These run directories, while not version-controlled, can later be used along with the
version-controlled experimental setup to repeat and reproduce an experiment.

### III. Enforcing best practices without overwhelming users with features:

As in any experimental field, successful deep learning trials require certain best practices to be respected. You would
want, e.g., to systematically log your experimental outcomes and regularly monitor the progress of the training process
based on them. You would want to be able to easily compare different hyperparameter candidates and the effect of each.
You would want to be very careful about the data types of every data field you pass to avoid unexpected behaviors before
they appear. You would definitely want to care about repeatability and reproducibility of your experiments in the
future.

`torchbase` helps you with all of these and shapes your projects accordingly to systematically follow good practice.
Unlike many existing alternatives, however, things are kept relatively minimalist. Beyond experiment tracking and
management, it does not offer, e.g., any feature for serving and deploying your trained models, or it does not sell you
any solution
to productionize your ML models, as it does not care about which cloud provider you use, if you choose to do so.

While being minimalist and hence not pushing the user to adopt features they don't always need, this project still
involves certain choices and introduces certain limitations. Notably, it has the following assumptions:

- That you use PyTorch.
- That all datasets are introduced as objects from the [datasets](https://github.com/huggingface/datasets) library.
- That you are willing to run a [tensorboard](https://github.com/tensorflow/tensorboard) service to monitor your
  experiment logs.
- That you understand what `torchbase` is doing under the hood by checking on the test cases and reviewing its source
  code.

## Licence

This project is licenced under the Apache License 2.0, as is included into the repository, and leverages the following
open source libraries:

- [PyTorch](https://pytorch.org/) - BSD 3-Clause License
- [Hugging Face `datasets`](https://github.com/huggingface/datasets) - Apache License 2.0
- [TensorBoard](https://github.com/tensorflow/tensorboard) - Apache License 2.0
- [scikit-learn](https://github.com/scikit-learn/scikit-learn) - BSD 3-Clause License

Each library is used in accordance with its license.

As a disclaimer, this project is **not affiliated with, endorsed by, or officially part of the PyTorch ecosystem** or
any other library mentioned above.

## Contributing

See the [contributor guide](https://github.com/sssohrab/torchbase/blob/main/CONTRIBUTING.md)
for development setup, the [release guide](https://github.com/sssohrab/torchbase/blob/main/RELEASING.md)
for publishing, and the [changelog](https://github.com/sssohrab/torchbase/blob/main/CHANGELOG.md)
for release history.

This is an early stage project and welcomes community contributions and improvement proposals. Feel free to:

- Open a [GitHub issue](https://github.com/sssohrab/torchbase/issues).
- Submit a pull request with your proposed changes.
- Reach out directly to the owner of the project via [email](mailto:sohrab.ferdowsi@gmail.com).
