# Image reconstruction

[image_reconstruction.py](image_reconstruction.py) trains a small convolutional network to
reconstruct synthetic binary images. It uses torchvision for rotation and needs no downloaded data.
The experiment is small enough that you can follow what happens to a mini-batch from the
dataset through the loss and metrics, then use the same session structure for your own data.
Run the example from the repository root.

## Run on CPU

```sh
uv sync --locked
uv run --locked python -m examples.image_reconstruction --epochs 2
uv run --locked tensorboard --logdir=runs
```

The example prints its run directory at startup. Use `--runs-dir` to choose a different parent directory.

## Run on two GPUs

Use a CUDA-enabled PyTorch environment with matching torchvision and install Torchbase from this checkout.
The locked Linux environment above uses CPU wheels. To run on one GPU instead, use
`python -m examples.image_reconstruction --device cuda --epochs 2`.

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=2 -m examples.image_reconstruction \
  --distributed --device cuda --precision fp16 --epochs 2 --runs-dir runs/ddp
```

Distributed mode trains on two images per mini-batch per worker and accumulates up to two mini-batches.
It demonstrates an incomplete accumulation window, uneven validation shards, gradient clipping,
and update-based scheduling. Rank zero prints the run directory and writes the model and logs.

To try the distributed path with two CPU workers, use the locked environment:

```sh
OMP_NUM_THREADS=1 uv run --locked torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  -m examples.image_reconstruction --distributed --device cpu --epochs 1
```

## Resume

Wait for the first checkpoint before stopping training. Use the original run directory and
launch with the same worker count. The CLI reads the saved device, precision, and distributed
settings. `--epochs` specifies the total number of epochs.

```sh
# Single process
uv run --locked python -m examples.image_reconstruction --resume runs/YOUR_RUN_TAG --epochs 3

# Two GPUs
torchrun --standalone --nnodes=1 --nproc-per-node=2 -m examples.image_reconstruction \
  --resume runs/ddp/YOUR_RUN_TAG --epochs 3
```

Single-process runs commit to `states/checkpoint.pth`; distributed runs publish
`states/distributed-checkpoint.pth`. Keep the entire run directory to resume. Work after the last
committed checkpoint is repeated. [Distributed recovery details](../docs/distributed-training.md#resume-a-run)

## How the example is put together

If you want to adapt the example to your own experiment, start with `MyTrainingSession`.
Its `init_datasets` method generates binary images and splits them before applying rotation.
The rotation is applied once during dataset setup. This lets you evaluate the model on both
ordinary and rotated versions of the held-out images and see how it behaves under the same
kind of augmentation used for training.

`init_network` builds a series of convolutions that preserve the image shape. In `forward_pass`,
the same image serves as input and reconstruction target. The method returns logits for
`loss_function`, which uses binary cross-entropy with logits, and sigmoid probabilities
for the metrics registered by `init_metrics`. If you add a metric that needs another value
from the network, you can return it from that same forward pass and map its name to the
metric's argument.

Once these methods describe your experiment, you can change settings such as the rotation
angle, the number of convolutional layers, or the metrics to log in `get_config()`. The same
session methods run on CPU and GPU. When you resume, Torchbase uses the saved initial random state
to rebuild the original split and rotations before restoring the training state.
[How Torchbase separates setup from a run](../README.md#ii-separation-of-the-experimental-setup-from-the-experiment)

## Read the results

`validation-train` shows how the model at the end of the epoch reconstructs the training images.
This can give a different picture from the training curve, which includes predictions from a model
that changes with each update. The training images are logged for monitoring. Model selection uses
`valid` and `valid-aug`, and both validation losses must improve in the same epoch for a new best
model to be saved.

Whole-epoch binary F1 and precision are computed from confusion counts over all pixels. In this
example the micro scores both equal pixel accuracy. The PSNR curve reports a sample-weighted mean
of the mini-batch scores.

Load the selected model from `network.pth`:

```python
import json
from pathlib import Path
import torch
from examples.image_reconstruction import MyFavoriteNetwork

run_dir = Path("runs/YOUR_RUN_TAG")
config = json.loads((run_dir / "config.json").read_text())
network = MyFavoriteNetwork(config["network"]["num_ch"], config["network"]["num_layers"])
network.load_state_dict(torch.load(run_dir / "network.pth", map_location="cpu", weights_only=True))
network.eval()
with torch.no_grad():
    image = torch.rand(1, config["network"]["num_ch"], *config["data"]["image_size"]).round()
    probabilities = network(image).sigmoid()
```

## Tests

When you change the experimental setup, small tests can tell you whether a new dataset returns
the expected shapes, whether the loss still backpropagates, or whether a metric gives the right
answer on a handcrafted prediction. The focused tests exercise these pieces on CPU. The
end-to-end tests cover the CLI and checkpoint recovery, including the two-worker CPU path.

```sh
uv run --locked python -m unittest examples.tests.test_image_reconstruction
uv run --locked python -m unittest tests.test_readme tests.test_examples
```

[Two-GPU verification](../docs/distributed-training.md#verification)
