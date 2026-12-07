"""Compare training time with one kind of performance instrumentation off and on."""

import argparse
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

from datasets import Dataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from torchbase import TrainingBaseSession
from torchbase.utils.data import ValidationDatasetsDict


class BenchmarkSession(TrainingBaseSession):
    def init_datasets(self):
        inputs = torch.rand(self.config_data["samples"], 64)
        dataset = Dataset.from_dict({"inputs": inputs, "target": inputs.mean(dim=1, keepdim=True)})
        dataset.set_format("torch")
        validation = dataset.select(range(self.config_session.mini_batch_size))
        return dataset, ValidationDatasetsDict((validation,), (False,), ("validation",))

    def init_network(self):
        return torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))

    def init_metrics(self):
        return None

    def forward_pass(self, mini_batch):
        return {"output": self.network(mini_batch["inputs"].to(self.device)),
                "target": mini_batch["target"].to(self.device)}

    def loss_function(self, *, output, target):
        return torch.nn.functional.mse_loss(output, target)

    @staticmethod
    def print(report, end=None):
        pass


def run_once(args, folder, enabled, tag):
    torch.manual_seed(42)
    config = {
        "session": {"device_name": args.device, "num_epochs": 1, "mini_batch_size": 32,
                    "learning_rate": 0.001, "checkpoint_interval": 40},
        "data": {"samples": args.batches * 32},
        "network": {"architecture": "Sequential"},
        "metrics": {},
    }
    if enabled:
        if args.instrumentation == "timing":
            config["session"]["performance_interval"] = args.interval
        elif args.instrumentation == "utilization":
            config["session"]["gpu_utilization_interval"] = args.interval
        else:
            config["session"]["training_profile"] = {"start_batch": 1, "num_batches": args.profile_batches}
    session = BenchmarkSession(config, runs_parent_dir=folder, tag_postfix=tag)
    if session.device.type == "cuda":
        torch.cuda.synchronize(session.device)
    start = perf_counter()
    session()
    if session.device.type == "cuda":
        torch.cuda.synchronize(session.device)
    return perf_counter() - start, session.run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batches", type=int, default=400, help="training mini-batches of 32 samples")
    parser.add_argument("--interval", type=int, default=40, help="training mini-batches per report")
    parser.add_argument("--instrumentation", choices=("timing", "utilization", "profile"), default="timing")
    parser.add_argument("--profile-batches", type=int, default=4, help="number of profiled training mini-batches")
    parser.add_argument("--repeats", type=int, default=5, help="measured pairs after one warm-up pair")
    args = parser.parse_args()
    if min(args.batches, args.interval, args.repeats) < 1:
        parser.error("--batches, --interval and --repeats must be positive")
    if args.instrumentation == "utilization" and torch.device(args.device).type != "cuda":
        parser.error("The utilization benchmark requires a CUDA device.")

    timings = {False: [], True: []}
    breakdown = {name: [] for name in ("data_wait", "metrics", "logging", "checkpoint")}
    with tempfile.TemporaryDirectory(prefix="torchbase-benchmark-") as folder:
        for repeat in range(args.repeats + 1):
            order = (False, True) if repeat % 2 == 0 else (True, False)
            for enabled in order:
                elapsed, run_dir = run_once(args, folder, enabled, f"benchmark-{repeat}-{enabled}")
                if repeat == 0:
                    continue
                timings[enabled].append(elapsed)
                if (enabled and args.instrumentation == "profile"
                        and not Path(run_dir, "profiles", "training.json").is_file()):
                    raise RuntimeError("The profiler did not export a trace during the benchmark.")
                if enabled and args.instrumentation in ("timing", "utilization"):
                    events = EventAccumulator(run_dir, size_guidance={"scalars": 0}).Reload()
                    if args.instrumentation == "utilization":
                        tag = "training/performance/cuda/utilization_available"
                        if tag not in events.Tags()["scalars"] or any(event.value != 1 for event in events.Scalars(tag)):
                            raise RuntimeError("GPU utilization was unavailable during the benchmark.")
                        continue
                    for name, measurements in breakdown.items():
                        total = sum(event.value for event in events.Scalars(f"training/performance/{name}_seconds"))
                        measurements.append(total * 1000 / args.batches)

    disabled, enabled = median(timings[False]), median(timings[True])
    window = (f"{args.profile_batches} profiled batches" if args.instrumentation == "profile"
              else f"interval {args.interval}")
    print(f"PyTorch {torch.__version__}, {args.device}, {args.batches} batches, {args.instrumentation}, {window}")
    print(f"Median wall time  off {disabled:.3f} s  on {enabled:.3f} s  change {100 * (enabled / disabled - 1):+.1f}%")
    for label, measurements in (("off", timings[False]), ("on", timings[True])):
        print(f"Wall time range   {label:>3} {min(measurements):.3f}–{max(measurements):.3f} s")
    if args.instrumentation == "timing":
        for name, measurements in breakdown.items():
            print(f"{name:>12}  {median(measurements):.3f} ms/batch")


if __name__ == "__main__":
    main()
