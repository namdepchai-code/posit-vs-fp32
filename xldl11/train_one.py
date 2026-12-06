"""Run one configuration in a fresh process for comparable memory measurements."""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from fashion_data import load_split, normalize
from lenet import FloatLeNet, PositLeNet
from study_config import EXPERIMENTS, LEARNING_RATE, MOMENTUM, TEST_BATCH, TRAIN_BATCH


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def peak_rss():
    memory = psutil.Process().memory_info()
    if hasattr(memory, "peak_wset"):
        return int(memory.peak_wset)
    import resource

    high_watermark = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(high_watermark * (1 if platform.system() == "Darwin" else 1024))


def cpu_description():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()


def batches(x, y, order, size):
    for start in range(0, len(order), size):
        indices = order[start:start + size]
        yield x[indices], y[indices]


def float_batch(model, images, labels, optimizer=None):
    training = optimizer is not None
    with torch.set_grad_enabled(training):
        targets = torch.from_numpy(labels)
        logits = model(torch.from_numpy(normalize(images)))
        loss = F.cross_entropy(logits, targets)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        prediction = logits.detach().argmax(dim=1).numpy()
        return loss.item() * len(labels), prediction


def pass_batches(run_batch, x, y, order, batch_size, deadline, confusion=False):
    started = time.perf_counter()
    total_loss = 0.0
    total_correct = 0
    matrix = np.zeros((10, 10), dtype=np.int64)
    for images, labels in batches(x, y, order, batch_size):
        if deadline and time.time() >= deadline:
            raise TimeoutError
        loss, prediction = run_batch(images, labels)
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        total_loss += loss
        total_correct += int(np.count_nonzero(prediction == labels))
        if confusion:
            matrix += np.bincount(10 * labels + prediction, minlength=100).reshape(10, 10)
    secs = time.perf_counter() - started
    return total_loss / len(order), 100 * total_correct / len(order), secs, matrix


def save_model_payload(model, initial, experiment, folder, upstream):
    if experiment.core is None:
        params = list(model.state_dict().values())
        packed = np.concatenate([p.numpy().reshape(-1) for p in params]).astype("<f4").tobytes()
        filename = "weights_fp32.bin"
        bits = 32
        extra = {"dtype": "little-endian float32"}
    else:
        from posit_backend import pack_codes

        bits, es = experiment.core
        codes = (model.state()[3] if upstream else
                 np.concatenate([value.ravel() for value in model.weights]))
        packed = pack_codes(codes, bits)
        filename = "weights_posit.bin"
        extra = {"dtype": "posit", "es": es, "bitorder": "little", "padding_at_end": True}
    temp = folder / (filename + ".tmp")
    temp.write_bytes(packed)
    temp.replace(folder / filename)
    offset = 0
    tensors = []
    for name, parameter in initial.state_dict().items():
        tensors.append({"name": name, "shape": list(parameter.shape), "bit_offset": offset})
        offset += parameter.numel() * bits
    atomic_json(folder / "weights.json", {"payload": filename, "bits": bits, **extra,
                                          "bytes": len(packed), "tensors": tensors})
    return len(packed), offset // bits, bits


def checkpoint(path, model, optimizer, history, confusion, protocol, posit, upstream):
    if upstream:
        state = {"upstream": [torch.from_numpy(array) for array in model.state()[:3]]}
    elif posit:
        state = {"master": [torch.from_numpy(p) for p in model.master],
                 "velocity": [torch.from_numpy(p) for p in model.velocity]}
    else:
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    temp = path.with_suffix(".tmp")
    torch.save({"history": history, "state": state, "protocol": protocol,
                "confusion": torch.from_numpy(confusion)}, temp)
    temp.replace(path)


def read_checkpoint(path):
    scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
    with torch.serialization.safe_globals([scalar, np.dtype, np.dtypes.Float64DType]):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    saved["protocol"].setdefault("backend", "fast")
    for row in saved["history"]:
        row["train_accuracy_pct"] = float(row["train_accuracy_pct"])
        row["test_accuracy_pct"] = float(row["test_accuracy_pct"])
        row.setdefault("backend", "pytorch" if row["variant"] == "FP32" else "fast")
    return saved


def restore_state(model, optimizer, state, posit, upstream):
    if upstream:
        model.restore(*(array.numpy() for array in state["upstream"]))
    elif posit:
        model.master = [p.numpy() for p in state["master"]]
        model.velocity = [p.numpy() for p in state["velocity"]]
        model.refresh_weights()
    else:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])


def run(args):
    experiment = EXPERIMENTS[args.variant]
    folder = Path(args.out) / experiment.key
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "latest.pt"
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    initial = FloatLeNet()
    is_posit = experiment.core is not None
    upstream = is_posit and args.backend == "upstream"
    if upstream:
        from upstream_backend import UpstreamLeNet

        model = UpstreamLeNet(initial, experiment, args.threads)
    else:
        model = PositLeNet(initial, experiment, args.threads) if is_posit else initial
    optimizer = None if is_posit else torch.optim.SGD(
        model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, foreach=False,
    )
    protocol = {"variant": args.variant, "seed": args.seed, "threads": args.threads,
                "train_limit": args.train_limit, "test_limit": args.test_limit,
                "train_batch": TRAIN_BATCH, "test_batch": TEST_BATCH, "backend": args.backend}
    history = []
    if state_path.exists():
        saved = read_checkpoint(state_path)
        if saved["protocol"] != protocol:
            raise ValueError(f"Existing run uses a different protocol: {folder}")
        history = saved["history"]
        confusion = saved["confusion"].numpy()
        if len(history) > args.epochs:
            raise ValueError("Choose a fresh output directory to run fewer epochs")
        restore_state(model, optimizer, saved["state"], is_posit, upstream)
        if len(history) == args.epochs and (folder / "final.json").exists():
            write_csv(folder / "epochs.csv", history)
            print(f"{args.variant}: existing {args.epochs} epochs", flush=True)
            return

    train_x, train_y = load_split("train")
    test_x, test_y = load_split("t10k")
    train_count = min(len(train_y), args.train_limit or len(train_y))
    test_count = min(len(test_y), args.test_limit or len(test_y))
    test_order = np.arange(test_count)
    if is_posit:
        evaluate_batch = model.run_batch
    else:
        def evaluate_batch(x, y):
            return float_batch(model, x, y)

    # Apply the same one-batch inference warmup before timed epochs.
    warmup_count = min(TRAIN_BATCH, test_count)
    evaluate_batch(test_x[:warmup_count], test_y[:warmup_count])
    for epoch in range(len(history) + 1, args.epochs + 1):
        lr = LEARNING_RATE / (2 ** ((epoch - 1) // 4))
        order = np.random.default_rng(np.random.SeedSequence([args.seed, epoch])).permutation(
            len(train_y),
        )[:train_count]
        if is_posit:
            def train_batch(x, y):
                return model.run_batch(x, y, lr, MOMENTUM)
        else:
            optimizer.param_groups[0]["lr"] = lr

            def train_batch(x, y):
                return float_batch(model, x, y, optimizer)

        count_kernel_dots = is_posit and not upstream
        before_dots = model.core.quire_dots if count_kernel_dots else 0
        before_fixed = model.core.fixed_point_dots if count_kernel_dots else 0
        try:
            train_loss, train_acc, train_secs, _ = pass_batches(
                train_batch, train_x, train_y, order, TRAIN_BATCH, args.deadline,
            )
            test_loss, test_acc, test_secs, confusion = pass_batches(
                evaluate_batch, test_x, test_y, test_order, TEST_BATCH, args.deadline, confusion=True,
            )
        except TimeoutError:
            print(f"{args.variant}: time budget reached during epoch {epoch}", flush=True)
            if not history:
                return
            saved = read_checkpoint(state_path)
            restore_state(model, optimizer, saved["state"], is_posit, upstream)
            confusion = saved["confusion"].numpy()
            break
        history.append({
            "variant": args.variant, "seed": args.seed, "epoch": epoch, "learning_rate": lr,
            "train_samples": train_count, "test_samples": test_count,
            "train_loss": train_loss, "train_accuracy_pct": train_acc,
            "test_loss": test_loss, "test_accuracy_pct": test_acc,
            "train_seconds": train_secs, "test_seconds": test_secs,
            "train_samples_sec": train_count / train_secs, "test_samples_sec": test_count / test_secs,
            "peak_rss_bytes": peak_rss(),
            "quire_dots": model.core.quire_dots - before_dots if count_kernel_dots else None,
            "fixed_point_fallback_dots": model.core.fixed_point_dots - before_fixed if count_kernel_dots else None,
            "backend": args.backend if is_posit else "pytorch",
        })
        checkpoint(state_path, model, optimizer, history, confusion, protocol, is_posit, upstream)
        write_csv(folder / "epochs.csv", history)
        print(f"{args.variant} epoch {epoch:2}/{args.epochs}: "
              f"train {train_loss:.4f}, test {test_acc:.2f}%, "
              f"{train_secs:.1f}s train / {test_secs:.1f}s test", flush=True)

    packed_bytes, parameters, infer_bits = save_model_payload(model, initial, experiment, folder, upstream)
    names = ["true_class", *(str(i) for i in range(10))]
    write_csv(folder / "confusion.csv", [
        dict(zip(names, [index, *(int(value) for value in row)]))
        for index, row in enumerate(confusion)
    ])
    atomic_json(folder / "final.json", {
        **protocol, "epochs": len(history), "is_full_dataset": (train_count, test_count) == (60_000, 10_000),
        "group": experiment.group, "core": experiment.core, "quire": experiment.quire,
        "optimizer": experiment.optimizer, "loss": experiment.loss,
        "paper_accuracy_pct": experiment.paper_accuracy_pct, "parameters": parameters,
        "packed_inference_bytes": packed_bytes, "inference_parameter_bits": infer_bits,
        "packed_master_bytes": (parameters * (experiment.optimizer[0] if is_posit else 32) + 7) // 8,
        "checkpoint_bytes": state_path.stat().st_size,
        "peak_rss_bytes": max(row["peak_rss_bytes"] for row in history),
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "cpu": cpu_description(),
        "os": platform.platform(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=EXPERIMENTS, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument("--backend", choices=("upstream", "fast"), default="upstream")
    run(parser.parse_args())
