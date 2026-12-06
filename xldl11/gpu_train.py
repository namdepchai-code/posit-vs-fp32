"""Train one LeNet-5 configuration on the selected CUDA GPUs."""

import argparse
import csv
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from kaggle_fashion import load_fashion
from study_config import EXPERIMENTS, LEARNING_RATE, SEED, TEST_BATCH, TRAIN_BATCH


class Collective:
    def __init__(self, cp, size, rank, token):
        self.cp = cp
        self.comm = None
        if size > 1:
            from cupy.cuda import nccl

            self.nccl = nccl
            self.comm = nccl.NcclCommunicator(size, token, rank)

    def sum(self, array):
        self.reduce(array, maximum=False)

    def max(self, array):
        self.reduce(array, maximum=True)

    def reduce(self, array, maximum):
        if self.comm is not None:
            nccl = self.nccl
            dtype = nccl.NCCL_FLOAT32 if array.dtype == np.float32 else nccl.NCCL_FLOAT64
            op = nccl.NCCL_MAX if maximum else nccl.NCCL_SUM
            self.comm.allReduce(array.data.ptr, array.data.ptr, array.size, dtype, op,
                                self.cp.cuda.get_current_stream().ptr)

    def close(self):
        if self.comm is not None:
            self.comm.destroy()


def run_pass(model, collective, x, y, order, size, rank, ranks, lr, deadline):
    cp = model.cp
    train = lr is not None
    collective.sum(cp.zeros(1, dtype=cp.float64))
    cp.cuda.get_current_stream().synchronize()
    started = time.perf_counter()
    metrics = cp.zeros(103, dtype=cp.float64)
    for step, start in enumerate(range(0, len(order), size)):
        if deadline and step % 32 == 0:
            expired = cp.asarray([float(time.time() >= deadline)])
            collective.max(expired)
            if float(expired[0]) > 0:
                return None
        total = min(len(order) - start, size)
        local = order[start + rank:start + total:ranks]
        inputs, labels = x[local], y[local]
        output, tape = model.forward(inputs, train)
        loss, delta = model.loss_step(output, labels, train)
        prediction = cp.argmax(model.ordered(output), axis=1)
        metrics[0] += loss
        metrics[1] += (prediction == labels).sum()
        metrics[2] += len(local)
        if train:
            model.update(model.backward(delta, tape), collective.sum, total, lr)
        else:
            metrics[3:] += cp.bincount(10 * labels + prediction, minlength=100)
    collective.sum(metrics)
    host_metrics = metrics.get()
    seconds = cp.asarray([time.perf_counter() - started])
    collective.max(seconds)
    seconds = float(seconds[0])
    if not np.isfinite(host_metrics[0]):
        raise FloatingPointError("Non-finite loss")
    return (float(host_metrics[0] / host_metrics[2]),
            float(100 * host_metrics[1] / host_metrics[2]), seconds,
            host_metrics[3:].astype(np.int64).reshape(10, 10))


def read_state(folder):
    path = folder / "latest.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return (data["master"], data["velocity"], json.loads(data["meta"].item()), data["confusion"])


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_outputs(folder, model, initial, protocol, history, confusion, names):
    from posit_backend import pack_codes

    meta = {"protocol": protocol, "history": history}
    path = folder / "latest.npz"
    temporary = folder / "checkpoint.tmp"
    with temporary.open("wb") as output:
        np.savez(output, master=model.master.get(), velocity=model.velocity.get(),
                 confusion=confusion, meta=json.dumps(meta, allow_nan=False))
    temporary.replace(path)
    epoch = history[-1]["epoch"]
    if epoch in {10, 50, 100}:
        shutil.copyfile(path, temporary)
        temporary.replace(folder / f"epoch_{epoch:03}.npz")

    params = model.inference.get()
    bits, es = model.experiment.core or (32, None)
    payload = params.astype("<f4").tobytes() if es is None else pack_codes(params, bits)
    filename = "weights_fp32.bin" if es is None else "weights_posit.bin"
    temporary = folder / "weights.tmp"
    temporary.write_bytes(payload)
    temporary.replace(folder / filename)
    info = [{"name": name, "shape": list(p.shape), "bit_offset": int(model.offsets[i]) * bits}
            for i, (name, p) in enumerate(initial.state_dict().items())]
    write_json(folder / "weights.json", {
        "payload": filename, "bits": bits, "es": es, "bitorder": "little",
        "bytes": len(payload), "tensors": info,
    })
    write_csv(folder / "epochs.csv", history)
    write_csv(folder / "confusion.csv", [
        {"true_class": i, **{str(j): int(confusion[i, j]) for j in range(10)}}
        for i in range(10)
    ])
    write_json(folder / "final.json", {
        **protocol, "epochs": epoch, "group": model.experiment.group,
        "core": model.experiment.core, "optimizer": model.experiment.optimizer,
        "loss": model.experiment.loss, "quire": model.quire,
        "paper_accuracy_pct": model.experiment.paper_accuracy_pct,
        "is_full_dataset": (history[-1]["train_samples"], history[-1]["test_samples"]) == (60_000, 10_000),
        "gpu_names": names, "parameters": int(params.size),
        "inference_parameter_bits": bits, "packed_inference_bytes": len(payload),
        "packed_master_bytes": (int(params.size) * (model.experiment.optimizer or (32,))[0] + 7) // 8,
        "checkpoint_bytes": path.stat().st_size, "cupy": model.cp.__version__,
    })


def worker(rank, args, token):
    import cupy as cp
    import torch

    from gpu_model import GpuLeNet
    from lenet import FloatLeNet
    from train_one import peak_rss

    cp.cuda.Device(rank).use()
    collective = Collective(cp, args.gpus, rank, token)
    try:
        folder = Path(args.out) / args.variant
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        initial = FloatLeNet()
        model = GpuLeNet(initial, EXPERIMENTS[args.variant], cp)
        protocol = {"backend": "cuda", "variant": args.variant, "seed": args.seed,
                    "gpus": args.gpus, "train_limit": args.train_limit, "test_limit": args.test_limit,
                    "train_batch": TRAIN_BATCH, "test_batch": TEST_BATCH,
                    "schedule": "paper_10_then_hold"}
        history = []
        saved = read_state(folder)
        if saved:
            master, velocity, meta, confusion = saved
            if meta["protocol"] != protocol:
                raise ValueError(f"Checkpoint and requested settings differ: {folder}")
            history = meta["history"]
            model.master, model.velocity = cp.asarray(master), cp.asarray(velocity)
            model.refresh()
        names = [cp.cuda.runtime.getDeviceProperties(i)["name"] for i in range(args.gpus)]
        names = [name.decode() if isinstance(name, bytes) else str(name) for name in names]
        if history and len(history) >= args.epochs:
            if rank == 0:
                write_outputs(folder, model, initial, protocol, history, confusion, names)
            return

        train_data, train_y = load_fashion(args.data, "train")
        test_data, test_y = load_fashion(args.data, "t10k")
        train_size = args.train_limit or len(train_y)
        test_size = args.test_limit or len(test_y)
        x, y = cp.asarray(train_data), cp.asarray(train_y)
        tx, ty = cp.asarray(test_data), cp.asarray(test_y)
        test_order = cp.arange(test_size, dtype=cp.int32)
        # Prime CUDA kernels outside the measured epochs without updating weights.
        warm_size = min(16, train_size)
        warm_logits, warm_tape = model.forward(x[:warm_size], True)
        _, warm_delta = model.loss_step(warm_logits, y[:warm_size], True)
        model.backward(warm_delta, warm_tape)
        del warm_tape, warm_logits, warm_delta
        cp.cuda.get_current_stream().synchronize()
        for epoch in range(len(history) + 1, args.epochs + 1):
            lr = LEARNING_RATE / 2 ** min(2, (epoch - 1) // 4)
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
            order = cp.asarray(rng.permutation(len(train_y))[:train_size].astype(np.int32))
            train_stats = run_pass(model, collective, x, y, order, TRAIN_BATCH,
                                   rank, args.gpus, lr, args.deadline)
            if train_stats is None:
                break
            test_stats = run_pass(model, collective, tx, ty, test_order, TEST_BATCH,
                                  rank, args.gpus, None, args.deadline)
            if test_stats is None:
                break
            train_loss, train_accuracy, train_secs, _ = train_stats
            test_loss, test_accuracy, test_secs, confusion = test_stats
            memory = cp.zeros(args.gpus + 1, dtype=cp.float64)
            memory[rank] = cp.get_default_memory_pool().total_bytes()
            memory[-1] = peak_rss()
            collective.max(memory)
            host_memory = memory.get()
            if rank == 0:
                history.append({
                    "variant": args.variant, "backend": "cuda", "seed": args.seed, "epoch": epoch,
                    "learning_rate": lr, "train_samples": train_size, "test_samples": test_size,
                    "train_loss": train_loss, "test_loss": test_loss, "train_accuracy_pct": train_accuracy,
                    "test_accuracy_pct": test_accuracy, "train_seconds": train_secs, "test_seconds": test_secs,
                    "train_samples_sec": train_size / train_secs, "test_samples_sec": test_size / test_secs,
                    "peak_rss_bytes": int(host_memory[-1]), "gpu_count": args.gpus,
                    "gpu0_pool_bytes": int(host_memory[0]),
                    "gpu1_pool_bytes": int(host_memory[1]) if args.gpus == 2 else 0,
                })
                write_outputs(folder, model, initial, protocol, history, confusion, names)
                print(f"{args.variant} {epoch}/{args.epochs} | test {test_accuracy:.2f}% | "
                      f"{train_secs:.2f}s train + {test_secs:.2f}s test", flush=True)
        cp.cuda.get_current_stream().synchronize()
    finally:
        collective.close()


def launch(args):
    import cupy as cp

    if cp.cuda.runtime.getDeviceCount() < args.gpus:
        raise RuntimeError(f"Need {args.gpus} visible CUDA GPUs. Select GPU T4 x2 in Kaggle settings.")
    (Path(args.out) / args.variant).mkdir(parents=True, exist_ok=True)
    for limit, total in ((args.train_limit, 60_000), (args.test_limit, 10_000)):
        if limit and (limit < args.gpus or limit > total or limit % args.gpus):
            raise ValueError("Sample counts must be within the dataset and divisible by GPU count")
    if args.gpus == 1:
        worker(0, args, None)
        return
    from cupy.cuda import nccl

    token = nccl.get_unique_id()
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=worker, args=(rank, args, token)) for rank in range(args.gpus)]
    try:
        for process in processes:
            process.start()
        while any(process.is_alive() for process in processes):
            for process in processes:
                if process.exitcode not in (None, 0):
                    raise RuntimeError(f"A CUDA rank exited with code {process.exitcode}")
            if args.deadline and time.time() > args.deadline + 300:
                raise TimeoutError("CUDA ranks exceeded the shutdown grace period")
            for process in processes:
                process.join(timeout=0.25)
        if any(process.exitcode for process in processes):
            raise RuntimeError(f"CUDA rank exit codes: {[p.exitcode for p in processes]}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=EXPERIMENTS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    launch(parser.parse_args())
