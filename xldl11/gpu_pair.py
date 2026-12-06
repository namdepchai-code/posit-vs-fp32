"""Budget and export the two configurations in a Kaggle GPU notebook."""

import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from gpu_train import write_csv, write_json
from report import export_report, result_tables
from run_study import export_csvs, load_epochs
from study_config import EXPERIMENTS, SEED


ROOT = Path(__file__).resolve().parent
TRAIN_FILES = {"latest.npz", "final.json", "epochs.csv", "confusion.csv", "weights.json",
               "weights_posit.bin", "weights_fp32.bin", "epoch_010.npz", "epoch_050.npz", "epoch_100.npz"}


def variant_sources(roots, gpus, variants):
    """Use only full official splits with this CUDA training protocol."""
    found = {}
    for root in map(Path, roots):
        if not root.is_dir():
            continue
        for file in root.rglob("final.json"):
            final = json.loads(file.read_text(encoding="utf-8"))
            key = final.get("variant")
            if (key not in variants or final.get("backend") != "cuda" or final.get("gpus") != gpus
                    or final.get("seed") != SEED or not final.get("is_full_dataset")
                    or final.get("schedule") != "paper_10_then_hold"):
                continue
            epoch = final["epochs"]
            if not (file.parent / "epochs.csv").is_file() or epoch <= found.get(key, (0, None))[0]:
                continue
            found[key] = (epoch, file.parent)
    return found


def copy_results(found, output, *, resume):
    for key, (epoch, source) in found.items():
        target = output / key
        if source.resolve() == target.resolve() or epoch <= len(load_epochs(target)):
            continue
        if resume and not (source / "latest.npz").is_file():
            continue
        target.mkdir(parents=True, exist_ok=True)
        for file in source.iterdir():
            if file.is_file() and file.name in TRAIN_FILES and (resume or file.suffix != ".npz"):
                shutil.copy2(file, target / file.name)


def execute(variant, data, out, epochs, deadline, gpus):
    command = [
        sys.executable, "-u", str(ROOT / "gpu_train.py"),
        "--variant", variant, "--data", str(data), "--out", str(out),
        "--epochs", str(epochs), "--deadline", str(deadline), "--gpus", str(gpus),
    ]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    with process, (out / "progress.log").open("a", encoding="utf-8", buffering=1) as log:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def seconds_per_epoch(rows):
    return statistics.median(float(row["train_seconds"]) + float(row["test_seconds"]) for row in rows[-3:])


def choose_target(asked, histories, remaining):
    if any(not rows for rows in histories.values()):
        return 1
    candidates = list(range(1, 101 if asked == "auto" else int(asked) + 1))
    # Allow for downclocking, I/O, and longer epochs later in the run.
    estimates = {key: (len(rows), 1.25 * seconds_per_epoch(rows)) for key, rows in histories.items()}
    def fits(target):
        return sum(max(0, target - completed) * per_epoch
                   for completed, per_epoch in estimates.values()) <= max(0, remaining - 90)
    if asked == "auto":
        for target in (100, 50):
            if fits(target):
                return target
    return max((target for target in candidates if fits(target)), default=1)


def export(out):
    export_csvs(out)
    export_report(out)
    return result_tables(out)


def run_pair(variants, data, out, epochs, hours, gpus, inputs=()):
    variants = tuple(variants)
    if len(variants) != 2 or len(set(variants)) != 2:
        raise ValueError("Select exactly 2 distinct experiments")
    if epochs not in {1, 50, 100, "auto"} or not math.isfinite(hours) or hours <= 0:
        raise ValueError("EPOCHS must be 1, 50, 100 or 'auto', and HOURS must be positive")
    if gpus not in {1, 2}:
        raise ValueError("Use one or two CUDA GPUs")
    out = Path(out).resolve()
    data = Path(data).resolve()
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + hours * 3600
    copy_results(variant_sources(inputs, gpus, variants), out, resume=True)
    try:
        for key in variants:
            if time.time() < deadline and not load_epochs(out / key):
                print(f"Đo epoch đầu trên toàn bộ Fashion-MNIST | {key}", flush=True)
                execute(key, data, out, 1, deadline, gpus)
        histories = {key: load_epochs(out / key) for key in variants}
        rows = []
        for key, history in histories.items():
            if history:
                seconds = seconds_per_epoch(history)
                rows.append({"variant": key, "gpus": gpus, "seconds_per_epoch": seconds,
                             "projected_hours_50": 50 * seconds / 3600,
                             "projected_hours_100": 100 * seconds / 3600})
        if rows:
            write_csv(out / "forecast.csv", rows)
        target = choose_target(epochs, histories, deadline - time.time())
        plan = {"variants": variants, "requested_epochs": epochs, "selected_epochs": target,
                "hours": hours, "gpus": gpus, "forecasts": rows}
        print("Kế hoạch", json.dumps(plan, ensure_ascii=False), flush=True)
        write_json(out / "run_plan.json", {**plan, "state": "training"})
        for i, key in enumerate(variants):
            if time.time() >= deadline or len(histories[key]) >= target:
                continue
            untouched = variants[i + 1:]
            reserve = sum(1.15 * seconds_per_epoch(histories[other]) *
                          max(0, target - len(histories[other])) for other in untouched if histories[other])
            execute(key, data, out, target, max(time.time() + 1, deadline - reserve), gpus)
        counts = {key: len(load_epochs(out / key)) for key in variants}
        state = "complete" if all(count >= target for count in counts.values()) else "time_budget"
        write_json(out / "run_plan.json", {**plan, "state": state, "completed_epochs": counts})
    finally:
        export(out)
    return result_tables(out)


def collect(roots, out, gpus):
    out = Path(out)
    found = variant_sources(roots, gpus, EXPERIMENTS)
    if found:
        copy_results(found, out, resume=False)
        forecast = []
        for key in EXPERIMENTS:
            rows = load_epochs(out / key)
            if rows:
                seconds = seconds_per_epoch(rows)
                forecast.append({"variant": key, "gpus": gpus, "seconds_per_epoch": seconds,
                                 "projected_hours_50": 50 * seconds / 3600,
                                 "projected_hours_100": 100 * seconds / 3600})
        if forecast:
            write_csv(out / "forecast.csv", forecast)
        return export(out)
    return result_tables(out)
