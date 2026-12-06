"""Run a group of PositNN configurations and export a live comparison."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from study_config import EXPERIMENTS, GROUPS, HOURS, PAPER_EPOCHS, SEED, THREADS


ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_epochs(folder):
    path = folder / "epochs.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def export_csvs(out):
    histories = {key: load_epochs(out / key) for key in EXPERIMENTS}
    histories = {key: epochs for key, epochs in histories.items() if epochs}
    if not histories:
        return
    write_csv(out / "epochs_all.csv", [row for history in histories.values() for row in history])
    common_epoch = min(map(len, histories.values()))
    cases = []
    for key, history in histories.items():
        exp = EXPERIMENTS[key]
        latest = history[-1]
        final_path = out / key / "final.json"
        final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.is_file() else {}
        if final.get("epochs") != len(history):
            final = {}
        comparable = history[:common_epoch]
        train_secs = sum(float(row["train_seconds"]) for row in comparable)
        test_secs = sum(float(row["test_seconds"]) for row in comparable)
        train_samples = sum(int(row["train_samples"]) for row in comparable)
        test_samples = sum(int(row["test_samples"]) for row in comparable)
        rss = max(int(row["peak_rss_bytes"]) for row in comparable)
        best = max(history, key=lambda row: float(row["test_accuracy_pct"]))
        cases.append({
            "variant": key, "group": exp.group,
            "backend": latest.get("backend") or ("pytorch" if key == "FP32" else "fast"),
            "forward": f"P{exp.core[0]}E{exp.core[1]}" if exp.core else "FP32",
            "backward": f"P{exp.core[0]}E{exp.core[1]}" if exp.core else "FP32",
            "gradient": f"P{exp.core[0]}E{exp.core[1]}" if exp.core else "FP32",
            "quire": exp.quire,
            "optimizer": f"P{exp.optimizer[0]}E{exp.optimizer[1]}" if exp.optimizer else "FP32",
            "loss": f"P{exp.loss[0]}E{exp.loss[1]}" if exp.loss else "FP32",
            "epochs_completed": len(history), "common_epoch": common_epoch,
            "train_samples_per_epoch": int(latest["train_samples"]),
            "test_samples_per_epoch": int(latest["test_samples"]),
            "accuracy_at_common_epoch_pct": float(comparable[-1]["test_accuracy_pct"]),
            "latest_test_accuracy_pct": float(latest["test_accuracy_pct"]),
            "best_test_accuracy_pct": float(best["test_accuracy_pct"]),
            "best_epoch": int(best["epoch"]),
            "test_accuracy_epoch_10_pct": float(history[9]["test_accuracy_pct"]) if len(history) >= 10 else None,
            "test_accuracy_epoch_50_pct": float(history[49]["test_accuracy_pct"]) if len(history) >= 50 else None,
            "test_accuracy_epoch_100_pct": float(history[99]["test_accuracy_pct"]) if len(history) >= 100 else None,
            "paper_test_accuracy_pct_at_epoch_10": exp.paper_accuracy_pct,
            "difference_vs_paper_pp_at_epoch_10": (
                round(float(history[9]["test_accuracy_pct"]) - exp.paper_accuracy_pct, 4)
                if len(history) >= 10 and
                (latest["train_samples"], latest["test_samples"]) == ("60000", "10000") else None
            ),
            "train_seconds_per_epoch": train_secs / common_epoch,
            "train_samples_per_second": train_samples / train_secs,
            "test_seconds_per_epoch": test_secs / common_epoch,
            "test_samples_per_second": test_samples / test_secs,
            "peak_rss_mib": rss / 2**20,
            "gpu_count": int(latest.get("gpu_count") or 0),
            "gpu_devices": " / ".join(final.get("gpu_names", [])),
            "gpu0_pool_peak_mib": max(int(row.get("gpu0_pool_bytes") or 0) for row in comparable) / 2**20,
            "gpu1_pool_peak_mib": max(int(row.get("gpu1_pool_bytes") or 0) for row in comparable) / 2**20,
            "inference_payload_bytes": final.get("packed_inference_bytes"),
            "master_bytes_if_packed": final.get("packed_master_bytes"),
            "checkpoint_bytes": final.get("checkpoint_bytes"),
            "parameters": final.get("parameters"),
        })
    baseline = next((row for row in cases if row["variant"] == "FP32"), None)
    for row in cases:
        row["accuracy_delta_vs_fp32_pp"] = (
            round(row["accuracy_at_common_epoch_pct"] - baseline["accuracy_at_common_epoch_pct"], 4)
            if baseline else None
        )
        for measure, ratio in (
            ("train_samples_per_second", "train_speed_ratio_vs_fp32"),
            ("test_samples_per_second", "test_speed_ratio_vs_fp32"),
            ("inference_payload_bytes", "inference_payload_ratio_vs_fp32"),
        ):
            row[ratio] = row[measure] / baseline[measure] if baseline and row[measure] and baseline[measure] else None
    write_csv(out / "comparison.csv", cases)


def status(out, **values):
    values["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    temp = out / "run_status.tmp"
    temp.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(out / "run_status.json")


def acquire_lock(out):
    lock = out / ".run.lock"
    try:
        with lock.open("x", encoding="utf-8") as lockfile:
            lockfile.write(str(os.getpid()))
    except FileExistsError:
        holder = lock.read_text(encoding="utf-8").strip()
        if not holder.isdigit() or psutil.pid_exists(int(holder)):
            raise RuntimeError(f"Another run is writing to {out}. See {lock}")
        lock.unlink()
        return acquire_lock(out)
    return lock


def run_suite(out, variants, epochs, hours, threads, seed, train_limit, test_limit,
              stage_first, backend="upstream"):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(out)
    deadline = time.time() + hours * 3600 if hours else 0
    errors = {}
    stage_targets = (1, epochs) if stage_first and epochs > 1 else (epochs,)
    environment = {**os.environ, "OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0",
                   "PYTHONIOENCODING": "utf-8"}
    meta = {"variants": variants, "target_epochs": epochs, "hours": hours, "threads": threads,
            "backend": backend,
            "seed": seed, "pid": os.getpid(), "train_limit": train_limit, "test_limit": test_limit}
    log_path = out / "progress.log"
    try:
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            for stage in stage_targets:
                for key in variants:
                    if deadline and time.time() >= deadline:
                        break
                    completed = len(load_epochs(out / key))
                    final_path = out / key / "final.json"
                    if final_path.is_file():
                        prior = json.loads(final_path.read_text(encoding="utf-8"))
                        comparable = (prior.get("backend", "fast"), prior["seed"], prior["threads"],
                                      prior["train_limit"], prior["test_limit"])
                        if comparable != (backend, seed, threads, train_limit, test_limit):
                            raise ValueError(f"Use a different output directory for this protocol: {out}")
                    if key in errors or (completed >= stage and (out / key / "final.json").exists()):
                        continue
                    status(out, **meta, state="running", current=key, stage_target=stage, errors=errors)
                    command = [
                        sys.executable, "-u", str(ROOT / "train_one.py"), "--variant", key,
                        "--out", str(out), "--epochs", str(stage), "--threads", str(threads),
                        "--seed", str(seed), "--train-limit", str(train_limit), "--test-limit", str(test_limit),
                        "--deadline", str(deadline), "--backend", backend,
                    ]
                    print(f"{key} | target {stage} epoch(s)", flush=True)
                    print(f"{datetime.now().isoformat(timespec='seconds')} | {key} | target {stage}", file=log)
                    with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                          errors="replace") as process:
                        for line in process.stdout:
                            log.write(line)
                            print(line, end="", flush=True)
                            export_csvs(out)
                        returncode = process.wait()
                    if returncode:
                        errors[key] = returncode
                    export_csvs(out)
        counts = {key: len(load_epochs(out / key)) for key in variants}
        finished = all(counts[key] == epochs and (out / key / "final.json").exists() for key in variants)
        state = "complete" if finished else "failed" if errors else "time_limit"
        status(out, **meta, state=state, epochs_completed=counts, errors=errors)
        if errors:
            raise RuntimeError(f"Run status {state}. See {log_path}")
        if not finished:
            print(f"Time budget reached. Saved completed epochs in {out}", flush=True)
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="all")
    parser.add_argument("--variants", nargs="+", choices=EXPERIMENTS)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=PAPER_EPOCHS)
    parser.add_argument("--hours", type=float, default=HOURS)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--single-stage", action="store_true")
    parser.add_argument("--refresh-only", action="store_true")
    parser.add_argument("--backend", choices=("upstream", "fast"), default="upstream")
    args = parser.parse_args()
    if args.refresh_only:
        export_csvs(args.out)
        return
    if args.epochs < 1 or args.threads < 1 or min(args.hours, args.train_limit, args.test_limit) < 0:
        parser.error("Epochs and threads must be positive. Limits must be nonnegative.")
    try:
        run_suite(args.out, args.variants or GROUPS[args.group], args.epochs, args.hours,
                  args.threads, args.seed, args.train_limit, args.test_limit,
                  not args.single_stage, backend=args.backend)
    finally:
        if (args.out / "comparison.csv").is_file():
            from report import export_report

            export_report(args.out)


if __name__ == "__main__":
    main()
