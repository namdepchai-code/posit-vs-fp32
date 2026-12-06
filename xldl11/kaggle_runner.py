"""Kaggle presets and collection of results from separate notebook runs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from report import export_report, result_tables
from run_study import export_csvs
from study_config import GROUPS, SEED


ROOT = Path(__file__).resolve().parent


def train(out, group, backend, profile, epochs, hours, threads):
    if profile not in {"pilot", "full"}:
        raise ValueError("PROFILE phải là pilot hoặc full.")
    pilot = profile == "pilot"
    command = [
        sys.executable, "-u", str(ROOT / "run_study.py"),
        "--out", str(out), "--group", group, "--backend", backend,
        "--epochs", str(1 if pilot else epochs),
        "--hours", str(min(hours, 0.5) if pilot else hours),
        "--threads", str(threads), "--seed", str(SEED),
    ]
    if pilot:
        command.extend(("--train-limit", "64", "--test-limit", "64"))
    subprocess.run(command, cwd=ROOT, check=True)
    return result_tables(out)


def pilot_estimates(history, group, epochs):
    if history.empty:
        return pd.DataFrame()
    first = history.loc[history["epoch"].eq(1) & history["variant"].isin(GROUPS[group])].copy()
    first["ước tính giờ / epoch"] = (
        60_000 * first["train_seconds"] / first["train_samples"] +
        10_000 * first["test_seconds"] / first["test_samples"]
    ) / 3600
    first[f"ước tính giờ / {epochs} epoch"] = epochs * first["ước tính giờ / epoch"]
    return first[["variant", "backend", "ước tính giờ / epoch",
                  f"ước tính giờ / {epochs} epoch"]].round(3)


def collect_runs(sources, out, backend, profile):
    """Collect final per-variant artifacts from matching work or input folders."""
    unique = {}
    protocol = None
    for root in map(Path, sources):
        if not root.is_dir():
            continue
        for file in root.rglob("final.json"):
            if not (file.parent / "epochs.csv").is_file():
                continue
            row = json.loads(file.read_text(encoding="utf-8"))
            if row.get("backend", "fast") != backend or row.get("variant") not in GROUPS["all"]:
                continue
            if row["is_full_dataset"] != (profile == "full"):
                continue
            current = (row["seed"], row["threads"], row["train_limit"], row["test_limit"])
            if protocol is None:
                protocol = current
            if current != protocol:
                raise ValueError("Các kết quả có seed, số luồng hoặc giới hạn dữ liệu khác nhau.")
            key = row["variant"]
            if key not in unique or row["epochs"] > unique[key][0]:
                unique[key] = (row["epochs"], file.parent)
    if not unique:
        return pd.DataFrame(), pd.DataFrame()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for variant, (epochs, source) in unique.items():
        target = out / variant
        if (target / "final.json").is_file():
            current = json.loads((target / "final.json").read_text(encoding="utf-8"))
            if current["epochs"] >= epochs:
                continue
        for path in source.iterdir():
            if path.is_file() and (path.suffix in {".json", ".csv", ".bin"}):
                target.mkdir(exist_ok=True)
                shutil.copy2(path, target / path.name)
    export_csvs(out)
    export_report(out)
    return result_tables(out)
