"""Assemble independently completed runs into paired, slide-ready results."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile
import csv
import io
import json

import numpy as np

from cifar_data import CLASSES
from diagnostics import paired_delta
from experiment import FULL_COUNTS, LAYER_ENGINE, PAPER_POSIT, RECIPE, atomic_file, write_csv, write_json
from scaled_posit import codec


REPORT_FILES = {"metrics.json", "curve70.csv", "val_predictions.csv", "test_predictions.csv", "diagnostics.json",
                "quantization.csv", "optimizer_updates.csv", "group_ablation.csv", "epoch1_val_predictions.csv",
                "model_fp32.npz", "model_packed.npz", "fp32_tensor_probe.npz"}
FORM_ORDER = {"FP32": 0, PAPER_POSIT: 1}
MIB = 1024**2


def csv_rows(text):
    return list(csv.DictReader(io.StringIO(text))) if text else []


def directory_cases(root):
    for path in sorted(root.rglob("metrics.json")):
        if path.parent.name in FORM_ORDER:
            files = {item.name: item.read_bytes() for item in path.parent.iterdir()
                     if item.is_file() and item.name in REPORT_FILES}
            yield str(path), files


def archive_cases(path):
    with ZipFile(path) as archive:
        entries = {name: PurePosixPath(name) for name in archive.namelist()}
        parents = {item.parent for item in entries.values() if item.name == "metrics.json" and item.parent.name in FORM_ORDER}
        for parent in sorted(parents):
            files = {item.name: archive.read(name) for name, item in entries.items()
                     if item.parent == parent and item.name in REPORT_FILES}
            yield f"{path}!{parent}", files


def collect_cases(paths, expected_epochs, require_full=False):
    grouped = defaultdict(dict)
    for path in paths:
        path = Path(path)
        if path.is_file() and is_zipfile(path):
            candidates = archive_cases(path)
        elif path.is_dir():
            candidates = (*directory_cases(path), *(entry for z in sorted(path.rglob("slide_bundle.zip")) for entry in archive_cases(z)))
        else:
            raise FileNotFoundError(f"Expected a results folder or a slide_bundle.zip: {path}")
        for origin, raw in candidates:
            metrics = json.loads(raw["metrics.json"])
            signature = metrics.get("signature", {})
            if signature.get("recipe") != RECIPE:
                continue
            name = metrics["format_wa"]
            if name not in FORM_ORDER:
                continue
            if signature["options"]["epochs"] != expected_epochs or metrics["epochs_completed"] != expected_epochs:
                continue
            if require_full and (tuple(metrics.get("used_counts", ())) != FULL_COUNTS or signature["options"]["width"] != 64):
                continue
            common = {key: signature[key] for key in ("recipe", "split", "options")}
            branch = metrics.get("warmup_sha256") if name == "FP32" else signature.get("warmup_sha256")
            if require_full and not branch:
                continue
            common["warmup_sha256"] = branch
            group_key = sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()[:16]
            existing = grouped[group_key].get(name)
            if existing and existing["raw"]["metrics.json"] != raw["metrics.json"]:
                raise ValueError(f"Two different runs match {name} and group {group_key}. Choose BUNDLE_PATHS explicitly. "
                                 f"Sources: {existing['origin']} and {origin}")
            if existing:
                existing["raw"].update(raw)
            else:
                grouped[group_key][name] = {"origin": origin, "metrics": metrics, "raw": raw}
    for cases in grouped.values():
        for run in cases.values():
            raw = run.pop("raw")
            run["weights"] = raw.pop("model_fp32.npz", None)
            run["packed"] = raw.pop("model_packed.npz", None)
            run["tensor_probe"] = raw.pop("fp32_tensor_probe.npz", None)
            run["files"] = {name: text.decode("utf-8-sig") for name, text in raw.items()}
    return grouped


def match_predictions(reference, candidate, expected_count):
    a = {row["image"]: row for row in reference}
    b = {row["image"]: row for row in candidate}
    if len(a) != expected_count or len(a) != len(reference) or len(b) != len(candidate) or a.keys() != b.keys():
        raise ValueError("FP32 and Posit predictions must have the same unique image keys and expected count.")
    for key, ref in a.items():
        if ref["label"] != b[key]["label"]:
            raise ValueError(f"Label mismatch for {key}.")
    return [(a[key], b[key]) for key in a]


def paired_rows(rows):
    return paired_delta({"correct_by_image": [bool(int(a["correct"])) for a, _ in rows]},
                        {"correct_by_image": [bool(int(b["correct"])) for _, b in rows]})


def class_deltas(name, pairs):
    rows = []
    for label, class_name in enumerate(CLASSES):
        subset = [(a, b) for a, b in pairs if int(a["label"]) == label]
        size = len(subset)
        fp_correct = sum(int(a["correct"]) for a, _ in subset)
        posit_correct = sum(int(b["correct"]) for _, b in subset)
        rows.append(dict(case=name, label=class_name, images=size, fp32_correct=fp_correct, posit_correct=posit_correct,
                         delta_pp=100 * (posit_correct - fp_correct) / size if size else None))
    return rows


def prediction_examples(name, pairs, amount=5):
    wrong = [(a, b) for a, b in pairs if a["correct"] == "1" and b["correct"] == "0"]
    wrong.sort(key=lambda case: (-float(case[0]["margin"]), case[0]["image"]))
    return [dict(case=name, image=a["image"], label=CLASSES[int(a["label"])], fp32=CLASSES[int(a["predicted"])],
                 posit=CLASSES[int(b["predicted"])], fp32_logit_margin=a["margin"], posit_logit_margin=b["margin"],
                 posit_all_equal=b["all_equal"]) for a, b in wrong[:amount]]


def measure_rtz(reference, fmt_name, power):
    original = np.abs(reference.astype(np.float64))
    fmt = codec(fmt_name)
    levels = np.ldexp(fmt.levels.astype(np.float64), -fmt.shift)
    normalized = np.ldexp(original, -power)
    index = np.searchsorted(levels, normalized, side="right") - 1
    restored = np.ldexp(levels[index], power)
    residual = original - restored
    count = int(np.count_nonzero(original))
    energy, noise = float(original @ original), float(residual @ residual)
    lost = int(np.count_nonzero((original != 0) & (index == 0)))
    clipped = int(np.count_nonzero(normalized > levels[-1]))
    return dict(sampled=len(original), input_nonzero=count, scale_minpos=float(np.ldexp(levels[1], power)),
                scale_maxpos=float(np.ldexp(levels[-1], power)), underflow=lost, clipped=clipped,
                underflow_pct=100 * lost / count if count else None, signal_square=energy, error_square=noise,
                relative_l2=float(np.sqrt(noise / energy)) if energy else None,
                sqnr_db=float(10 * np.log10(energy / noise)) if energy and noise else None)


def fp32_weight_probe(baseline, cases):
    """Measure format error on exactly the same sampled, trained FP32 weights."""
    if baseline["weights"] is None:
        return []
    result = []
    with np.load(io.BytesIO(baseline["weights"]), allow_pickle=False) as model:
        for key in sorted(model.files):
            if not key.endswith(".weight"):
                continue
            weights = model[key]
            if weights.ndim not in (2, 4):
                continue
            if weights.dtype != np.float32:
                raise ValueError(f"Expected FP32 weight data for {key}.")
            if weights.ndim == 4:
                weights = weights.transpose(0, 2, 3, 1)
            flat = weights.reshape(-1)
            stride = max(1, (len(flat) + 8191) // 8192)
            original = flat[::stride]
            for name, run in sorted(cases.items(), key=lambda item: FORM_ORDER[item[0]]):
                if name == "FP32":
                    continue
                calibrated_power = run["metrics"]["signature"]["scales"].get(f"W/{key}", 0)
                for mode, power in (("unscaled", 0), ("posit_calibration_scale", calibrated_power)):
                    result.append(dict(case=name, layer=key, mode=mode, scale_exp=power,
                                       **measure_rtz(original, name, power)))
    return result


def fp32_component_probe(baseline, cases):
    if baseline["tensor_probe"] is None:
        return []
    rows = []
    with np.load(io.BytesIO(baseline["tensor_probe"]), allow_pickle=False) as probe:
        for key in sorted(set(probe.files) - {"metadata"}):
            original = probe[key]
            role, _ = key.split("/", 1)
            for name, run in sorted(cases.items(), key=lambda item: FORM_ORDER[item[0]]):
                if name == "FP32":
                    continue
                fmt = run["metrics"]["format_ge"] if role in {"G", "E"} else name
                scales = run["metrics"]["signature"]["scales"]
                for mode, power in (("unscaled", 0), ("posit_calibration_scale", scales.get(key, 0))):
                    rows.append(dict(case=name, tensor=key, role=role, format=fmt, mode=mode, scale_exp=power,
                                     scale_observed=int(key in scales), **measure_rtz(original, fmt, power)))
    return rows


def component_ranking(weights, probes):
    merged = defaultdict(list)
    for row in weights + probes:
        key = (row.get("role", "W"), row["case"], row.get("format", row["case"]), row["mode"])
        merged[key].append(row)
    result = []
    for (role, case, fmt, mode), rows in merged.items():
        energy = sum(row["signal_square"] for row in rows)
        error = sum(row["error_square"] for row in rows)
        count = sum(row["input_nonzero"] for row in rows)
        result.append(dict(role=role, case=case, format=fmt, mode=mode, tensors=len(rows),
                           sampled=sum(row["sampled"] for row in rows), input_nonzero=count,
                           relative_l2=float(np.sqrt(error / energy)) if energy else None,
                           underflow_pct=100 * sum(row["underflow"] for row in rows) / count if count else None,
                           clipped_pct=100 * sum(row["clipped"] for row in rows) / count if count else None))
    return sorted(result, key=lambda row: (row["role"], row["mode"], row["relative_l2"] is None,
                                           row["relative_l2"] or 0, FORM_ORDER[row["case"]]))


def cause_rows(name, run, comparison):
    file = run["files"].get("diagnostics.json")
    difference = comparison["delta_pp"]
    rows = [dict(case=name, item="paired_test", scope="same test images", message=
                 f"Δ top-1 {difference:+.2f} đpt, mất {comparison['lost']} ảnh đúng, thêm {comparison['gained']} ảnh đúng, "
                 f"p ghép cặp={comparison['paired_p_value']:.4g}.")]
    if difference < 0:
        if comparison["paired_p_value"] > 0.05:
            rows.append(dict(case=name, item="weak_test_gap", scope="same test images",
                             message="Mức giảm quan sát trên test có độ bất định cao theo phép so sánh ghép cặp.") )
        if not file:
            rows.append(dict(case=name, item="diagnostic_missing", scope="checkpoint evidence",
                             message="Ca này cần diagnostics.json để xác định lớp hoặc giai đoạn gây mất tín hiệu."))
    if not file:
        return rows
    diag = json.loads(file)
    for item in diag["findings"]:
        rows.append(dict(case=name, item=item["code"], scope="same validation probe / checkpoint clone", message=item["message"]))
    if delta := diag.get("warmup_to_transferred"):
        keys = diag["diagnostic_image_keys"]
        rows.append(dict(case=name, item="fp32_warmup_to_target_posit", scope=f"{len(keys)} same validation images", message=
                         f"Chuyển trực tiếp từ FP32 epoch 1 sang {name} làm top‑1 đổi {delta['delta_pp']:+.2f} đpt, "
                         f"mất {delta['lost']} ảnh đúng, thêm {delta['gained']} ảnh đúng."))
    ablation = [row for row in diag.get("group_ablation", []) if row["group"] != "original"]
    recovered = max(ablation, key=lambda row: row["delta_pp"], default=None)
    if recovered and recovered["delta_pp"] > 0:
        marker = "Có tín hiệu sau hiệu chỉnh" if recovered["paired_p_value"] <= 0.05 / len(ablation) else "Tín hiệu trên mẫu"
        rows.append(dict(case=name, item="activation_group", scope=f"{recovered['samples']} validation images", message=
                         f"{marker} khi tăng activation của {recovered['group']} lên Posit16a. "
                         f"Top‑1 đổi {recovered['delta_pp']:+.2f} đpt; p={recovered['paired_p_value']:.4g}. "
                         "Dùng cùng trọng số đã học."))
    return rows


def summary_row(run, fp32):
    m, b = run["metrics"], fp32["metrics"]
    inv, test = m["inventory"], m["test"]
    return dict(case=m["format_wa"], weight_format=m["format_wa"], grad_format=m["format_ge"],
                epochs=m["epochs_completed"], best_epoch=m["best_epoch"], val_top1_pct=m["validation"]["top1_pct"],
                test_top1_pct=test["top1_pct"], delta_test_pp=test["top1_pct"] - b["test"]["top1_pct"],
                test_macro_f1_pct=test["macro_f1_pct"], test_loss=test["mean_loss"], test_images=test["samples"],
                artifact_mib=inv["model_artifact_bytes"] / MIB, payload_mib=inv["packed_payload_bytes"] / MIB,
                weights_container_mib=inv["weight_container_bytes"] / MIB,
                momentum_mib=inv["momentum_container_bytes"] / MIB if inv["momentum_container_bytes"] is not None else None,
                weight_gradient_estimate_mib=inv["weight_gradient_bytes_estimate"] / MIB,
                train_rss_session_mib=inv["train_rss_session_bytes"] / MIB if inv["train_rss_session_bytes"] is not None else None,
                inference_rss_session_mib=inv["inference_rss_session_bytes"] / MIB if inv["inference_rss_session_bytes"] is not None else None,
                cuda_train_peak_mib=inv["cuda_train_peak_bytes"] / MIB if inv["cuda_train_peak_bytes"] is not None else None,
                train_seconds=m["train_seconds"], p50_batch_ms=test["p50_batch_ms"], p95_batch_ms=test["p95_batch_ms"],
                backend=m["backend"], device=m["device"])


def plot_group(folder, summary, curves, weights, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [row["case"] for row in summary]
    loc = list(range(len(names)))
    colors = ["#223b5a" if name == "FP32" else "#13786c" for name in names]
    for col, fname, ylabel in (("test_top1_pct", "6A_test_top1.png", "Test top-1 (%)"),
                              ("artifact_mib", "6B_model_artifact.png", "Model export (MiB)")):
        fig, ax = plt.subplots(figsize=(12, 5))
        bars = ax.bar(loc, [row[col] for row in summary], color=colors)
        ax.set_xticks(loc, names, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col == "test_top1_pct":
            ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / fname, dpi=170)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 6))
    for name in names:
        active = [row for row in curves if row["case"] == name and row["val_top1_pct"] != ""]
        if active:
            ax.plot([int(row["epoch"]) for row in active], [float(row["val_top1_pct"]) for row in active], label=name)
    ax.set(xlabel="Epoch", ylabel="Validation top-1 (%)", ylim=(0, 100), title=title)
    ax.legend(ncol=4)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder / "6B_learning_curves.png", dpi=170)
    plt.close(fig)
    if weights:
        formats = [name for name in names if name != "FP32"]
        fig, ax = plt.subplots(figsize=(12, 5))
        for index, (mode, label, color) in enumerate((("unscaled", "Scale 1", "#b45931"),
                                                       ("posit_calibration_scale", "Calibrated scale", "#13786c"))):
            combined = defaultdict(lambda: [0, 0])
            for row in weights:
                if row["mode"] == mode:
                    pair = combined[row["case"]]
                    pair[0] += row["underflow"]
                    pair[1] += row["input_nonzero"]
            points = [100 * combined[name][0] / combined[name][1] if combined[name][1] else 0 for name in formats]
            ax.bar([i + (index - 0.5) * 0.35 for i in range(len(formats))], points, width=.35, label=label, color=color)
        ax.set_xticks(list(range(len(formats))), formats, rotation=25, ha="right")
        ax.set(ylabel="Nonzero FP32 weight samples rounded to zero (%)", ylim=(0, 100), title=title)
        ax.legend()
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        fig.savefig(folder / "6C_fp32_weight_underflow.png", dpi=170)
        plt.close(fig)


def collect_one_group(group_key, cases, output):
    if "FP32" not in cases:
        print(f"{group_key} | needs compatible FP32 to compare", flush=True)
        return None
    baseline = cases["FP32"]
    folder = output / group_key
    fp_test = csv_rows(baseline["files"].get("test_predictions.csv"))
    fp_val = csv_rows(baseline["files"].get("val_predictions.csv"))
    if len(fp_test) != baseline["metrics"]["test"]["samples"]:
        raise ValueError("FP32 output is missing aligned test_predictions.csv.")
    if len(fp_val) != baseline["metrics"]["validation"]["samples"]:
        raise ValueError("FP32 output is missing aligned val_predictions.csv.")
    summary, curves = [], []
    class_rows, examples, explanations = [], [], []
    quant, groups, sgd, sigma = [], [], [], []
    for name in sorted(cases, key=FORM_ORDER.get):
        run = cases[name]
        summary.append(summary_row(run, baseline))
        case_curves = csv_rows(run["files"].get("curve70.csv"))
        if [int(row["epoch"]) for row in case_curves] != list(range(1, run["metrics"]["epochs_completed"] + 1)):
            raise ValueError(f"Incomplete epoch history for {name}.")
        curves.extend({"case": name, **row} for row in case_curves)
        if name == "FP32":
            continue
        test_pairs = match_predictions(fp_test, csv_rows(run["files"].get("test_predictions.csv")), len(fp_test))
        val_pairs = match_predictions(fp_val, csv_rows(run["files"].get("val_predictions.csv")), len(fp_val))
        pair_result = paired_rows(test_pairs)
        summary[-1].update(paired_lost=pair_result["lost"], paired_gained=pair_result["gained"],
                           paired_p_value=pair_result["paired_p_value"], delta_val_pp=paired_rows(val_pairs)["delta_pp"])
        per_class = class_deltas(name, test_pairs)
        class_rows.extend(per_class)
        examples.extend(prediction_examples(name, test_pairs))
        explanations.extend(cause_rows(name, run, pair_result))
        affected = sorted((row for row in per_class if row["delta_pp"] is not None and row["delta_pp"] < 0),
                          key=lambda row: row["delta_pp"])[:3]
        if pair_result["delta_pp"] < 0 and affected:
            classes_text = ", ".join(f"{row['label']} {row['delta_pp']:+.2f} đpt" for row in affected)
            explanations.append(dict(case=name, item="class_losses", scope="same test images",
                                     message=f"Các lớp giảm mạnh nhất gồm {classes_text}."))
        quant.extend({"case": name, **row} for row in csv_rows(run["files"].get("quantization.csv")))
        groups.extend({"case": name, **row} for row in csv_rows(run["files"].get("group_ablation.csv")))
        sgd.extend({"case": name, **row} for row in csv_rows(run["files"].get("optimizer_updates.csv")))
        if diagnostic := run["files"].get("diagnostics.json"):
            for row in json.loads(diagnostic).get("sigma_sweep", []):
                sigma.append({"case": name, **{key: row[key] for key in
                             ("sigma", "samples", "top1_pct", "all_equal_logits", "mean_loss")}})

    write_csv(folder / "6A_accuracy_storage.csv", summary,
              [*summary[0], "delta_val_pp", "paired_lost", "paired_gained", "paired_p_value"])
    write_csv(folder / "6B_curves.csv", curves, list(curves[0]))
    for dirname, data in (("6C_by_class.csv", class_rows), ("6C_examples.csv", examples), ("6C_findings.csv", explanations),
                          ("6C_quantization.csv", quant), ("6C_group_ablation.csv", groups),
                          ("6C_optimizer_updates.csv", sgd), ("6C_sigma_ablation.csv", sigma)):
        if data:
            write_csv(folder / dirname, data, list(data[0]))
    if not examples:
        write_csv(folder / "6C_examples.csv", [], ["case", "image", "label", "fp32", "posit",
                  "fp32_logit_margin", "posit_logit_margin", "posit_all_equal"])
    weights = fp32_weight_probe(baseline, cases)
    component_probe = fp32_component_probe(baseline, cases)
    ranking = component_ranking(weights, component_probe)
    if weights:
        write_csv(folder / "6C_fp32_weight_probe.csv", weights, list(weights[0]))
    if component_probe:
        write_csv(folder / "6C_fp32_activation_gradient_probe.csv", component_probe, list(component_probe[0]))
    if ranking:
        write_csv(folder / "6C_component_ranking.csv", ranking, list(ranking[0]))
    first = baseline["metrics"]
    q = first["signature"]["options"]
    counts = "/".join(map(str, first["used_counts"]))
    title = f"CIFAR-10 | {q['epochs']} epochs | Train / val / test {counts} | Width {q['width']} | Batch {q['batch_size']}"
    plot_group(folder, summary, curves, weights, title)
    missing = [name for name in FORM_ORDER if name not in cases]
    manifest = dict(group=group_key, counts=first["used_counts"], split=first["signature"]["split"],
                    settings=first["signature"]["options"], warmup_sha256=first.get("warmup_sha256"),
                    cases=list(cases), missing=missing,
                    sources={name: case["origin"] for name, case in cases.items()})
    write_json(folder / "manifest.json", manifest)
    lines = [f"# Phần 6 · CIFAR‑10 · {q['epochs']} epoch", "",
             f"ResNet‑18 chiều rộng {q['width']}, seed {q['seed']}, batch {q['batch_size']}. "
             f"Train / validation / test {first['used_counts']}. Dữ liệu CIFAR‑10 {first['data']}.", "",
             "## 6A · Kết quả so với FP32", "", "| Ca | Val top‑1 | Test top‑1 | Macro‑F1 | Δ test so FP32 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {row['case']} | {row['val_top1_pct']:.2f}% | {row['test_top1_pct']:.2f}% | "
                 f"{row['test_macro_f1_pct']:.2f}% | {row['delta_test_pp']:+.2f} đpt |" for row in summary)
    majority = max(sum(int(row["label"]) == label for row in fp_test) for label in range(len(CLASSES)))
    baseline_above = first["test"]["top1_pct"] - 100 * majority / len(fp_test)
    if baseline_above <= 5:
        lines.extend(["", f"FP32 cao hơn mốc dự đoán lớp phổ biến nhất {baseline_above:.2f} đpt trên test. "
                      "Đọc cả đường train/validation và cỡ mẫu khi diễn giải mức điểm của nhóm này."])
    lines.extend(["", "## 6B · Hội tụ và bộ nhớ", "",
                  "Dùng `6B_learning_curves.png` và `6B_model_artifact.png`. Dung lượng là tệp xuất thật. "
                  "RSS theo phiên, VRAM và độ trễ theo batch được ghi cùng thiết bị trong bảng CSV.", ""])
    if any(row["backend"] == LAYER_ENGINE for row in summary):
        lines.extend([
            "Posit theo lớp lưu model dưới dạng mã đóng gói. Khi chạy, kernel PyTorch dùng bộ đệm và phép tính FP32. "
            "CSV ghi riêng dung lượng tệp, byte tensor đang giữ và RAM/VRAM đo được.", ""])
    lines.extend(["## 6C · Truy nguyên khi điểm thấp hơn FP32", ""])
    for row in summary:
        if row["delta_test_pp"] < 0:
            evidence = [line["message"] for line in explanations if line["case"] == row["case"]]
            lines.extend([f"### {row['case']}", *[f"- {line}" for line in evidence], ""])
    if weights:
        lines.extend(["", "`6C_fp32_weight_probe.csv` đo mất tín hiệu khi áp từng codec vào đúng trọng số Conv/Linear "
                      "của baseline FP32 đã học. Bảng gồm scale 1 và scale thu từ calibration của từng ca Posit."])
    if ranking:
        lines.extend(["", "## Sai số lượng tử hóa theo vai trò tensor", "",
                      "Đo relative L2 trên cùng tensor FP32, với scale lấy từ warm-up. "
                      "CSV ghi thêm kết quả với scale 1 để đo ảnh hưởng của scale theo lớp.", "",
                      "| Phần | Ca | Số học | Relative L2 | Underflow |", "| --- | --- | --- | ---: | ---: |"])
        labels = {"W": "Trọng số", "A": "Activation", "G": "Gradient trọng số", "E": "Sai số truyền ngược"}
        for role, label in labels.items():
            best = next((row for row in ranking if row["role"] == role and row["mode"] == "posit_calibration_scale"
                         and row["relative_l2"] is not None), None)
            if best:
                lines.append(f"| {label} | {best['case']} | {best['format']} | {best['relative_l2']:.4g} | "
                             f"{best['underflow_pct']:.2f}% |")
    posit_only = [row for row in summary if row["case"] != "FP32"]
    if posit_only:
        posit = posit_only[0]
        lines.extend(["", "## Kết quả tốt theo mục tiêu", "",
                      f"- {posit['case']} đạt {posit['test_top1_pct']:.2f}% test top‑1, "
                      f"chênh {posit['delta_test_pp']:+.2f} đpt so với FP32.",
                      f"- Tệp model Posit {posit['artifact_mib']:.3f} MiB so với {summary[0]['artifact_mib']:.3f} MiB của FP32.",
                      "- Phép đo forward trên cùng máy nằm trong phần benchmark. Bảng thời gian huấn luyện ghi theo thiết bị thực chạy."])
        tradeoffs, best_accuracy = [], -1.0
        tradeoff_columns = ["case", "artifact_mib", "test_top1_pct", "delta_test_pp"]
        for row in sorted(summary, key=lambda row: (row["artifact_mib"], -row["test_top1_pct"])):
            if row["test_top1_pct"] > best_accuracy:
                tradeoffs.append({column: row[column] for column in tradeoff_columns})
                best_accuracy = row["test_top1_pct"]
        write_csv(folder / "6A_accuracy_size_tradeoff.csv", tradeoffs, tradeoff_columns)
    if missing:
        lines.extend(["", f"Các ca còn thiếu ở nhóm chạy này gồm {', '.join(missing)}."])
    atomic_file(folder / "Noi_dung_phan_6.md", lambda file: file.write_text("\n".join(lines) + "\n", encoding="utf-8"))
    return folder


def make_slide_pack(paths, output, expected_epochs=70, require_full=False):
    grouped = collect_cases(paths, expected_epochs, require_full=require_full)
    ready = []
    for key, cases in sorted(grouped.items()):
        if require_full and set(cases) != set(FORM_ORDER):
            print(f"{key} | missing {', '.join(name for name in FORM_ORDER if name not in cases)}", flush=True)
            continue
        if (folder := collect_one_group(key, cases, Path(output))) is not None:
            ready.append(folder)
    if not ready:
        raise FileNotFoundError(f"Attach matching completed FP32 and {PAPER_POSIT} slide_bundle.zip files for {expected_epochs} epochs.")
    return ready
