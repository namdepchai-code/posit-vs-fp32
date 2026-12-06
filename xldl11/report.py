"""Export the Fashion-MNIST accuracy, speed and memory comparison."""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from study_config import CLASSES, EXPERIMENTS, PAPER_EPOCHS


def paper_table():
    def notation(spec):
        return f"P{spec[0]}E{spec[1]}" if spec else "FP32"

    return pd.DataFrame([
        {"Cấu hình": exp.key, "Nhóm": exp.group, "Quire": exp.quire,
         "Forward/backward/gradient": notation(exp.core), "Optimizer": notation(exp.optimizer),
         "Loss": notation(exp.loss), "Accuracy bài báo (%)": exp.paper_accuracy_pct}
        for exp in EXPERIMENTS.values()
    ])


def result_tables(out):
    out = Path(out)
    names = ("comparison", "epochs_all")
    return tuple(pd.read_csv(out / f"{name}.csv") if (out / f"{name}.csv").exists()
                 else pd.DataFrame() for name in names)


def confusion_tables(out, comparison):
    class_rows = []
    matrix_rows = []
    for exp in comparison.itertuples(index=False):
        directory = out / exp.variant
        path = directory / "confusion.csv"
        final_path = directory / "final.json"
        if not path.is_file() or not final_path.is_file():
            continue
        final = json.loads(final_path.read_text(encoding="utf-8"))
        if final["epochs"] != exp.epochs_completed:
            continue
        matrix = pd.read_csv(path).iloc[:, 1:].to_numpy(dtype=np.int64)
        for i, cls in enumerate(CLASSES):
            true_positive = int(matrix[i, i])
            support = int(matrix[i].sum())
            predicted = int(matrix[:, i].sum())
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support if support else 0.0
            class_rows.append({
                "variant": exp.variant, "epoch": final["epochs"], "class": cls, "support": support,
                "predicted": predicted, "correct": true_positive, "precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            })
            matrix_rows.extend(
                {"variant": exp.variant, "epoch": final["epochs"], "true": cls,
                 "predicted": other, "count": int(matrix[i, j])}
                for j, other in enumerate(CLASSES)
            )
    return pd.DataFrame(class_rows), pd.DataFrame(matrix_rows)


def save_figure(figure, path):
    temporary = path.with_name(f"{path.stem}.{os.getpid()}{path.suffix}")
    figure.savefig(temporary, dpi=170, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(path)


def plot_learning(history, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8), sharex="col", layout="constrained")
    colors = dict(zip(EXPERIMENTS, plt.get_cmap("tab20").colors))
    groups = {"uniform": "Posit đồng nhất", "quire": "Posit + quire", "mixed": "Posit hỗn hợp + quire"}
    for col, (group, title) in enumerate(groups.items()):
        keys = ["FP32", *(exp.key for exp in EXPERIMENTS.values() if exp.group == group)]
        for key in keys:
            data = history.loc[history["variant"] == key]
            if data.empty:
                continue
            kwargs = {"color": "#1b2334" if key == "FP32" else colors[key], "label": key,
                      "marker": "o", "markersize": 3, "linewidth": 1.6,
                      "linestyle": "--" if key == "FP32" else "-"}
            axes[0, col].plot(data["epoch"], data["test_accuracy_pct"], **kwargs)
            axes[1, col].plot(data["epoch"], data["train_loss"], **kwargs)
        axes[0, col].set_title(title)
        axes[0, col].set_ylim(0, 100)
        axes[1, col].set_xlabel("Epoch")
        for ax in axes[:, col]:
            ax.grid(alpha=0.23)
        if axes[0, col].lines:
            axes[0, col].legend(loc="best", fontsize=8)
    axes[0, 0].set_ylabel("Accuracy test (%)")
    axes[1, 0].set_ylabel("Loss train theo từng cấu hình")
    save_figure(fig, out / "learning.png")


def plot_benchmark(comparison, out):
    has_gpu = comparison["gpu_count"].gt(0).any() if "gpu_count" in comparison else False
    fig, axes = plt.subplots(1, 5 if has_gpu else 4, figsize=(20 if has_gpu else 17, 7.2),
                             sharey=True, layout="constrained")
    fig.suptitle(f"LeNet-5 trên Fashion-MNIST • so sánh đến epoch {comparison['common_epoch'].iloc[0]}")
    y = np.arange(len(comparison))
    color_map = {"baseline": "#25314e", "uniform": "#457b9d", "quire": "#248171", "mixed": "#9c4d96"}
    colors = [color_map[group] for group in comparison["group"]]
    measures = [
        ("train_samples_per_second", 1, "Huấn luyện\nảnh/giây (log)", True),
        ("test_samples_per_second", 1, "Đánh giá\nảnh/giây (log)", True),
        ("peak_rss_mib", 1, "RAM đỉnh\nMiB", False),
        ("inference_payload_bytes", 1024, "Trọng số đóng gói\nKiB", False),
    ]
    if has_gpu:
        comparison = comparison.assign(
            gpu_pool_max_mib=comparison[["gpu0_pool_peak_mib", "gpu1_pool_peak_mib"]].max(axis=1),
        )
        measures.insert(3, ("gpu_pool_max_mib", 1, "Pool lớn nhất mỗi GPU\nMiB", False))
    for ax, (column, divisor, label, log_scale) in zip(axes, measures):
        values = comparison[column] / divisor
        ax.barh(y, values, color=colors)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        if log_scale:
            ax.set_xscale("log")
    axes[0].set_yticks(y, labels=comparison["variant"].tolist())
    axes[0].invert_yaxis()
    save_figure(fig, out / "benchmark.png")


def plot_confusions(matrices, out):
    choices = ("FP32", "O12L10")
    available = [key for key in choices if key in matrices["variant"].values]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(7 * len(available), 6.8),
                             squeeze=False, layout="constrained")
    for ax, key in zip(axes[0], available):
        group = matrices.loc[matrices["variant"] == key]
        data = group["count"].to_numpy().reshape(10, 10)
        totals = data.sum(axis=1, keepdims=True)
        pct = np.divide(data * 100, totals, where=totals != 0, out=np.zeros_like(data, dtype=float))
        image = ax.imshow(pct, vmin=0, vmax=100, cmap="Blues")
        ax.set_xticks(range(10), labels=CLASSES, rotation=55, ha="right")
        ax.set_yticks(range(10), labels=CLASSES)
        ax.set_title(f"{key} · epoch {group['epoch'].iloc[0]}")
        ax.set_xlabel("Lớp dự đoán")
        ax.set_ylabel("Lớp thật")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                        color="white" if pct[i, j] > 50 else "#152947", fontsize=8)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="% trong lớp thật", shrink=0.78)
    save_figure(fig, out / "confusion.png")


def export_report(out):
    out = Path(out)
    comparison, history = result_tables(out)
    if comparison.empty or history.empty:
        return
    classes, matrices = confusion_tables(out, comparison)
    notes = pd.DataFrame([
        ("Accuracy", "Phần trăm dự đoán đúng trên test split. So sánh ở common_epoch."),
        ("Backend", "cuda là mô phỏng GPU. upstream là PositNN gốc. fast là mô phỏng CPU. pytorch là FP32 CPU."),
        ("Train speed", "Số ảnh train / thời gian train, gộp các epoch đến common_epoch."),
        ("Test speed", "Số ảnh test / thời gian đánh giá, bao gồm forward, loss và thống kê dự đoán."),
        ("Peak RSS", "RAM tiến trình theo OS, gồm dữ liệu, mã Python, bảng tra và vùng đệm. MiB = 2^20 byte."),
        ("GPU pool", "Dung lượng CuPy memory pool đã giữ trên mỗi GPU, gồm vùng đang dùng và vùng đệm."
         " Chỉ số này đo pool của tiến trình, không bao gồm bộ nhớ CUDA context và thư viện ngoài pool."),
        ("Inference payload", "Kích thước tệp trọng số nhị phân đã đóng gói, gồm cả bias."),
        ("Master payload", "Dung lượng nếu đóng gói trọng số master ở bitwidth optimizer, chưa tính trạng thái."),
        ("Checkpoint", "Tệp PyTorch dùng tiếp tục huấn luyện, gồm tham số, momentum, định dạng và lịch sử."),
        ("Reference", f"Accuracy trong bài báo tại epoch {PAPER_EPOCHS}. DOI 10.1109/ICASSP39728.2021.9413919."),
    ], columns=["Metric", "Meaning"])
    if not classes.empty:
        classes.to_csv(out / "per_class.csv", index=False, encoding="utf-8-sig")
        matrices.to_csv(out / "confusion_all.csv", index=False, encoding="utf-8-sig")
        plot_confusions(matrices, out)
    plot_learning(history, out)
    plot_benchmark(comparison, out)
    workbook = out / f"PositNN_comparison.{os.getpid()}.xlsx"
    with pd.ExcelWriter(workbook, engine="xlsxwriter") as writer:
        sheets = {
            "So sanh": comparison, "Theo epoch": history, "Theo lop": classes,
            "Ma tran nham lan": matrices, "Bai bao": paper_table(), "Giai thich": notes,
        }
        for sheet, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
            worksheet = writer.sheets[sheet]
            worksheet.freeze_panes(1, 1)
            if not frame.empty:
                worksheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
                for col, name in enumerate(frame.columns):
                    width = max(len(name), frame[name].astype(str).str.len().max())
                    worksheet.set_column(col, col, min(width + 3, 95))
    workbook.replace(out / "PositNN_comparison.xlsx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    export_report(parser.parse_args().out)
