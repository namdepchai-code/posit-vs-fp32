"""Read-only Posit precision probes and evidence for interpreting low accuracy."""

from collections import Counter
from math import comb, log10, sqrt as real_sqrt

import numpy as np

from posit_codec import integer_array, multiply_integer
from scaled_posit import codec


TRACE_COLUMNS = ["probe", "tensor", "role", "format", "log2_scale", "sampled", "input_nonzero",
                 "underflow", "clipped", "output_zero", "underflow_pct", "clipped_pct", "relative_l2", "sqnr_db"]
UPDATE_COLUMNS = ["probe", "parameter", "sampled", "nonzero_step", "changed", "unchanged_with_step",
                  "changed_pct", "unchanged_with_step_pct"]


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


class DiagnosticTrace:
    def __init__(self, probe, limit=4096):
        self.probe, self.limit = probe, limit
        self.quantized, self.updates = {}, {}

    def quantization(self, role, key, domain, numerator, denominator, codes):
        stride = max(1, (codes.size + self.limit - 1) // self.limit)
        n = np.broadcast_to(integer_array(numerator), codes.shape).flat[::stride]
        d = np.broadcast_to(integer_array(denominator), codes.shape).flat[::stride]
        result = codes.flat[::stride]
        absolute = np.abs(n)
        encoding = codec(domain.name)
        largest = multiply_integer(d, int(encoding.levels[-1]))
        nonzero = absolute != 0
        entry = self.quantized.setdefault((role, key, domain.name, domain.scale), Counter())
        entry.update(sampled=len(result), input_nonzero=int(np.count_nonzero(nonzero)),
                     underflow=int(np.count_nonzero(nonzero & (absolute < d))),
                     clipped=int(np.count_nonzero(absolute > largest)),
                     output_zero=int(np.count_nonzero(result == 0)))
        # FP64 is used only to summarize the sampled signal and error for reporting.
        reference = n.astype(np.float64) / d.astype(np.float64)
        error = encoding.values(result).astype(np.float64) - reference
        entry.update(signal_square=float(reference @ reference), error_square=float(error @ error))

    def update(self, key, before, after, velocity):
        stride = max(1, (before.codes.size + self.limit - 1) // self.limit)
        step = velocity.codes.flat[::stride] != 0
        changed = before.codes.flat[::stride] != after.codes.flat[::stride]
        entry = self.updates.setdefault(key, Counter())
        entry.update(sampled=len(step), nonzero_step=int(np.count_nonzero(step)),
                     changed=int(np.count_nonzero(changed)),
                     unchanged_with_step=int(np.count_nonzero(step & ~changed)))

    def quantization_rows(self):
        rows = []
        for (role, key, fmt, scale), entry in sorted(self.quantized.items()):
            signal, error = entry["signal_square"], entry["error_square"]
            row = {k: v for k, v in entry.items() if k not in {"signal_square", "error_square"}}
            row.update(probe=self.probe, role=role, tensor=key, format=fmt, log2_scale=scale,
                       underflow_pct=percent(entry["underflow"], entry["input_nonzero"]),
                       clipped_pct=percent(entry["clipped"], entry["input_nonzero"]),
                       relative_l2=real_sqrt(error / signal) if signal else None,
                       sqnr_db=10 * log10(signal / error) if signal and error else None)
            rows.append(row)
        return rows

    def update_rows(self):
        return [dict(probe=self.probe, parameter=key, **entry,
                     changed_pct=percent(entry["changed"], entry["sampled"]),
                     unchanged_with_step_pct=percent(entry["unchanged_with_step"], entry["nonzero_step"]))
                for key, entry in sorted(self.updates.items())]


def class_counts(samples):
    counts = Counter(item.label for item in samples)
    return [counts[index] for index in range(10)]


def paired_delta(before, after):
    a, b = before["correct_by_image"], after["correct_by_image"]
    lost = sum(x and not y for x, y in zip(a, b))
    gained = sum(y and not x for x, y in zip(a, b))
    changed = lost + gained
    tail = sum(comb(changed, k) for k in range(min(lost, gained) + 1))
    return {"lost": lost, "gained": gained, "delta_pp": 100 * (gained - lost) / len(a),
            "paired_p_value": min(1, 2 * tail / (1 << changed))}


def top_quantization(rows, event):
    eligible = [row for row in rows if row[event] and row["input_nonzero"]]
    return sorted(eligible, key=lambda row: (-row[event + "_pct"], -row[event]))[:5]


def interpret_diagnostics(snapshots, train_counts, calibration_images, history, quant_rows, update_rows):
    final = snapshots.get("best", snapshots["current"])
    n = final["samples"]
    delta = paired_delta(snapshots["warmup"], snapshots["transferred"])
    flags = []

    def flag(code, message):
        flags.append({"code": code, "message": message})

    if sum(train_counts) < 100 or n < 100 or len(history) < 3:
        flag("limited_evidence", f"Độ tin cậy thấp với {sum(train_counts)} ảnh train, {n} ảnh validation "
             f"và {len(history)} epoch đích đã hoàn tất. Mỗi ảnh validation tương ứng {100 / n:.2f} điểm phần trăm.")
    if 0 in train_counts:
        flag("missing_train_classes", f"Tập train thiếu {train_counts.count(0)}/10 lớp. Xem số ảnh theo lớp trong báo cáo.")
    if calibration_images < 32:
        flag("small_calibration", f"Scale được ước lượng từ {calibration_images} ảnh train. "
             "Nếu nhiều lớp bị underflow hoặc clipping, hãy đo lại với nhiều batch calibration hơn.")
    if final["all_equal_logits"] == n:
        flag("constant_logits", f"Cả {n}/{n} ảnh có 10 logits bằng nhau. Argmax chọn lớp đầu theo quy tắc xử lý hòa.")
    elif max(final["predicted_counts"]) >= 0.9 * n:
        flag("single_class_prediction", f"Mô hình dự đoán cùng một lớp trên {max(final['predicted_counts'])}/{n} ảnh validation đã đo.")
    if delta["lost"] > delta["gained"]:
        confidence = "Đo được tác động của bước chuyển định dạng" if delta["paired_p_value"] <= 0.05 else "Tín hiệu trên mẫu đo"
        flag("transfer_accuracy_drop", f"{confidence} cho thấy mất {delta['lost']} ảnh đúng và có thêm "
             f"{delta['gained']} ảnh đúng ngay sau khi chuyển từ warm-up FP32 (p={delta['paired_p_value']:.3g}).")
    if snapshots["warmup"]["top1_pct"] <= snapshots["warmup"]["majority_top1_pct"]:
        flag("weak_warmup", "Warm-up FP32 đạt mức dự đoán lớp phổ biến nhất hoặc thấp hơn trên cùng mẫu validation.")

    for event, label in (("underflow", "về 0"), ("clipped", "vượt dải")):
        candidates = [row for row in quant_rows if row["input_nonzero"] >= 16
                      and (row[event + "_pct"] or 0) >= 25]
        if candidates:
            worst = top_quantization(candidates, event)[0]
            flag(event, f"{worst['probe']} · {worst['role']}/{worst['tensor']} có {worst[event]}/{worst['input_nonzero']} "
                 f"giá trị khác 0 trước lượng tử hóa bị {label}. Xem từng lớp trong quantization.csv.")
    for probe in ("first_sgd", "current_sgd"):
        rows = [row for row in update_rows if row["probe"] == probe]
        steps = sum(row["nonzero_step"] for row in rows)
        blocked = sum(row["unchanged_with_step"] for row in rows)
        if steps >= 16 and blocked * 100 >= steps * 95:
            flag("step_rounded_away", f"{probe} · {blocked}/{steps} bước SGD khác 0 giữ nguyên mã trọng số. "
                 "Đọc optimizer_updates.csv để xác định lớp bị ảnh hưởng.")
        elif rows and steps == 0:
            flag("no_update_signal", f"{probe} · mọi mẫu momentum đo được đều bằng 0. "
                 "Đối chiếu các hàng G/E/M để tìm nơi mất tín hiệu.")
    if len(history) >= 3 and n >= 100 and sum(train_counts) >= 100 and history[-1]["val_top1_pct"] is not None:
        gap = history[-1]["train_top1_pct"] - history[-1]["val_top1_pct"]
        if gap >= 15 and history[-1]["train_loss"] < history[0]["train_loss"]:
            flag("generalization_gap", f"Loss train giảm, còn top‑1 train cao hơn validation {gap:.1f} điểm phần trăm. "
                 "Đây là dấu hiệu chênh lệch tổng quát hóa.")
    if not flags:
        flag("unresolved", "Các phép đo hiện tại chưa xác định được nguyên nhân. Kiểm tra lịch sử loss và số liệu theo lớp.")
    return {"warmup_to_transferred": delta,
            "transferred_to_selected": paired_delta(snapshots["transferred"], final), "findings": flags,
            "largest_underflow": top_quantization(quant_rows, "underflow"),
            "largest_clipping": top_quantization(quant_rows, "clipped")}


def diagnostics_markdown(report):
    lines = [f"# Chẩn đoán {report['format']}", "", report["scope"], "",
             "| Checkpoint | Đúng / tổng | Top‑1 | Loss | Logits bằng nhau |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for stage, row in report["validation_probe"].items():
        lines.append(f"| {stage} | {row['correct']}/{row['samples']} | {row['top1_pct']:.2f}% | "
                     f"{row['mean_loss']:.4f} | {row['all_equal_logits']} |")
    lines.extend(["", "## Dấu hiệu và bằng chứng", ""])
    lines.extend(f"- {item['message']}" for item in report["findings"])
    if report["sigma_sweep"]:
        lines.extend(["", "## Đối chiếu khi chỉ thay sigma lúc chuyển định dạng", "",
                      "| Sigma | Đúng / tổng | Logits bằng nhau |", "| ---: | ---: | ---: |"])
        for row in report["sigma_sweep"]:
            lines.append(f"| {row['sigma']} | {row['correct']}/{row['samples']} | {row['all_equal_logits']} |")
        lines.extend(["", "Các giá trị này dùng cùng checkpoint warm-up và cùng ảnh validation. "
                      "Đo sau khi chuyển định dạng, trước khi huấn luyện với sigma mới."])
    lines.extend(["", "Đọc `quantization.csv` cho từng phép lượng tử hóa và `optimizer_updates.csv` cho từng tham số."])
    return "\n".join(lines) + "\n"
