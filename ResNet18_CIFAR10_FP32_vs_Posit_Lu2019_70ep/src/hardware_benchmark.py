"""Benchmark the trained FP32 and Posit exports in fresh processes on one host."""

from itertools import islice
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import subprocess
import sys

import numpy as np

from cifar_data import raw_batches, pixel_table
from experiment import LAYER_ENGINE, write_csv, write_json
from fp32_baseline import fp32_model, fp32_setup, float_inputs
from measurements70 import PeakRSS, cpu_device_label, load_packed_model
from paper_resnet import CifarResNet18
from posit_codec import configure_integer_dot, integer_cuda_peak, integer_dot_info
from scaled_posit import Precision, Tensor
from slide_report import FORM_ORDER, collect_cases


def load_float_export(torch, device, file, width, seed):
    model = fp32_model(torch, width, seed, initialize=False).to(device)
    with np.load(file, allow_pickle=False) as archive:
        state = {}
        expected = model.state_dict()
        if set(archive.files) != set(expected):
            raise ValueError("Unexpected FP32 model keys.")
        for name, value in expected.items():
            actual = torch.from_numpy(archive[name])
            if actual.dtype != value.dtype or actual.shape != value.shape:
                raise ValueError(f"Unexpected FP32 dtype or shape for {name}.")
            state[name] = actual
        model.load_state_dict(state)
    return model.eval(), sum(t.numel() * t.element_size() for t in model.state_dict().values())


def inference_worker(config):
    case = config["case"]
    device_name = config["device"]
    backend = "native_torch_fp32"
    layer_engine = config.get("engine") == LAYER_ENGINE
    uses_torch = case == "FP32" or layer_engine
    if uses_torch:
        torch, device, label = fp32_setup(device_name, config["seed"])
        torch.set_grad_enabled(False)
        prepare = float_inputs(torch, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    else:
        mode = "cuda_integer" if device_name == "cuda" else "cpu_integer"
        info = configure_integer_dot(mode)
        integer_cuda_peak(reset=True)
        backend, label = info["mode"], f"{cpu_device_label()} + {info['device']}" if device_name == "cuda" else cpu_device_label()

    with np.load(config["pixels"], allow_pickle=False) as archive:
        pixels, labels = archive["pixels"], archive["labels"]
    if uses_torch:
        batches = [prepare(x, y)[0] for x, y in zip(pixels, labels)]
    else:
        policy = Precision(case, config["scales"], sigma=config["sigma"])
        domain = policy.domain("A", "stem.input")
        table = pixel_table(domain)
        batches = [Tensor(table[x, np.arange(3)], domain) for x in pixels]

    with PeakRSS() as load_rss:
        rss_before_load = load_rss.peak
        if case == "FP32":
            model, resident = load_float_export(torch, device, config["weights"], config["width"], config["seed"])
            forward = model.forward
        elif layer_engine:
            from layer_posit import LayerPositModel
            policy = Precision(case, config["scales"], sigma=config["sigma"])
            model = LayerPositModel(policy, config["seed"], config["width"], device_name)
            load_packed_model(config["weights"], model, keep_packed=False)
            resident = sum(t.nbytes for t in model.network.state_dict().values())
            backend, forward = LAYER_ENGINE, model.forward_torch
        else:
            model = CifarResNet18(policy, config["seed"], config["width"], initialize=False)
            resident = load_packed_model(config["weights"], model, keep_packed=config["layout"] == "packed_layerwise")
            forward = model.forward

    def synchronize():
        if uses_torch and device_name == "cuda":
            torch.cuda.synchronize(device)

    with PeakRSS() as forward_rss:
        for i in range(config["warmup"]):
            forward(batches[i % len(batches)])
        latency, logit_digest = [], None
        for i in range(config["repeats"]):
            batch = batches[i % len(batches)]
            synchronize()
            start = perf_counter()
            logits = forward(batch)
            synchronize()
            latency.append((perf_counter() - start) * 1000)
            if i == 0:
                raw = logits.detach().cpu().numpy() if uses_torch else logits.codes
                logit_digest = sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
    cuda_peak = torch.cuda.max_memory_allocated(device) if uses_torch and device_name == "cuda" else integer_cuda_peak()
    if not uses_torch:
        info = integer_dot_info()
    return {"case": case, "layout": config["layout"], "backend": backend, "hardware_lane": device_name, "device": label,
            "batch_size": config["batch_size"], "warmup_batches": config["warmup"], "timed_batches": len(latency),
            "p50_ms": float(np.median(latency)), "p95_ms": float(np.percentile(latency, 95)),
            "images_per_second": config["batch_size"] * len(latency) * 1000 / sum(latency),
            "stored_tensor_bytes": resident, "file_bytes": Path(config["weights"]).stat().st_size,
            "rss_before_load_bytes": rss_before_load, "rss_load_peak_bytes": load_rss.peak,
            "rss_forward_peak_bytes": forward_rss.peak,
            "rss_forward_over_baseline_bytes": forward_rss.peak - rss_before_load if rss_before_load is not None else None,
            "cuda_peak_allocated_bytes": cuda_peak, "logit_digest_first_batch": logit_digest,
            "integer_gemm_calls": None if uses_torch else info["accelerated_calls"],
            "integer_gemm_fallbacks": None if uses_torch else info["fallback_calls"]}


def plot_benchmarks(folder, rows, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batches = sorted({row["batch_size"] for row in rows})
    cases = sorted({row["case"] for row in rows}, key=FORM_ORDER.get)
    positions = {case: position for position, case in enumerate(cases)}
    layouts = (("native_fp32", "FP32", "#223b5a", 0),
               ("layer_posit_decoded", "Posit theo lớp, bộ đệm FP32", "#13786c", 0),
               ("resident_codes", "Posit resident codes", "#13786c", -0.2),
               ("packed_layerwise", "Posit packed", "#b45931", 0.2))
    measurements = (("p50_ms", "Forward p50 (ms)", "6B_forward_latency.png", 1),
                    ("rss_forward_peak_bytes", "Peak process RAM (MiB)", "6B_forward_ram.png", 2 ** 20))
    for metric, label, filename, divisor in measurements:
        if not any(row[metric] is not None for row in rows):
            continue
        fig, axes = plt.subplots(len(batches), 1, figsize=(12, 3.5 * len(batches)), squeeze=False)
        for axis, batch in zip(axes[:, 0], batches):
            for layout, caption, color, offset in layouts:
                points = [row for row in rows if row["batch_size"] == batch and row["layout"] == layout
                          and row[metric] is not None]
                axis.bar([positions[row["case"]] + offset for row in points],
                         [row[metric] / divisor for row in points], .38, color=color, label=caption)
            axis.set_xticks(range(len(cases)), cases, rotation=25, ha="right")
            axis.set_ylabel(label)
            axis.set_title(f"{device.upper()} | Batch {batch}")
            axis.grid(axis="y", alpha=.2)
            if metric == "p50_ms":
                axis.set_yscale("log")
        axes[0, 0].legend(ncol=3)
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=170)
        plt.close(fig)


def measure_trained_exports(paths, data, output, device="cpu", batch_sizes=(1, 8), warmup=3, repeats=20,
                           require_full=True, epochs=70):
    if device not in {"cpu", "cuda"} or warmup < 1 or repeats < 2 or any(b < 1 for b in batch_sizes):
        raise ValueError("Set a valid BENCH_DEVICE, batch sizes, warmups and repeats.")
    groups = collect_cases(paths, epochs, require_full=require_full)
    matching = [(key, cases) for key, cases in groups.items() if "FP32" in cases
                and cases["FP32"]["metrics"]["signature"]["split"] == data.fingerprint
                and (not require_full or set(cases) == set(FORM_ORDER))]
    if not matching:
        raise ValueError("Attach matching completed FP32 and Posit bundles with model exports and select their CIFAR-10 dataset.")
    result_folders = []
    for key, cases in matching:
        folder = Path(output) / key
        folder.mkdir(parents=True, exist_ok=True)
        options = cases["FP32"]["metrics"]["signature"]["options"]
        rows = []
        sample_ids = {}
        with TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            weights = {}
            for name, case in cases.items():
                source = case["weights"] if name == "FP32" else case["packed"]
                if source is None:
                    raise FileNotFoundError(f"Bundle for {name} is missing its inference model export.")
                weights[name] = runtime / f"{name}.npz"
                weights[name].write_bytes(source)
            for batch_size in batch_sizes:
                samples = list(islice(raw_batches(data.test, batch_size), min(8, len(data.test) // batch_size)))
                if not samples:
                    raise ValueError(f"Need at least {batch_size} test images to benchmark this batch size.")
                pixels = runtime / "inputs.npz"
                np.savez(pixels, pixels=np.stack([row[1] for row in samples]), labels=np.stack([row[2] for row in samples]))
                sample_ids[str(batch_size)] = [row[3] for row in samples]
                for name in sorted(cases, key=FORM_ORDER.get):
                    signature = cases[name]["metrics"]["signature"]
                    layouts = ("native_fp32",) if name == "FP32" else ("resident_codes", "packed_layerwise")
                    if signature.get("posit_engine") == LAYER_ENGINE:
                        layouts = ("layer_posit_decoded",)
                    paired_layouts = []
                    for layout in layouts:
                        config = {"case": name, "weights": str(weights[name]), "pixels": str(pixels), "device": device,
                                  "layout": layout, "batch_size": batch_size, "warmup": warmup, "repeats": repeats,
                                  "width": options["width"], "seed": options["seed"], "sigma": options["sigma"],
                                  "scales": signature.get("scales", {}), "engine": signature.get("posit_engine")}
                        request, reply = runtime / "request.json", runtime / "reply.json"
                        request.write_text(json.dumps(config), encoding="utf-8")
                        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(request), str(reply)], check=True)
                        row = json.loads(reply.read_text(encoding="utf-8"))
                        paired_layouts.append(row.pop("logit_digest_first_batch"))
                        rows.append(row)
                        print(f"Benchmark | {name} {layout} batch={batch_size} | p50 {row['p50_ms']:.2f} ms", flush=True)
                    if len(paired_layouts) == 2 and paired_layouts[0] != paired_layouts[1]:
                        raise AssertionError(f"Packed and resident logits differ for {name}.")
        base = {row["batch_size"]: row for row in rows if row["case"] == "FP32"}
        for row in rows:
            reference = base[row["batch_size"]]
            row["speedup_vs_fp32"] = reference["p50_ms"] / row["p50_ms"]
            row["throughput_vs_fp32"] = row["images_per_second"] / reference["images_per_second"]
            row["stored_weight_ratio_vs_fp32"] = row["stored_tensor_bytes"] / reference["stored_tensor_bytes"]
        write_csv(folder / "6B_same_machine_benchmark.csv", rows, list(rows[0]))
        plot_benchmarks(folder, rows, device)
        write_json(folder / "benchmark_manifest.json", dict(group=key, device=device, warmup=warmup, repeats=repeats,
                   image_ids=sample_ids, layouts=sorted({row["layout"] for row in rows})))
        packed = sorted((row for row in rows if row["case"] != "FP32"), key=lambda row: (row["batch_size"], row["p50_ms"]))
        lines = ["# Phần 6B · Đo cùng máy", "", "| Batch | Ca | p50 (ms) | So tốc độ FP32 | Mẫu/giây |",
                 "| ---: | --- | ---: | ---: | ---: |"]
        lines.extend(f"| {row['batch_size']} | {row['case']} | {row['p50_ms']:.3f} | "
                     f"{row['speedup_vs_fp32']:.3f}× | {row['images_per_second']:.2f} |" for row in packed)
        lines.extend(["", "Tỷ số lớn hơn 1 là nhanh hơn FP32 theo p50 trong phép đo này. "
                      "CSV ghi riêng bộ đệm tensor, tệp trên đĩa, RAM và VRAM. Đường Posit theo lớp giữ bộ đệm FP32 trên thiết bị."])
        for size in batch_sizes:
            fastest = min((row for row in rows if row["batch_size"] == size), key=lambda row: row["p50_ms"])
            lines.append(f"- Batch {size} có p50 nhỏ nhất ở {fastest['case']} ({fastest['layout']}) với {fastest['p50_ms']:.3f} ms.")
        (folder / "Toc_do_bo_nho_phan_6.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        result_folders.append(folder)
    return result_folders


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(inference_worker(config)), encoding="utf-8")
