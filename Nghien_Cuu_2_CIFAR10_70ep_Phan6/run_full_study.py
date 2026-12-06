"""Run the complete notebook protocol, then produce the two Part 6 reports."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from export_notebooks import PAIRS

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cifar_data import locate_cifar, make_split
from experiment import Options, run_pair, validate_full_protocol
from fp32_baseline import run_fp32
from hardware_benchmark import measure_trained_exports
from posit_codec import configure_integer_dot
from slide_report import make_slide_pack


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Full CIFAR-10 PNG, binary or archive path")
    parser.add_argument("--output", type=Path, required=True, help="Run and report directory, also used to resume")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    output = args.output.resolve()
    source = locate_cifar(args.data, output / ".cifar_cache", auto_download=False, require_full=True)
    data = make_split(source, require_full=True)
    options = Options(epochs=70, warm_epochs=1, width=64, batch_size=32, calibration_batches=8, val_every=5)
    validate_full_protocol(options, data)
    print(f"Official run | CIFAR-10 {data.full_counts} | width {options.width} | {options.epochs} epochs | "
          f"batch {options.batch_size} | seed {options.seed} | split {data.fingerprint}", flush=True)

    print("Stage 1/3 | FP32 baseline and epoch-1 handoff", flush=True)
    baseline_dir = output / "00_FP32_baseline_70ep"
    fp32 = run_fp32(options, data, baseline_dir, fp32_device=args.device)
    bundle_paths = [baseline_dir / "slide_bundle.zip"]

    posit_mode = {"auto": "auto", "cpu": "cpu_integer", "cuda": "cuda_integer"}[args.device]
    print(f"Posit backend | {configure_integer_dot(posit_mode)}", flush=True)
    warm = baseline_dir / "FP32" / "fp32_warmup.npz"

    for slug, first, second, _ in PAIRS:
        print(f"Stage 2/3 | Train {first} and {second}", flush=True)
        folder = output / slug
        diagnostics_ready = all((folder / name / "diagnostics.json").is_file() for name in (first, second))
        run_pair((first, second), options, data, folder, warm,
                 diagnostic_images=0 if diagnostics_ready else 100)
        bundle_paths.append(folder / "slide_bundle.zip")

    print("Stage 3/3 | Accuracy, diagnostics, and same-machine benchmark", flush=True)
    for folder in make_slide_pack(bundle_paths, output / "07_Gop_phan_6", require_full=True):
        print(f"Part 6 report | {folder}", flush=True)
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    for folder in measure_trained_exports(bundle_paths, data, output / "08_Do_bo_nho_toc_do_cung_may", device):
        print(f"Part 6 benchmark | {folder}", flush=True)
    print(f"Study complete | FP32 test top-1 {fp32['test']['top1_pct']:.2f}% | {output}", flush=True)


if __name__ == "__main__":
    main()
