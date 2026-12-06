"""Build self-contained Kaggle notebooks for the two-case study."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
FP32_NOTEBOOK = "00_Train_ResNet18_FP32_70ep"
POSIT_NOTEBOOK = "01_Train_ResNet18_Posit_Lu2019_70ep"
REPORT_NOTEBOOK = "02_So_sanh_FP32_Posit"
COMBINED_NOTEBOOK = "ResNet18_CIFAR10_FP32_vs_Posit_Lu2019_70ep"
DATASET_LINK = "[CIFAR‑10 PNG của swaroopkml](https://www.kaggle.com/datasets/swaroopkml/cifar10-pngs-in-folders)"
PAPER_LINK = "[Lu và cộng sự, mục III và Bảng III](https://arxiv.org/pdf/1909.03831#page=4)"

COMMON_CONFIG = '''from pathlib import Path

CIFAR_ROOT = ""                      # Optional explicit path to the mounted CIFAR-10 dataset
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORK = Path("/kaggle/working")
WORK_ROOT = KAGGLE_WORK if KAGGLE_WORK.is_dir() else Path.cwd() / "runs"
STUDY_ROOT = WORK_ROOT / "resnet18_cifar10_lu2019_two_cases"
'''

TRAIN_CONFIG = '''BATCH_SIZE = 32                      # Same value in both training notebooks
RESUME_FROM = ""                     # Folder from the previous version of this notebook
SESSION_MINUTES = 540 if KAGGLE_WORK.is_dir() else None
'''

LOAD_MODULES = '''import sys
from tempfile import TemporaryDirectory

runtime = TemporaryDirectory(prefix="lu2019_resnet18_")
module_dir = Path(runtime.name)
for name, content in SOURCES.items():
    (module_dir / name).write_text(content, encoding="utf-8")
sys.path.insert(0, str(module_dir))
'''

LOAD_DATA = '''from cifar_data import locate_cifar, make_split

dataset_root = locate_cifar(CIFAR_ROOT, WORK_ROOT / ".cifar10_cache", auto_download=False,
                            require_full=True, kaggle_dataset_only=KAGGLE_INPUT.is_dir())
data = make_split(dataset_root, require_full=True)
print(f"Data | {data.source} | train, validation, test = {data.full_counts}", flush=True)
'''

OPTIONS = '''from experiment import Options, validate_full_protocol

options = Options(epochs=70, warm_epochs=1, width=64, batch_size=BATCH_SIZE,
                  calibration_batches=8, seed=17, lr="0.1", momentum="0.9", decay="0.0005",
                  sigma=2, milestones=(14, 35, 58), val_every=5)
validate_full_protocol(options, data)
'''

FP32_RUN = '''from fp32_baseline import run_fp32

result = run_fp32(options, data, OUTPUT, resume_from=RESUME_FROM, fp32_device=FP32_DEVICE,
                  session_minutes=SESSION_MINUTES)
if result:
    print(f"FP32 test top-1 | {result['test']['top1_pct']:.2f}%")
    print(f"Report bundle | {OUTPUT / 'slide_bundle.zip'}")
else:
    print(f"FP32 paused | attach this output and use RESUME_FROM | {OUTPUT}")
warmup = OUTPUT / "FP32/fp32_warmup.npz"
if warmup.is_file():
    print(f"Attach this epoch-1 checkpoint to notebook 01 | {warmup}")
'''

POSIT_RUN = '''from experiment import LAYER_ENGINE, PAPER_POSIT, run_paper_posit
from posit_codec import configure_integer_dot

if POSIT_ENGINE == "integer":
    print(f"Posit integer GEMM | {configure_integer_dot(POSIT_MATMUL)}", flush=True)
elif POSIT_ENGINE != "layer":
    raise ValueError("POSIT_ENGINE must be layer or integer.")
result = run_paper_posit(options, data, OUTPUT, warmup, resume_from=RESUME_FROM,
                         session_minutes=SESSION_MINUTES, diagnostics_only=DIAGNOSTICS_ONLY,
                         engine=LAYER_ENGINE if POSIT_ENGINE == "layer" else None)
if result:
    print(f"Posit test top-1 | {result[0]['test_top1_pct']:.2f}%")
    print(f"Report bundle | {OUTPUT / 'slide_bundle.zip'}")
if (OUTPUT / PAPER_POSIT / "diagnostics.md").is_file():
    from IPython.display import Markdown, display
    display(Markdown((OUTPUT / PAPER_POSIT / "diagnostics.md").read_text(encoding="utf-8")))
elif not result:
    print(f"Posit paused | attach this output and use RESUME_FROM | {OUTPUT}")
else:
    print("To complete the diagnostic report in a new session, attach the Posit output and set DIAGNOSTICS_ONLY=True.")
'''

REPORT_RUN = '''from IPython.display import Markdown, display
from slide_report import make_slide_pack

paths = [Path(value) for value in BUNDLE_PATHS]
if not paths:
    paths = [root for root in (KAGGLE_INPUT, STUDY_ROOT) if root.is_dir()]
for folder in make_slide_pack(paths, STUDY_ROOT / "report", expected_epochs=70, require_full=True):
    display(Markdown((folder / "Noi_dung_phan_6.md").read_text(encoding="utf-8")))
    print(f"Part 6 files | {folder}")
'''

BENCH_RUN = '''if RUN_BENCHMARK:
    from hardware_benchmark import measure_trained_exports

    for folder in measure_trained_exports(paths, data, STUDY_ROOT / "benchmark", device=BENCH_DEVICE,
                                          batch_sizes=(1, 8), warmup=3, repeats=20):
        display(Markdown((folder / "Toc_do_bo_nho_phan_6.md").read_text(encoding="utf-8")))
        print(f"Benchmark files | {folder}")
'''

COMBINED_CONFIG = '''from time import perf_counter

FP32_DEVICE = "auto"
POSIT_ENGINE = "layer"               # layer uses GPU PyTorch kernels with Posit at layer boundaries
POSIT_MATMUL = "cuda_exact_auto" if KAGGLE_WORK.is_dir() else "auto"  # cuda_integer uses only integer kernels
POSIT_MAX_STEPS = None                # Optional batch limit per session to measure speed and save the checkpoint
RUN_BENCHMARK = True
BENCH_DEVICE = "cpu"                 # cpu or cuda for both exported models

if SESSION_MINUTES is not None and SESSION_MINUTES <= 0:
    raise ValueError("SESSION_MINUTES must be positive, or None to run without a session timer.")
deadline = None if SESSION_MINUTES is None else perf_counter() + SESSION_MINUTES * 60

def minutes_left():
    return None if deadline is None else max(0.0, (deadline - perf_counter()) / 60)
'''

COMBINED_TRAIN = '''from experiment import LAYER_ENGINE, PAPER_POSIT, find_output, run_paper_posit
from fp32_baseline import run_fp32
from posit_codec import configure_integer_dot

previous = Path(RESUME_FROM).expanduser() if RESUME_FROM else None
if POSIT_ENGINE not in {"layer", "integer"}:
    raise ValueError("POSIT_ENGINE must be layer or integer.")
posit_folder = "01_posit_layer" if POSIT_ENGINE == "layer" else "01_posit"
if previous is not None:
    if not (previous / "00_fp32" / "FP32").is_dir():
        raise FileNotFoundError("RESUME_FROM must point to the previous study folder containing 00_fp32/FP32.")
fp32_previous = previous / "00_fp32" if previous else None
posit_previous = previous / posit_folder if previous else None
fp32_output = STUDY_ROOT / "00_fp32"
posit_output = STUDY_ROOT / posit_folder

fp32_result = None
posit_result = []
remaining = minutes_left()
if remaining != 0:
    print("Stage 1/3 | FP32 baseline", flush=True)
    fp32_result = run_fp32(options, data, fp32_output, resume_from=fp32_previous,
                           fp32_device=FP32_DEVICE, session_minutes=remaining)

remaining = minutes_left()
if fp32_result and remaining != 0:
    warmup = fp32_output / "FP32/fp32_warmup.npz"
    print(f"Stage 2/3 | Lu et al. Posit | epoch-1 checkpoint {warmup}", flush=True)
    if POSIT_ENGINE == "integer":
        print(f"Posit integer GEMM | {configure_integer_dot(POSIT_MATMUL)}", flush=True)
    else:
        print("Posit layer boundaries | native PyTorch FP32 accumulation | RTZ on W/A/G/E", flush=True)
    diagnostic = find_output(posit_output, posit_previous, Path(PAPER_POSIT) / "diagnostics.json")
    remaining = minutes_left()
    if remaining != 0:
        posit_result = run_paper_posit(options, data, posit_output, warmup, resume_from=posit_previous,
                                       session_minutes=remaining, max_steps=POSIT_MAX_STEPS,
                                       diagnostic_images=0 if diagnostic else 100,
                                       engine=LAYER_ENGINE if POSIT_ENGINE == "layer" else None)

if not fp32_result or not posit_result:
    print(f"Phiên đã dừng. Gắn output phiên này và đặt RESUME_FROM tới thư mục {STUDY_ROOT.name} để tiếp tục.")
'''

COMBINED_REPORT = '''if fp32_result and posit_result:
    from IPython.display import Markdown, display
    from slide_report import make_slide_pack

    print("Stage 3/3 | Paired report and same-machine benchmark", flush=True)
    paths = [fp32_output / "slide_bundle.zip", posit_output / "slide_bundle.zip"]
    for folder in make_slide_pack(paths, STUDY_ROOT / "report", expected_epochs=options.epochs, require_full=True):
        display(Markdown((folder / "Noi_dung_phan_6.md").read_text(encoding="utf-8")))
        print(f"Part 6 files | {folder}")
    if not (posit_output / PAPER_POSIT / "diagnostics.json").is_file():
        print("Chẩn đoán Posit chưa hoàn tất trong phiên này. Gắn output và tiếp tục bằng RESUME_FROM.")
    if RUN_BENCHMARK and minutes_left() != 0:
        from hardware_benchmark import measure_trained_exports

        for folder in measure_trained_exports(paths, data, STUDY_ROOT / "benchmark", device=BENCH_DEVICE):
            display(Markdown((folder / "Toc_do_bo_nho_phan_6.md").read_text(encoding="utf-8")))
            print(f"Benchmark files | {folder}")
    elif RUN_BENCHMARK:
        print("Phiên đã hết thời gian. Gắn output và tiếp tục bằng RESUME_FROM để chạy benchmark.")
'''


def cell(identifier, source, kind="code", hidden=False):
    value = {"id": identifier, "cell_type": kind, "source": source.strip().splitlines(keepends=True),
             "metadata": {"jupyter": {"source_hidden": True}} if hidden else {}}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def save_notebook(name, intro, settings, steps, modules):
    source = {key: (ROOT / "src" / key).read_text(encoding="utf-8") for key in modules}
    cells = [cell("overview", intro, "markdown"), cell("settings", settings),
             cell("source", "SOURCES = " + repr(source), hidden=True), cell("modules", LOAD_MODULES)]
    cells.extend(cell(key, code) for key, code in steps)
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python", "file_extension": ".py"}}}
    path = ROOT / f"{name}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def export():
    modules = sorted(path.name for path in (ROOT / "src").glob("*.py"))
    training = [name for name in modules if name not in {"hardware_benchmark.py", "slide_report.py"}]
    fp32 = save_notebook(
        FP32_NOTEBOOK,
        f"# 00 · ResNet‑18 FP32 · 70 epoch\n\nGắn {DATASET_LINK} và chạy toàn bộ notebook. "
        "Mô hình học từ khởi tạo tới epoch 70, với 45.000 ảnh train, 5.000 validation và 10.000 test. "
        "Cuối epoch 1, notebook xuất `FP32/fp32_warmup.npz` để nhánh Posit bắt đầu từ cùng trạng thái.",
        COMMON_CONFIG + TRAIN_CONFIG + 'FP32_DEVICE = "auto"\nOUTPUT = STUDY_ROOT / "00_fp32"',
        [("data", LOAD_DATA), ("protocol", OPTIONS), ("train", FP32_RUN)], training,
    )
    posit = save_notebook(
        POSIT_NOTEBOOK,
        f"# 01 · ResNet‑18 Posit theo Lu và cộng sự · 70 epoch\n\nGắn {DATASET_LINK} và output của `00`. "
        "Epoch 1 dùng checkpoint warm-up FP32. Epoch 2–70 học với Posit(8,1) ở forward và trọng số Conv/Linear, "
        "Posit(8,2) ở backward, Posit(16,1) và Posit(16,2) tương ứng cho BatchNorm. "
        "Dùng scale log₂ theo lớp với `σ=2` và làm tròn về 0. "
        f"Bản mặc định chuyển tensor ở ranh giới lớp và dùng kernel PyTorch FP32 bên trong. {PAPER_LINK}",
        COMMON_CONFIG + TRAIN_CONFIG + 'FP32_WARMUP = ""\nPOSIT_ENGINE = "layer"\nPOSIT_MATMUL = "auto"\nDIAGNOSTICS_ONLY = False\n'
        'OUTPUT = STUDY_ROOT / ("01_posit_layer" if POSIT_ENGINE == "layer" else "01_posit")',
        [("warmup", 'from experiment import locate_fp32_warmup\n\nwarmup = locate_fp32_warmup('
                     'FP32_WARMUP, (KAGGLE_INPUT, STUDY_ROOT), WORK_ROOT / ".lu2019_two_cases_warmup")'),
         ("data", LOAD_DATA), ("protocol", OPTIONS), ("train", POSIT_RUN)], training,
    )
    report = save_notebook(
        REPORT_NOTEBOOK,
        f"# 02 · So sánh FP32 và Posit\n\nGắn hai output đã hoàn tất, hoặc hai `slide_bundle.zip`. "
        f"Gắn thêm {DATASET_LINK} khi chạy benchmark. Notebook xuất số liệu phần 6 và chẩn đoán theo lớp. "
        "Benchmark mặc định CPU, đo hai checkpoint trên cùng máy. Chọn `BENCH_DEVICE=\"cuda\"` nếu muốn đo cả hai với GPU.",
        COMMON_CONFIG + 'BUNDLE_PATHS = []\nRUN_BENCHMARK = True\nBENCH_DEVICE = "cpu"',
        [("report", REPORT_RUN), ("data", "if RUN_BENCHMARK:\n" + "\n".join(
            "    " + line if line else "" for line in LOAD_DATA.splitlines())), ("benchmark", BENCH_RUN)], modules,
    )
    combined = save_notebook(
        COMBINED_NOTEBOOK,
        f"# ResNet‑18 trên CIFAR‑10 · FP32 và Posit · 70 epoch\n\nGắn {DATASET_LINK}, bật GPU rồi chạy toàn bộ. "
        "Notebook huấn luyện FP32 đủ 70 epoch, chuyển checkpoint FP32 cuối epoch 1 sang Posit và "
        "huấn luyện epoch 2–70 theo bài báo. Khi cả hai ca hoàn tất, notebook xuất kết quả so sánh phần 6. "
        "Gắn output cũ và đặt `RESUME_FROM` để dùng lại FP32 đã train. Chế độ mặc định chuyển W/A/G/E ở ranh giới lớp. "
        "Convolution, BatchNorm và loss dùng kernel PyTorch với phép tính FP32. Kết quả tốc độ ghi đích danh bản mô phỏng theo lớp. "
        f"Nhánh Posit theo lớp bắt đầu lại ở epoch 2 từ checkpoint FP32 chung. {PAPER_LINK}",
        COMMON_CONFIG + TRAIN_CONFIG + COMBINED_CONFIG,
        [("data", LOAD_DATA), ("protocol", OPTIONS), ("train", COMBINED_TRAIN), ("report", COMBINED_REPORT)], modules,
    )
    with ZipFile(ROOT / "Kaggle_ResNet18_CIFAR10_FP32_vs_Posit_70ep.zip", "w", ZIP_DEFLATED) as archive:
        for path in (combined, fp32, posit, report, ROOT / "README.md"):
            archive.write(path, path.name)


if __name__ == "__main__":
    export()
