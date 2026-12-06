"""Generate the full-data training suite, slide collector and same-machine benchmark."""

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PAIRS = (
    ("01_Posit4_es0_vs_es1", "P4z", "P4", "So sánh es=0 và es=1 ở 4 bit."),
    ("02_Posit6_es0_vs_es1", "P6z", "P6a", "So sánh es=0 và es=1 ở 6 bit."),
    ("03_Posit8_es0_vs_es1", "P8z", "P8a", "So sánh es=0 và es=1 ở 8 bit. P8a dùng cặp es của dòng CIFAR‑10 trong Bảng III."),
    ("04_Posit16_es0_vs_es1", "P16z", "P16a", "So sánh es=0 và es=1 ở 16 bit."),
    ("05_Posit4_vs_Posit6_es2", "P4b", "P6b", "So sánh độ rộng 4 và 6 bit khi cùng es=2."),
    ("06_Posit8_vs_Posit16_es2", "P8b", "P16b", "So sánh độ rộng 8 và 16 bit khi cùng es=2."),
)
BITS = {name: (bits, es) for bits, names in ((4, ("P4z", "P4", "P4b")),
                                          (6, ("P6z", "P6a", "P6b")),
                                          (8, ("P8z", "P8a", "P8b")),
                                          (16, ("P16z", "P16a", "P16b")))
        for es, name in enumerate(names)}
MODULES = (
    ("posit_codec", "Codec RTZ và tích lũy số nguyên chính xác"),
    ("scaled_posit", "Tensor Posit có scale, thống kê log₂ và cross-entropy"),
    ("paper_resnet", "CIFAR ResNet‑18, backward và momentum SGD"),
    ("cifar_data", "Đọc CIFAR‑10, chia tập và chuẩn hóa pixel"),
    ("diagnostics", "Đo underflow, clipping và bước cập nhật mất do làm tròn"),
    ("measurements70", "Dự đoán theo ảnh, độ trễ, bộ nhớ và đóng gói Posit"),
    ("experiment", "Warm-up, calibration, checkpoint và bộ chạy hai ca"),
    ("fp32_baseline", "Nhánh baseline FP32 gốc"),
    ("slide_report", "Gộp số liệu và biểu đồ cho phần 6"),
)


def entry(name, kind, source, hidden=False):
    data = {"id": name, "cell_type": kind, "metadata": {"jupyter": {"source_hidden": True}} if hidden else {},
            "source": source.strip().splitlines(keepends=True)}
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


def source_cell(module):
    path = ROOT / "src" / f"{module}.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    local_names = {name for name, _ in MODULES}
    omit = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in local_names:
            omit.update(range(node.lineno, node.end_lineno + 1))
    return "".join(line for i, line in enumerate(text.splitlines(keepends=True), 1) if i not in omit)


METHOD = r"""
### Phương pháp áp dụng từ bài báo

1. **Warm-up FP32 đúng quy trình CIFAR‑10 của bài báo.** Chạy notebook `00` từ khởi tạo đến đủ 70 epoch. Notebook xuất `FP32/fp32_warmup.npz` từ đúng cuối epoch 1. Các ca Posit cùng phân nhánh từ checkpoint này, chuyển thẳng trọng số, trạng thái BatchNorm và momentum FP32 sang Posit rồi huấn luyện từ epoch 2 đến 70.
2. **Dịch phân bố theo lớp.** Trên checkpoint FP32 epoch 1, lấy mẫu chỉ từ train và đo W, A, G, E tại các lớp, trạng thái BatchNorm và momentum. Với từng tensor đo được, tính `s = round(mean(log₂(abs(x)))) + 2` trên các giá trị khác 0. Tensor được lưu bằng mã `Q(x / 2ˢ)` cùng số mũ nguyên `s`. Khi tính, mã được diễn giải theo `Q(x / 2ˢ) × 2ˢ`. Scale được giữ cố định trong cả giai đoạn đích. Tensor toàn số 0 và điểm trung gian ngoài các tensor đo dùng `s = 0`.
3. **Chọn es theo vai trò.** Mỗi ca dùng định dạng trong bảng cho trọng số và activation của Conv/Linear. Gradient và sai số dùng cùng số bit với `es=2`. BatchNorm dùng Posit(16,1) ở forward và state, Posit(16,2) ở backward. Cách phân vai của P8a bám theo Bảng III. Các ca es=0, es=2 ở W/A và các độ rộng bổ sung là thí nghiệm mở rộng.
4. **Truncate về 0 (RTZ).** Giá trị hữu hạn vượt dải được bão hòa. Độ lớn dưới `minpos` về 0. Dot product nhân và tích lũy trên số nguyên chính xác rồi lượng tử hóa đầu ra. `sqrt`, `exp` và `log` của BatchNorm/loss chạy bằng trung gian nguyên. SGD lấy các toán hạng Posit, giữ momentum bằng mã Posit và lượng tử hóa thẳng trọng số mới.

Posit lưu mã số nguyên. Khi có CUDA phù hợp, tích ma trận được tách thành các phép GEMM int8 tích lũy int32, sau đó ghép lại chính xác. Các phép còn lại dùng bộ tính nguyên CPU. Hai nhóm dùng cùng seed, dữ liệu, batch và lịch 70 epoch. Mỗi ca Posit gồm một epoch FP32 warm-up và 69 epoch ở định dạng đích. Baseline chạy native FP32 suốt 70 epoch. Bài báo dùng 300 epoch và batch 512, còn bộ notebook giữ 70 epoch và batch 32 theo giao thức thí nghiệm này.

[Jinming Lu và cộng sự, Training Deep Neural Networks Using Posit Number System, mục III và Bảng III](https://arxiv.org/pdf/1909.03831) · [CIFAR‑10, Alex Krizhevsky](https://www.cs.toronto.edu/~kriz/cifar.html)
"""

USAGE = """
### Dữ liệu và cách chạy

- Trên Kaggle, gắn [CIFAR‑10 PNG của swaroopkml](https://www.kaggle.com/datasets/swaroopkml/cifar10-pngs-in-folders) qua **Add Input** rồi **Run All**. Notebook tìm `train/<lớp>` và `test/<lớp>` trong dataset đã gắn.
- Có thể đặt `CIFAR_ROOT` trực tiếp nếu dữ liệu được gắn dưới tên đường dẫn khác. Dòng `Data` in đường dẫn nguồn thực tế. Máy cục bộ cần Python 3.11+, NumPy 2.x và Pillow.
- Bộ chính thức dùng chiều rộng 64, đủ 45.000 ảnh train, 5.000 validation, 10.000 test và 70 epoch. Đặt cùng `BATCH_SIZE` ở các notebook. Bản phần mềm Posit có thể cần nhiều phiên. Giữ checkpoint và `RESUME_FROM` để tiếp tục.
- Chạy và lưu `00` trước, sau đó chọn **Add Input** ở `01`–`06` và tìm output của notebook `00`. Output có `FP32/fp32_warmup.npz`. Nếu chỉ gắn `slide_bundle.zip` từ baseline, notebook cũng đọc được checkpoint nếu ZIP chứa file này. Nếu gắn nhiều output FP32, đặt `FP32_WARMUP` tới đúng file của baseline được chọn.
- Sau khi xong, gắn bảy `slide_bundle.zip` vào `07_Gop_phan_6` để xuất số liệu accuracy và nguyên nhân theo lớp. Gắn cùng bundle vào `08_Do_bo_nho_toc_do_cung_may` để đo FP32 và Posit trên một máy.
- Mỗi ca có `diagnostics.md` và `diagnostics.json`. Báo cáo so sánh checkpoint FP32 epoch 1, ca vừa chuyển định dạng, checkpoint cuối và checkpoint tốt nhất trên cùng ảnh validation. `quantization.csv` và `optimizer_updates.csv` ghi phép đo theo tensor.
- Nếu toàn bộ ảnh đo có logits bằng nhau ngay sau khi chuyển định dạng, hoặc top‑1 giảm có tín hiệu thống kê trên cùng ảnh, báo cáo thử lại riêng bước chuyển với các giá trị sigma khác trên checkpoint warm-up. Kết quả thử nằm trong mục đối chiếu sigma.
- `DIAGNOSTICS_ONLY=True` đọc checkpoint cũ và xuất báo cáo bằng các bước SGD thăm dò trên bản sao. Giữ cùng cấu hình dữ liệu và train, rồi dùng `RESUME_FROM` nếu checkpoint ở thư mục khác.
- Để tiếp tục trên Kaggle, gắn thư mục output phiên trước và đặt `RESUME_FROM` tới thư mục con của notebook có checkpoint. Giữ cùng nguồn CIFAR‑10, seed và batch. Có thể đặt `SESSION_MINUTES` hoặc `MAX_TRAIN_STEPS` để dừng sau một batch có checkpoint.
"""

CONFIG = '''from pathlib import Path

RUN_MODE = {mode!r}
PAIR = {pair!r}
CIFAR_ROOT = ""                    # CIFAR-10 PNG root, binary root or official .tar.gz
AUTO_DOWNLOAD = False
RESUME_FROM = ""                   # Previous output directory for this notebook
FP32_WARMUP = ""                   # Notebook 00 output folder, fp32_warmup.npz, or baseline slide_bundle.zip
KAGGLE_WORK = Path("/kaggle/working")
WORK_ROOT = KAGGLE_WORK if KAGGLE_WORK.is_dir() else Path.cwd() / "runs"
OUTPUT = None                      # Defaults to the full70 output for this notebook

SEED = 17
WARMUP_EPOCHS = 1
BATCH_SIZE = 32                     # Same value in baseline and all Posit notebooks
CALIBRATION_BATCHES = 8
VAL_EVERY = 5                       # Also evaluate first, post-transfer, and last epoch
LEARNING_RATE = "0.1"
MOMENTUM = "0.9"
WEIGHT_DECAY = "0.0005"
SIGMA = 2
MILESTONES = (14, 35, 58)
FP32_DEVICE = "auto"                # auto | cpu | cuda
POSIT_MATMUL = "auto"               # auto | cuda_integer | cpu_integer | numpy

SAVE_EVERY_BATCHES = 100            # End-of-epoch checkpoints are always enabled
LOG_EVERY_BATCHES = 25
SESSION_MINUTES = 540 if KAGGLE_WORK.is_dir() else None
MAX_TRAIN_STEPS = None
DIAGNOSTIC_VAL_IMAGES = 100         # Validation probe, separate from the full-accuracy evaluation
DIAGNOSTIC_BATCHES = 1              # Number of SGD probe batches per checkpoint clone
DIAGNOSTIC_SIGMA_OFFSETS = (-1, -2, -3)
ABLATION_IMAGES = 16               # Hold weights fixed; promote one activation group at a time
DIAGNOSTICS_ONLY = False            # Read existing checkpoints without training the cases
'''

EXECUTE = '''options = Options(70, WARMUP_EPOCHS, 64, BATCH_SIZE, CALIBRATION_BATCHES,
                  SEED, LEARNING_RATE, MOMENTUM, WEIGHT_DECAY, SIGMA, MILESTONES, VAL_EVERY)
options.check()
OUTPUT = Path(OUTPUT) if OUTPUT else WORK_ROOT / "cifar10_lu2019_full70" / SLUG
if RUN_MODE == "posit":
    warmup = locate_fp32_warmup(FP32_WARMUP, (Path("/kaggle/input"), WORK_ROOT / "cifar10_lu2019_full70"),
                                WORK_ROOT / ".fp32_warmup_cache")
data_root = locate_cifar(CIFAR_ROOT, WORK_ROOT / ".cifar10_cache", AUTO_DOWNLOAD, require_full=True,
                        kaggle_dataset_only=KAGGLE_WORK.is_dir() and not AUTO_DOWNLOAD)
data = make_split(data_root, require_full=True)
validate_full_protocol(options, data)
print(f"Data | {data.source} | full split {data.full_counts}")
print(f"Used | train {len(data.train)} | val {len(data.val)} | test {len(data.test)}")
print(f"Plan | {RUN_MODE} {PAIR} | epochs {options.epochs} | width {options.width} | batch {options.batch_size}", flush=True)
if RUN_MODE == "fp32":
    results = run_fp32(options, data, OUTPUT, RESUME_FROM, SAVE_EVERY_BATCHES, LOG_EVERY_BATCHES,
                       SESSION_MINUTES, MAX_TRAIN_STEPS, FP32_DEVICE)
else:
    print(f"Posit integer GEMM | {configure_integer_dot(POSIT_MATMUL)}", flush=True)
    results = run_pair(PAIR, options, data, OUTPUT, warmup, RESUME_FROM, SAVE_EVERY_BATCHES,
                       LOG_EVERY_BATCHES, SESSION_MINUTES, MAX_TRAIN_STEPS, DIAGNOSTIC_VAL_IMAGES,
                       DIAGNOSTIC_BATCHES, DIAGNOSTICS_ONLY, DIAGNOSTIC_SIGMA_OFFSETS, ABLATION_IMAGES)
'''

DISPLAY = '''from IPython.display import Markdown, display

if RUN_MODE == "fp32" and results:
    print(f"FP32 | Val {results['validation']['top1_pct']:.2f}% | Test {results['test']['top1_pct']:.2f}%")
elif RUN_MODE == "posit" and results:
    table = ["| W/A | G/E | Best epoch | Validation top-1 | Test top-1 | Test n |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in results:
        table.append(f"| {row['format_wa']} | {row['format_ge']} | {row['best_epoch']} | "
                     f"{row['val_top1_pct']:.2f}% | {row['test_top1_pct']:.2f}% | {row['test_images']} |")
    display(Markdown("\\n".join(table)))
    print(f"Output | {OUTPUT}")
if RUN_MODE == "posit" and not DIAGNOSTICS_ONLY and len(results) < len(PAIR):
    print(f"Completed {len(results)}/{len(PAIR)} cases. Continue using the stored checkpoints under {OUTPUT}.")
if RUN_MODE == "posit" and DIAGNOSTIC_VAL_IMAGES:
    for name in PAIR:
        report = OUTPUT / name / "diagnostics.md"
        if report.is_file():
            display(Markdown(report.read_text(encoding="utf-8")))
if (OUTPUT / "slide_bundle.zip").is_file():
    print(f"Slide bundle | {OUTPUT / 'slide_bundle.zip'}")
if RUN_MODE == "fp32" and (OUTPUT / "FP32/fp32_warmup.npz").is_file():
    print(f"Attach this FP32 checkpoint to Posit notebooks | {OUTPUT / 'FP32/fp32_warmup.npz'}")
'''

COLLECT_CONFIG = '''from pathlib import Path

BUNDLE_PATHS = []                    # Attached folders or slide_bundle.zip paths
HOST_OUTPUT = Path("/kaggle/working")
OUTPUT = (HOST_OUTPUT if HOST_OUTPUT.is_dir() else Path.cwd()) / "phan6_slide_report"
'''

COLLECT_RUN = '''from IPython.display import Markdown, display

paths = [Path(path) for path in BUNDLE_PATHS]
if not paths:
    paths = [Path("/kaggle/input")] if Path("/kaggle/input").is_dir() else [Path.cwd() / "runs"]
folders = make_slide_pack(paths, OUTPUT, expected_epochs=70, require_full=True)
for folder in folders:
    display(Markdown((folder / "Noi_dung_phan_6.md").read_text(encoding="utf-8")))
    print(f"Slide files | {folder}")
'''

BENCH_CONFIG = '''from pathlib import Path

BUNDLE_PATHS = []                    # Seven completed slide_bundle.zip files or their parent folders
CIFAR_ROOT = ""                     # Same full CIFAR-10 source as the training runs
AUTO_DOWNLOAD = False
HOST_OUTPUT = Path("/kaggle/working")
WORK_ROOT = HOST_OUTPUT if HOST_OUTPUT.is_dir() else Path.cwd()
OUTPUT = WORK_ROOT / "phan6_benchmark"
BENCH_DEVICE = "cpu"                # cpu | cuda. Choose the same lane for all tested models.
BENCH_BATCHES = (1, 8)
WARMUP = 3
REPEATS = 20
'''

BENCH_RUN = '''from tempfile import TemporaryDirectory
import sys
from IPython.display import Markdown, display

paths = [Path(path) for path in BUNDLE_PATHS]
if not paths:
    paths = [Path("/kaggle/input")] if Path("/kaggle/input").is_dir() else [Path.cwd() / "runs"]
with TemporaryDirectory() as scratch:
    source = Path(scratch)
    for name, contents in SOURCES.items():
        (source / (name + ".py")).write_text(contents, encoding="utf-8")
    sys.path.insert(0, str(source))
    try:
        from cifar_data import locate_cifar, make_split
        from hardware_benchmark import measure_trained_exports
        dataset_root = locate_cifar(CIFAR_ROOT, WORK_ROOT / ".cifar10_cache", AUTO_DOWNLOAD, require_full=True,
                                   kaggle_dataset_only=HOST_OUTPUT.is_dir() and not AUTO_DOWNLOAD)
        data = make_split(dataset_root, require_full=True)
        folders = measure_trained_exports(paths, data, OUTPUT, BENCH_DEVICE, BENCH_BATCHES, WARMUP, REPEATS)
    finally:
        sys.path.remove(str(source))
for folder in folders:
    display(Markdown((folder / "Toc_do_bo_nho_phan_6.md").read_text(encoding="utf-8")))
    print(f"Benchmark files | {folder}")
'''


def export():
    def save_notebook(filename, cells):
        note = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                              "language_info": {"name": "python", "file_extension": ".py"}},
                "nbformat": 4, "nbformat_minor": 5}
        (ROOT / f"{filename}.ipynb").write_text(json.dumps(note, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def code_modules(cells, omitted):
        for module, heading in MODULES:
            if module not in omitted:
                cells.extend([entry(module + "-heading", "markdown", f"### {heading}"),
                              entry(module, "code", source_cell(module), hidden=True)])

    for slug, a, b, purpose in PAIRS:
        intro = f"# Nghiên cứu 2 · {a} và {b} · CIFAR‑10\n\n{purpose}\n\n"
        intro += "| Ca | Conv/Linear W và A | Conv/Linear G và E | BatchNorm W/A và G/E |\n"
        intro += "| --- | --- | --- | --- |\n"
        for name in (a, b):
            n, es = BITS[name]
            intro += f"| `{name}` | Posit({n},{es}) | Posit({n},2) | Posit(16,1) và Posit(16,2) |\n"
        cells = [entry("overview", "markdown", intro + METHOD + USAGE),
                 entry("parameters", "code", "SLUG = " + repr(slug) + "\n" + CONFIG.format(pair=(a, b), mode="posit")),
                 entry("implementation", "markdown", "## Mã thực thi độc lập\n\nMọi mô-đun cần để chạy đều nằm trong các ô dưới.")]
        code_modules(cells, {"slide_report"})
        cells.extend([entry("run-heading", "markdown", "## Chạy hai ca và đánh giá"),
                      entry("run-pair", "code", EXECUTE), entry("results", "code", DISPLAY)])
        save_notebook(slug, cells)

    slug = "00_FP32_baseline_70ep"
    baseline = "# FP32 gốc · CIFAR‑10 · 70 epoch\n\nDùng PyTorch FP32 trong forward, backward và SGD. " \
               "Chạy notebook này trước. Cuối epoch 1, lưu checkpoint FP32 và scale theo lớp để 12 ca Posit phân nhánh. " \
               "Kaggle có GPU thì `FP32_DEVICE=\"auto\"` chọn CUDA. Dung lượng và thời gian được ghi cùng thiết bị.\n"
    cells = [entry("overview", "markdown", baseline + USAGE),
             entry("parameters", "code", "SLUG = " + repr(slug) + "\n" + CONFIG.format(pair=(), mode="fp32"))]
    code_modules(cells, {"slide_report"})
    cells.extend([entry("run-pair", "code", EXECUTE), entry("results", "code", DISPLAY)])
    save_notebook(slug, cells)

    intro = "# Gộp phần 6 · CIFAR‑10\n\nGắn các `slide_bundle.zip` của baseline và các notebook Posit. " \
            "Notebook ghép các lượt có cùng dữ liệu và thiết lập. Sau khi đủ 70 epoch, xuất bảng, " \
            "đường hội tụ, dung lượng và bằng chứng về từng lớp sang thư mục báo cáo."
    cells = [entry("overview", "markdown", intro), entry("parameters", "code", COLLECT_CONFIG)]
    code_modules(cells, {"fp32_baseline"})
    cells.append(entry("collect", "code", COLLECT_RUN))
    save_notebook("07_Gop_phan_6", cells)

    sources = {path.stem: path.read_text(encoding="utf-8") for path in sorted((ROOT / "src").glob("*.py"))}
    bench = "# Đo bộ nhớ và tốc độ trên cùng máy\n\nMỗi mô hình chạy ở một tiến trình riêng, trên cùng phần cứng, " \
            "cùng batch và ảnh. Đo FP32 native, Posit giữ mã nguyên, và Posit giữ trọng số đóng gói đến từng lớp. " \
            "Bộ đo dùng các checkpoint đã hoàn tất toàn bộ giao thức 70 epoch."
    save_notebook("08_Do_bo_nho_toc_do_cung_may", [entry("overview", "markdown", bench),
                  entry("parameters", "code", BENCH_CONFIG), entry("worker-source", "code", "SOURCES = " + repr(sources), True),
                  entry("benchmark", "code", BENCH_RUN)])


if __name__ == "__main__":
    export()
