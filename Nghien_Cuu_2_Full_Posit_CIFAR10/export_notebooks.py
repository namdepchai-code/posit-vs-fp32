"""Generate the six standalone notebooks from the checked source modules."""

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
    ("experiment", "Warm-up, calibration, checkpoint và bộ chạy hai ca"),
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

1. **Warm-up độ chính xác cao.** Dùng cùng một warm-up cho hai ca. Warm-up chạy Posit(16,1) cho forward và tham số, Posit(16,2) cho backward và momentum. Bài báo dùng FP32 cho epoch này. Thay bằng Posit16 để giữ điều kiện chạy bằng Posit từ bước đầu.
2. **Dịch phân bố theo lớp.** Sau warm-up, lấy mẫu **chỉ từ train** và chạy forward/backward để đo (W,A,G,E), trạng thái BatchNorm và momentum. Với từng tensor, tính (s=mathrm{round}(mathrm{mean}(log_2|x|)) + 2) trên các giá trị khác 0. Tensor được lưu bằng mã (Q(x / 2^s)) cùng số mũ nguyên (s). Khi tính, mã được diễn giải theo (Q(x/2^s)cdot 2^s). Scale được giữ cố định trong cả giai đoạn đích. Tensor toàn số 0 dùng (s=0).
3. **Chọn es theo vai trò.** Mỗi ca dùng định dạng trong bảng cho trọng số và activation của Conv/Linear. Gradient và sai số dùng cùng số bit với `es=2`. BatchNorm dùng Posit(16,1) ở forward và state, Posit(16,2) ở backward. Cách phân vai của P8a bám theo Bảng III. Các ca es=0, es=2 ở W/A và các độ rộng bổ sung là thí nghiệm mở rộng.
4. **Truncate về 0 (RTZ).** Giá trị hữu hạn vượt dải được bão hòa. Độ lớn dưới `minpos` về 0. Dot product nhân và tích lũy trên số nguyên chính xác rồi lượng tử hóa đầu ra. `sqrt`, `exp` và `log` của BatchNorm/loss chạy bằng trung gian nguyên. SGD lấy các toán hạng Posit, giữ momentum bằng mã Posit và lượng tử hóa thẳng trọng số mới.

Bản tham chiếu chạy trên CPU. Các số thập phân khi hiển thị accuracy, loss và thời gian là dữ liệu báo cáo. Bài báo dùng GPU với batch 512. Profile đầy đủ ở đây giữ kích thước mạng và lịch 300 epoch, mặc định batch 4 để phù hợp đường thực thi CPU.

[Jinming Lu và cộng sự, Training Deep Neural Networks Using Posit Number System, mục III và Bảng III](https://arxiv.org/pdf/1909.03831) · [CIFAR‑10, Alex Krizhevsky](https://www.cs.toronto.edu/~kriz/cifar.html)
"""

USAGE = """
### Dữ liệu và cách chạy

- Trên Kaggle, gắn bộ PNG CIFAR‑10 qua **Add Input** rồi **Run All**. Notebook tìm thư mục có `train/<lớp>` và `test/<lớp>`. Có thể đặt `CIFAR_ROOT` tới thư mục đó, thư mục binary CIFAR‑10 hoặc `cifar-10-binary.tar.gz`.
- Khi có nhiều bản dữ liệu, notebook ưu tiên bản đầy đủ, rồi ưu tiên dataset `cifar10-pngs-in-folders` và bản binary. Dòng `CIFAR-10 discovery` in đường dẫn đã chọn. Đặt `CIFAR_ROOT` trực tiếp để dùng một bản cụ thể.
- `AUTO_DOWNLOAD=True` cho phép tải bản binary chính thức khi chưa gắn dataset, cần Internet. Trên máy cục bộ cần Python 3.11+, NumPy 2.x và Pillow.
- `PROFILE="smoke"` chạy cùng sơ đồ 18 lớp với chiều rộng 8, warm-up một epoch và train một epoch cho mỗi ca trên vài ảnh thật. `PROFILE="full"` dùng chiều rộng 64, thống kê đủ 45.000 train, 5.000 validation và 10.000 test, tổng 300 epoch gồm một epoch warm-up. Việc chạy toàn bộ trên CPU có thể rất lâu.
- `PROFILE="pilot"` dùng 100 ảnh train, 100 validation và 100 test, lấy mẫu cân bằng theo lớp. Chạy 4 epoch tổng cộng, gồm một warm-up. Dùng profile này để đọc xu hướng khi kết quả smoke dao động mạnh.
- Mỗi ca lưu `history.csv`, `best.npz`, `last.npz`, `metrics.json` và `confusion.csv`. Hai ca dùng chung `warmup/` và `scales.csv`. `comparison.csv` tổng hợp hai ca theo checkpoint được chọn trên validation.
- Mỗi ca có `diagnostics.md` và `diagnostics.json`. Báo cáo so sánh warm-up Posit16, ca vừa chuyển định dạng, checkpoint cuối và checkpoint tốt nhất trên cùng ảnh validation. `quantization.csv` và `optimizer_updates.csv` ghi phép đo theo tensor. Điểm smoke chỉ dùng để kiểm tra đường chạy.
- Nếu toàn bộ ảnh đo có logits bằng nhau ngay sau khi chuyển định dạng, hoặc top‑1 giảm có tín hiệu thống kê trên cùng ảnh, báo cáo thử lại riêng bước chuyển với các giá trị sigma khác trên checkpoint warm-up. Kết quả thử nằm trong mục đối chiếu sigma.
- `DIAGNOSTICS_ONLY=True` đọc checkpoint cũ và xuất báo cáo bằng các bước SGD thăm dò trên bản sao. Giữ cùng cấu hình dữ liệu và train, rồi dùng `RESUME_FROM` nếu checkpoint ở thư mục khác.
- Để tiếp tục trên Kaggle, gắn thư mục output phiên trước và đặt `RESUME_FROM` tới thư mục con của notebook có `warmup/`. Giữ profile, số ảnh, seed và batch. Có thể đặt `SESSION_MINUTES` hoặc `MAX_TRAIN_STEPS` để dừng sau một batch có checkpoint.
"""

CONFIG = '''from pathlib import Path

PAIR = {pair!r}
PROFILE = "smoke"                  # "smoke" | "pilot" | "full"
CIFAR_ROOT = ""                    # CIFAR-10 PNG root, binary root or official .tar.gz
AUTO_DOWNLOAD = True
RESUME_FROM = ""                   # Previous output directory for this notebook
KAGGLE_WORK = Path("/kaggle/working")
WORK_ROOT = KAGGLE_WORK if KAGGLE_WORK.is_dir() else Path.cwd() / "runs"
OUTPUT = WORK_ROOT / "nghien_cuu_2_full_posit" / {slug!r}

SEED = 17
EPOCHS = None                       # smoke 2, pilot 4, full 300, including warm-up
WARMUP_EPOCHS = 1
BATCH_SIZE = None                   # smoke 2, full 4
BASE_WIDTH = None                   # smoke 8, full 64
TRAIN_LIMIT = None                  # smoke 2, full all
EVAL_LIMIT = None                   # smoke 4, full all
CALIBRATION_BATCHES = None          # smoke 1, full 4
LEARNING_RATE = "0.1"
MOMENTUM = "0.9"
WEIGHT_DECAY = "0"
SIGMA = 2
MILESTONES = (60, 150, 250)

SAVE_EVERY_BATCHES = 100            # End-of-epoch checkpoints are always enabled
LOG_EVERY_BATCHES = 25
SESSION_MINUTES = None
MAX_TRAIN_STEPS = None
DIAGNOSTIC_VAL_IMAGES = None        # smoke 4, pilot 100, full 32. Set 0 to disable.
DIAGNOSTIC_BATCHES = 1              # Number of SGD probe batches per checkpoint clone
DIAGNOSTIC_SIGMA_OFFSETS = (-1, -2, -3)
DIAGNOSTICS_ONLY = False            # Read existing checkpoints without training the cases
'''

EXECUTE = '''profiles = {"smoke": (2, 8, 2, 1, 2, 4, 4), "pilot": (4, 8, 4, 8, 100, 100, 100),
            "full": (300, 64, 4, 4, None, None, 32)}
if PROFILE not in profiles:
    raise ValueError('PROFILE must be "smoke", "pilot" or "full".')
defaults = profiles[PROFILE]
overrides = (EPOCHS, BASE_WIDTH, BATCH_SIZE, CALIBRATION_BATCHES, TRAIN_LIMIT, EVAL_LIMIT)
epochs, width, batch_size, calibration_batches, train_limit, eval_limit, diagnostic_images = (
    default if value is None else value for value, default in zip((*overrides, DIAGNOSTIC_VAL_IMAGES), defaults)
)
if any(limit is not None and limit <= 0 for limit in (train_limit, eval_limit)):
    raise ValueError("Image limits must be positive.")
options = Options(epochs, WARMUP_EPOCHS, width, batch_size, calibration_batches,
                  SEED, LEARNING_RATE, MOMENTUM, WEIGHT_DECAY, SIGMA, MILESTONES)
options.check()
complete_source = PROFILE != "smoke"
data_root = locate_cifar(CIFAR_ROOT, WORK_ROOT / ".cifar10_cache", AUTO_DOWNLOAD, require_full=complete_source)
data = make_split(data_root, train_limit, eval_limit, require_full=complete_source, balanced_limits=PROFILE == "pilot")
print(f"Data | {data.source} | full split {data.full_counts}")
print(f"Used | train {len(data.train)} | val {len(data.val)} | test {len(data.test)}")
print(f"Plan | formats {PAIR} | epochs {options.epochs} | width {options.width} | batch {options.batch_size}", flush=True)
results = run_pair(PAIR, options, data, OUTPUT, RESUME_FROM, SAVE_EVERY_BATCHES,
                   LOG_EVERY_BATCHES, SESSION_MINUTES, MAX_TRAIN_STEPS, diagnostic_images,
                   DIAGNOSTIC_BATCHES, DIAGNOSTICS_ONLY, DIAGNOSTIC_SIGMA_OFFSETS)
'''

DISPLAY = '''from IPython.display import Markdown, display

if results:
    table = ["| W/A | G/E | Best epoch | Validation top-1 | Test top-1 | Test n |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in results:
        table.append(f"| {row['format_wa']} | {row['format_ge']} | {row['best_epoch']} | "
                     f"{row['val_top1_pct']:.2f}% | {row['test_top1_pct']:.2f}% | {row['test_images']} |")
    display(Markdown("\\n".join(table)))
    print(f"Output | {OUTPUT}")
if not DIAGNOSTICS_ONLY and len(results) < len(PAIR):
    print(f"Completed {len(results)}/{len(PAIR)} cases. Continue using the stored checkpoints under {OUTPUT}.")
if diagnostic_images:
    for name in PAIR:
        report = OUTPUT / name / "diagnostics.md"
        if report.is_file():
            display(Markdown(report.read_text(encoding="utf-8")))
'''


def export():
    for slug, a, b, purpose in PAIRS:
        intro = f"# Nghiên cứu 2 · {a} và {b} · CIFAR‑10\n\n{purpose}\n\n"
        intro += "| Ca | Conv/Linear W và A | Conv/Linear G và E | BatchNorm W/A và G/E |\n"
        intro += "| --- | --- | --- | --- |\n"
        for name in (a, b):
            n, es = BITS[name]
            intro += f"| `{name}` | Posit({n},{es}) | Posit({n},2) | Posit(16,1) và Posit(16,2) |\n"
        cells = [entry("overview", "markdown", intro + METHOD + USAGE),
                 entry("parameters", "code", CONFIG.format(pair=(a, b), slug=slug)),
                 entry("implementation", "markdown", "## Mã thực thi độc lập\n\nMọi mô-đun cần để chạy đều nằm trong các ô dưới.")]
        for module, heading in MODULES:
            cells.extend([entry(module + "-heading", "markdown", f"### {heading}"),
                          entry(module, "code", source_cell(module), hidden=True)])
        cells.extend([entry("run-heading", "markdown", "## Chạy hai ca và đánh giá"),
                      entry("run-pair", "code", EXECUTE), entry("results", "code", DISPLAY)])
        note = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                              "language_info": {"name": "python", "file_extension": ".py"}},
                "nbformat": 4, "nbformat_minor": 5}
        (ROOT / f"{slug}.ipynb").write_text(json.dumps(note, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    export()
