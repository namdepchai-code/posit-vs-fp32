# Nghiên cứu 2 · Huấn luyện CIFAR ResNet‑18 bằng Posit

Sáu notebook chạy **12 ca huấn luyện độc lập trên CIFAR‑10**. Hai ca trong cùng một notebook nhận cùng checkpoint warm-up Posit16, cùng phép chia dữ liệu và cùng scale đã hiệu chuẩn. Từng notebook chứa toàn bộ mã thực thi và có thể tải riêng lên Kaggle.

| Notebook | Hai định dạng chính cho trọng số và activation | Biến số so sánh |
| --- | --- | --- |
| [01_Posit4_es0_vs_es1](01_Posit4_es0_vs_es1.ipynb) | P4z = Posit(4,0), P4 = Posit(4,1) | `es` ở 4 bit |
| [02_Posit6_es0_vs_es1](02_Posit6_es0_vs_es1.ipynb) | P6z = Posit(6,0), P6a = Posit(6,1) | `es` ở 6 bit |
| [03_Posit8_es0_vs_es1](03_Posit8_es0_vs_es1.ipynb) | P8z = Posit(8,0), P8a = Posit(8,1) | `es` ở 8 bit |
| [04_Posit16_es0_vs_es1](04_Posit16_es0_vs_es1.ipynb) | P16z = Posit(16,0), P16a = Posit(16,1) | `es` ở 16 bit |
| [05_Posit4_vs_Posit6_es2](05_Posit4_vs_Posit6_es2.ipynb) | P4b = Posit(4,2), P6b = Posit(6,2) | Số bit khi `es=2` |
| [06_Posit8_vs_Posit16_es2](06_Posit8_vs_Posit16_es2.ipynb) | P8b = Posit(8,2), P16b = Posit(16,2) | Số bit khi `es=2` |

## Kỹ thuật từ bài báo

| Kỹ thuật | Cách áp dụng trong notebook |
| --- | --- |
| Warm-up độ chính xác cao | Warm-up một epoch từ trọng số khởi tạo bằng số nguyên. Forward và tham số dùng Posit(16,1), backward và momentum dùng Posit(16,2). Bài của Lu và cộng sự dùng FP32 ở epoch warm-up. Sự thay đổi sang Posit16 giữ toàn bộ luồng mô hình bằng Posit từ đầu. |
| Scaling theo lớp, phương trình (2) và (3) | Tính `s = round(mean(log₂(abs(x)))) + 2` trên mẫu khác 0 của từng tensor. Lưu mã `Q(x / 2**s)` cùng số mũ nguyên `s`. Diễn giải giá trị bằng cách dịch theo `s` khi thực hiện phép toán. Các ca dùng cùng bộ scale cố định đo từ split train sau warm-up. |
| Định dạng theo vai trò | Conv và Linear dùng định dạng của ca cho W/A, cùng số bit với `es=2` cho G/E và momentum. BatchNorm dùng Posit(16,1) cho W/A và running state, Posit(16,2) cho G/E và momentum. Ca P8a dùng cách phân vai của dòng CIFAR‑10 trong Bảng III. Các ca khác mở rộng sang độ rộng và `es` bổ sung. |
| Round toward zero (RTZ) | Giá trị có độ lớn dưới `minpos` về 0 và giá trị hữu hạn vượt `maxpos` được bão hòa. Tích vô hướng dùng tích lũy chính xác bằng số nguyên và trả kết quả đã làm tròn Posit. Cộng residual, ReLU, pooling, BatchNorm, loss và cập nhật SGD cũng dùng toán hạng Posit. |

Layer-wise scaling ở đây dùng log₂ điểm cố định với 20 bit phần lẻ, bỏ qua số 0. Tensor quan sát toàn số 0 dùng scale bằng 1. `sqrt` được tính bằng căn số nguyên và `exp`/`log` bằng chuỗi số nguyên điểm cố định. LR, momentum và các hằng số của BatchNorm cũng được mã hóa Posit. Số thập phân ở báo cáo accuracy/loss và bộ đo thời gian phục vụ việc hiển thị. [Lu và cộng sự, 2019, mục III](https://arxiv.org/pdf/1909.03831)

## Đối chiếu tham số CIFAR‑10 với bài báo

| Hạng mục | Lu và cộng sự, mục III và Bảng III | Notebook hiện tại |
| --- | --- | --- |
| Mô hình | CIFAR ResNet‑18 | CIFAR ResNet‑18. Chiều rộng gốc 64 ở `full`, 8 ở `pilot` và `smoke`. |
| Conv forward và cập nhật / backward | Posit(8,1) / Posit(8,2) | Ca `P8a` dùng cùng cách phân vai. 11 ca còn lại khảo sát định dạng bổ sung. |
| BatchNorm forward và cập nhật / backward | Posit(16,1) / Posit(16,2) | Cùng cách phân vai cho cả 12 ca. |
| Scale và làm tròn | Scale theo tâm log₂ với `σ=2`, làm tròn về 0 | `SIGMA=2` và RTZ. Báo cáo chẩn đoán có phép đối chiếu riêng với sigma khác. |
| Optimizer | SGD, momentum 0,9 | SGD, momentum 0,9. `WEIGHT_DECAY=0` là mặc định của notebook. |
| Learning rate | 0,1, giảm 10 lần ở các mốc 60, 150, 250 | Cùng LR và các mốc, áp dụng sau khi hoàn tất epoch tương ứng. LR được mã hóa Posit16. |
| Epoch | 300, với một epoch warm-up | `full` 300 epoch tổng cộng, `pilot` 4, `smoke` 2. Mỗi profile mặc định dành epoch đầu cho warm-up. |
| Số học warm-up | FP32 | Posit(16,1) ở forward và Posit(16,2) ở backward để toàn bộ lượt tính dùng Posit. |
| Batch và thiết bị | Batch 512, NVIDIA P100 | `full` và `pilot` dùng batch 4, `smoke` dùng batch 2. Bộ tính dùng CPU. |

Bảng III báo **validation top‑1 93,40% cho baseline FP32 và 92,87% cho Posit**, chênh 0,53 điểm phần trăm. Ca `P8a` gần cấu hình CIFAR‑10 của bài nhất về định dạng. Khi đối chiếu độ chính xác, cần tính tới khác biệt về warm-up, batch, số epoch thực chạy và tập đánh giá. [Nguồn Bảng III, trang 4](https://arxiv.org/pdf/1909.03831#page=4)

### Phép đối chiếu riêng với sigma gốc

Giữ cùng checkpoint warm-up và cùng bốn ảnh validation. Bảng đo ngay khi chuyển định dạng, trước bước train với sigma mới.

| Ca | `σ=2` gốc | Giá trị thử đầu tiên làm hết hiện tượng trên mẫu | Kết quả với giá trị thử |
| --- | --- | --- | --- |
| P4z | 4/4 ảnh có toàn bộ logits bằng nhau, đúng 0/4 | `σ=-1` | 0/4 ảnh có toàn bộ logits bằng nhau, đúng 1/4 |
| P4 | 4/4 ảnh có toàn bộ logits bằng nhau, đúng 0/4 | `σ=1` | 0/4 ảnh có toàn bộ logits bằng nhau, đúng 1/4 |

Theo phương trình (2), so với `σ=2`, `σ=1` chia scale cho 2 và `σ=-1` chia scale cho 8. Với cùng tâm phân bố, giá trị vào codec lớn hơn tương ứng nên xác suất bị đưa về 0 có thể giảm, đồng thời clipping có thể tăng. Đây là phép đo tác động của scale trên mẫu 4 ảnh. Độ chính xác sau huấn luyện với sigma mới cần được đánh giá trên một lượt riêng. [Báo cáo P4z](verification/diagnostics/01_Posit4_es0_vs_es1/P4z/diagnostics.md) · [Báo cáo P4](verification/diagnostics/01_Posit4_es0_vs_es1/P4/diagnostics.md)

## Chạy Kaggle hoặc Jupyter cục bộ

1. Mở một notebook trong bảng. Trên Kaggle, gắn bộ CIFAR‑10 PNG có `train/<lớp>` và `test/<lớp>` qua **Add Input**. Trên máy cục bộ, đặt `CIFAR_ROOT` tới thư mục tương ứng. Cũng có thể dùng CIFAR‑10 binary hoặc archive `.tar.gz` chính thức. `AUTO_DOWNLOAD=True` cho phép tải bản binary từ nguồn chính thức khi chưa gắn dữ liệu. [CIFAR‑10, Alex Krizhevsky](https://www.cs.toronto.edu/~kriz/cifar.html)
2. Dùng `PROFILE="smoke"` để thử warm-up, calibration, hai ca train và test trên vài ảnh thật. Smoke giữ cấu trúc ResNet‑18 với chiều rộng gốc 8 và batch 2. Dùng `PROFILE="full"` để chạy chiều rộng 64, toàn bộ tập, 300 epoch tổng cộng và 1 epoch warm-up.
3. Chạy **Run All**. Trên Kaggle, xem kết quả ở `/kaggle/working/nghien_cuu_2_full_posit/<tên notebook>/`. Trên máy cục bộ, mặc định là `runs/nghien_cuu_2_full_posit/<tên notebook>/`.

Khi Kaggle gắn nhiều bản CIFAR‑10, notebook ưu tiên bản đủ số ảnh theo lớp, rồi ưu tiên `cifar10-pngs-in-folders` và bản binary. Các đường dẫn còn cùng mức ưu tiên được chọn theo thứ tự tên để sáu notebook có cùng lựa chọn. Dòng `CIFAR-10 discovery` cho biết đường dẫn được chọn. Để chỉ định bản dùng cho một lượt chạy, đặt `CIFAR_ROOT` tới chính thư mục có `train/` và `test/`, hoặc thư mục binary. Giữ giá trị này khi tiếp tục một checkpoint cũ.

Mỗi lớp CIFAR‑10 được chia thành 90% train và 10% validation từ tập train gốc. Profile đầy đủ cho 45.000 train, 5.000 validation và 10.000 test. Tập test dùng để đánh giá checkpoint tốt nhất đã chọn theo validation. Lịch LR bắt đầu 0,1 và giảm 10 lần sau các mốc 60, 150 và 250. Do đường tính chạy trên CPU, batch mặc định của profile đầy đủ là 4. Bài báo dùng batch 512 trên GPU. Vì vậy, hai quy trình có thể cho độ chính xác khác nhau. [Lu và cộng sự, Bảng III](https://arxiv.org/pdf/1909.03831)

`SAVE_EVERY_BATCHES` lưu giữa epoch. Có thể đặt `SESSION_MINUTES` thấp hơn giới hạn phiên để dừng sau một batch. Khi mở phiên khác, gắn lại output cũ và đặt `RESUME_FROM` tới thư mục chứa `warmup/`, `calibration.json` và các thư mục ca. Notebook xác minh thiết lập và nội dung split trước khi tiếp tục. Giữ cùng dữ liệu, seed, profile và batch.

## Đầu ra của mỗi notebook

| Tệp | Nội dung |
| --- | --- |
| `warmup/last.npz` | Trạng thái Posit16 dùng chung, gồm model và momentum. |
| `calibration.json`, `scales.csv` | Số mũ scaling, số mẫu khác 0 và tổng số ảnh calibration. |
| `<ca>/last.npz` | Trạng thái để tiếp tục huấn luyện, gồm epoch, batch và momentum. |
| `<ca>/best.npz` | Tham số và running state Posit của checkpoint có validation top‑1 tốt nhất. |
| `<ca>/history.csv`, `<ca>/metrics.json` | Loss, top‑1, LR Posit qua các epoch và kết quả test cuối. |
| `<ca>/confusion.csv`, `comparison.csv` | Ma trận nhầm lẫn và bảng so sánh hai ca. |
| `<ca>/diagnostics.md`, `<ca>/diagnostics.json` | Bằng chứng khi điểm thấp, số ảnh từng lớp, dự đoán và logits bị hòa trên cùng mẫu validation ở từng thời điểm. |
| `<ca>/quantization.csv`, `<ca>/optimizer_updates.csv` | Underflow, clipping, mã trọng số đổi và bước SGD khác 0 giữ nguyên mã sau RTZ. |

## Đọc nguyên nhân khi điểm thấp

`PROFILE="pilot"` dùng 100 ảnh cho mỗi split, cân bằng 10 lớp, 4 epoch tổng cộng với chiều rộng 8. Đây là phép kiểm tra trung gian giữa smoke và lượt chạy đầy đủ. Smoke mặc định chỉ dùng 2 ảnh train và 4 ảnh test. Một dự đoán đúng đã làm test top‑1 thay đổi 25 điểm phần trăm.

1. Mở `diagnostics.md` và so sánh `warmup`, `transferred`, `current` và `best` trên cùng ảnh validation. Nếu logits đã bằng nhau khi vừa chuyển định dạng, nguyên nhân xuất hiện trước khi huấn luyện ca đích. Nếu warm-up cũng yếu, đọc số ảnh train theo lớp và lịch sử loss trước khi quy mức điểm thấp cho chuyển định dạng.
2. Đọc `quantization.csv`. `underflow` đếm giá trị khác 0 bị đưa về 0, `clipped` đếm giá trị vượt `maxpos` sau khi áp scale. Hai phần trăm lấy mẫu số là số giá trị đầu vào khác 0. Đọc `optimizer_updates.csv` để xem bước SGD khác 0 nào giữ nguyên mã trọng số sau khi làm tròn. Các phép đo SGD chạy trên bản sao checkpoint với số batch do `DIAGNOSTIC_BATCHES` quy định.
3. Khi logits sụp ở ngay bước chuyển, notebook thử các giá trị sigma trong `DIAGNOSTIC_SIGMA_OFFSETS` trên cùng checkpoint warm-up và ảnh validation. Nếu một giá trị tốt hơn, có thể kiểm chứng tiếp bằng một lượt pilot ở `OUTPUT` mới với `SIGMA` đó. Báo cáo kiểm tra lượng tử hóa và nghiệm thu lượt train là hai phép đo riêng.

Với output đã có checkpoint, đặt `DIAGNOSTICS_ONLY=True` để tạo báo cáo từ `last.npz` và `best.npz`. Giữ nguyên cấu hình đã chạy và đặt `RESUME_FROM` nếu đọc checkpoint ở thư mục khác. Có thể tăng `DIAGNOSTIC_VAL_IMAGES` để có mẫu validation lớn hơn. Các mức ít hơn 100 ảnh luôn được báo là bằng chứng hạn chế.

Ví dụ, trong lượt smoke của P4z, `A/blocks.2.add` mất 8.192/8.192 giá trị khác 0 được lấy mẫu. Xem bảng đối chiếu sigma ở trên để theo dõi ảnh hưởng đến logits. [Báo cáo P4z](verification/diagnostics/01_Posit4_es0_vs_es1/P4z/diagnostics.md)

`verification/` chứa kết quả chạy thử sáu notebook theo profile smoke. Mỗi ca dùng 2 ảnh train, 4 ảnh validation và 4 ảnh test. Có bảng cho [CIFAR‑10 binary chính thức](verification/comparison_official_binary.csv) và [mẫu CIFAR‑10 PNG](verification/comparison_all.csv). Archive binary được kiểm tra bằng SHA‑256 và loader xác nhận split đầy đủ 45.000/5.000/10.000 trước khi lấy mẫu. [Checksum do TensorFlow Datasets công bố](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/cifar10.txt) · [Nguồn mẫu PNG](https://huggingface.co/datasets/uoft-cs/cifar10)

Hai ca Posit8 cũng đã chạy thử với ResNet‑18 chiều rộng 64 trên một ảnh mỗi split. Kiểm tra tiếp tục qua ba thư mục phiên cho ra các mảng checkpoint từng mã Posit khớp với lượt chạy liền mạch. Các kết quả smoke xác nhận đường thực thi. Độ chính xác toàn tập cần đo bằng các lượt train profile đầy đủ.

## Duy trì bộ notebook

Mã nguồn dùng chung nằm trong `src/`. Sau khi chỉnh mã, chạy `python export_notebooks.py` từ thư mục này để cập nhật cả sáu tệp. Cài `numpy>=2.0` và `Pillow>=10.0` trên máy cục bộ. Dùng `python -B -m unittest -v test_research.py` để kiểm tra RTZ, mixed-format dot, tích lũy rộng và dữ liệu calibration.
