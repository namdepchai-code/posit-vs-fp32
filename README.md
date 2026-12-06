# Posit trong mạng nơ-ron

Hai phần thực nghiệm đối chiếu Posit với FP32. [Báo cáo PowerPoint 25 slide](docs/PositNN_Thuc_nghiem_Noi_tiep_ResNet18_CIFAR10.pptx) · [Bản PDF](docs/PositNN_Thuc_nghiem_Noi_tiep_ResNet18_CIFAR10.pdf)

| Phần | Thiết lập | Mã nguồn và notebook | Kết quả đã chạy |
| --- | --- | --- | --- |
| LeNet‑5 trên Fashion‑MNIST | 13 cấu hình · 50 epoch · Tesla T4 ×2 · seed 2026 | [Mã nguồn và notebook](xldl11/) · [Hướng dẫn Kaggle](xldl11/README_KAGGLE_T4X2.md) | [Bảng so sánh](xldl11/Tong_hop_PositNN_Kaggle/comparison.csv) · [Excel](xldl11/Tong_hop_PositNN_Kaggle/PositNN_comparison.xlsx) |
| ResNet‑18 trên CIFAR‑10 | 9 cấu hình huấn luyện · 19 cấu hình suy luận · 70 epoch · Tesla T4 · seed 17 | [Notebook Kaggle](Posit_Kaggle_Parallel/) | [Bảng kết quả gộp](results/cifar10/summary.csv) · [Từng cấu hình](results/cifar10/results_per_seed.csv) · [Dữ liệu gốc theo lượt](results/cifar10/parts/) |

## LeNet‑5 trên Fashion‑MNIST

1. Import các notebook 01–07 trong [notebooks_t4x2](xldl11/notebooks_t4x2/) vào Kaggle. Gắn bộ Fashion‑MNIST của Zalando và chọn **GPU T4 x2**. Chạy 01 trước để có checkpoint FP32 dùng lại trong 07. [Fashion-MNIST trên Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
2. Gắn các đầu ra đã lưu vào notebook 08 và chạy trên CPU. [Bảng từng cặp](xldl11/results_t4x2/) và [bộ kết quả tổng hợp](xldl11/Tong_hop_PositNN_Kaggle/) có sẵn để đối chiếu slide.
3. Để chạy bản CPU PositNN gốc, dùng các notebook 01–03 ở ngay trong xldl11 và gắn [PositNN_Kaggle_Input.zip](xldl11/PositNN_Kaggle_Input.zip), chứa mã nguồn và bốn tệp IDX. [Hướng dẫn bản CPU](xldl11/README_KAGGLE.md)

## ResNet‑18 trên CIFAR‑10

1. Import notebook 01–05 trong [Posit_Kaggle_Parallel](Posit_Kaggle_Parallel/), gắn CIFAR‑10 PNG, chọn GPU, rồi giữ profile slides, seed 17 và split 45.000 / 5.000 / 10.000. [Dataset CIFAR-10 PNG](https://www.kaggle.com/datasets/swaroopkml/cifar10-pngs-in-folders)
2. Để suy luận, chạy notebook 06 với CIFAR‑10 và ZIP đầu ra T00. ZIP chứa checkpoint FP32 ở epoch 60, dùng chung cho 19 cấu hình. [Notebook 06](Posit_Kaggle_Parallel/06_Inference_Tu_T00.ipynb) · [ZIP đầu ra T00](kaggle_outputs/Posit_ResNet18_CIFAR10_Part_slides_T00.zip)
3. Để gộp kết quả trên Kaggle, gắn cả sáu ZIP đầu ra rồi chạy notebook 07 trên CPU. Trên máy, mở 07 với thư mục làm việc là thư mục chứa README này hoặc trỏ INPUT_DIR tới kaggle_outputs. [Sáu ZIP gốc](kaggle_outputs/) · [Notebook 07](Posit_Kaggle_Parallel/07_Gop_Ket_Qua.ipynb)
4. Trong [results/cifar10](results/cifar10/), curves.csv ghi số liệu từng epoch, layers.csv ghi chẩn đoán lượng tử hóa, confusion.csv ghi ma trận nhầm lẫn và timing_samples.csv lưu từng lượt đo.

## Các biến thể CIFAR‑10

Các thư mục dưới đây có mã và notebook cho những thiết lập bổ sung từ dự án. Mỗi thiết lập có giao thức riêng.

- Runner và kiểm thử cục bộ cho [ResNet‑18 dùng số học Posit toàn bộ](Posit_ResNet18_Full_Posit/).
- Notebook 70 epoch và mã nguồn cho [so sánh FP32 với Posit theo Lu và cộng sự](ResNet18_CIFAR10_FP32_vs_Posit_Lu2019_70ep/).
- Notebook so sánh số bit và tham số es cho [Nghiên cứu 2 · 70 epoch](Nghien_Cuu_2_CIFAR10_70ep_Phan6/), [Posit toàn bộ](Nghien_Cuu_2_Full_Posit_CIFAR10/) và [12 cấu hình Kaggle](Nghien_Cuu_2_Kaggle_12_Cau_Hinh_70ep/).
- [Notebook gộp và biến thể 180 epoch](other_notebooks/).

## Đưa lên GitHub

Giải nén rồi đưa nội dung thư mục PositNN_Experiments vào repo. Dùng Git hoặc GitHub Desktop để commit và push toàn bộ. Hai ZIP dùng cho Kaggle lớn hơn giới hạn 25 MiB/tệp khi tải qua trình duyệt. [Giới hạn tải tệp của GitHub](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)

Giấy phép của PositNN, Universal và Fashion‑MNIST có trong [vendor](xldl11/vendor/) và [data](xldl11/data/).
