# PositNN · LeNet-5 trên Fashion-MNIST

Mã chính là **PositNN của Raposo, Tomás và Roma**. Gói gồm mô hình LeNet-5 và các header PositNN tại commit `64718d7642b11cc6a255f0de68b6435f0f803145`, cùng fork Universal tại `47c4f9ba123c40d5a6cb52a067790e183847f31d`. Cầu nối C++ gọi trực tiếp mô hình, cross-entropy, backward và SGD của tác giả. Bản build thêm phương thức đọc và ghi momentum để khôi phục checkpoint. FP32 chạy bằng PyTorch với kiến trúc và lịch huấn luyện tương ứng. [Mã PositNN](https://github.com/hpc-ulisboa/posit-neuralnet/tree/64718d7642b11cc6a255f0de68b6435f0f803145) · [Universal](https://github.com/gonced8/universal/tree/47c4f9ba123c40d5a6cb52a067790e183847f31d) · [Bài báo, mục 4](https://arxiv.org/pdf/2105.00053)

## Chạy trên Kaggle

1. Tạo một Kaggle Dataset riêng và tải **PositNN_Kaggle_Input.zip** lên. Tệp này đã chứa mã nguồn, giấy phép và Fashion-MNIST.
2. Import notebook `.ipynb` vào Kaggle Code, gắn Dataset đó bằng **Add Input**, rồi để **Accelerator = None**. Internet có thể tắt.
3. Chạy notebook 01 với `PROFILE = "pilot"`. Có thể đổi `GROUP` từ `"uniform"` thành `"all"` để chạy đủ 13 cấu hình trong cùng phiên. Notebook 02 chạy riêng các nhóm quire và hỗn hợp. Pilot đo 64 ảnh train và 64 ảnh test trên mỗi cấu hình. Accuracy pilot dùng để kiểm tra pipeline.
4. Đổi `PROFILE = "full"` cho toàn bộ 60.000 ảnh train và 10.000 ảnh test. Mốc mặc định là 10 epoch, với ngân sách 6 giờ cho lượt chạy. Xem ước tính pilot của backend đã chọn trước khi đặt số epoch.
5. Notebook 03 hiển thị và xuất báo cáo. Nếu chạy hai notebook trong hai phiên, **Save Version** từng notebook rồi gắn cả hai Notebook Outputs vào notebook 03. Chọn cùng backend, profile và số luồng. Kết quả nằm trong `/kaggle/working/positnn_runs` hoặc `/kaggle/working/positnn_report`. [Hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## Chọn backend và số epoch

| Thiết lập | Cách chạy |
| --- | --- |
| `BACKEND = "upstream"` | Mặc định. Dùng mã C++ PositNN và Universal gốc. Chạy pilot để ước tính thời gian trên CPU Kaggle. |
| `BACKEND = "fast"` | Backend mô phỏng tối ưu cho lượt chạy có giới hạn thời gian. Khi tắt quire, làm tròn tích và tổng ở từng phép. Khi dùng quire, chứng nhận kết quả bằng cận sai số và tính lại bằng số nguyên nếu cần. Các đầu ra lưu riêng theo backend. |
| `EPOCHS = 10` | Mốc của bài báo. Xem số epoch hoàn tất của mỗi cấu hình trong `run_status.json` và `comparison.csv`. |

Trên máy kiểm tra, nguồn gốc P8E0 mất khoảng 4,5 giây huấn luyện 128 ảnh, tương đương khoảng 35 phút cho một epoch train trước khi tính test. Đây là phép ngoại suy, và tốc độ máy Kaggle có thể khác. Với mục tiêu chạy nhiều cấu hình trong một phiên 6 giờ, dùng pilot `fast` để chọn số epoch. Trình chạy hoàn thành một epoch cho từng cấu hình trước, rồi tiếp tục đến mốc đã chọn. Nếu hết ngân sách giữa epoch, trình chạy giữ checkpoint của epoch hoàn tất gần nhất.

## Dữ liệu và thí nghiệm

**Fashion_MNIST_IDX.zip** là bản dataset riêng. Bốn tệp IDX/GZIP là bản phân phối của Zalando, chứa 60.000 ảnh train và 10.000 ảnh test, kích thước 28×28 với 10 lớp. Mã đọc kiểm tra MD5 và header, dùng split chính thức, mean 0,2860 và std 0,3300. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

| Notebook | Cấu hình |
| --- | --- |
| 01 | FP32, P16E1, P12E1, P10E1, P8E0 |
| 02 · Quire đồng nhất | Q-P10E1, Q-P8E0, Q-P8E1, Q-P8E2 |
| 02 · Quire hỗn hợp | O12L8, O12L12, O12L10, O10L10 |
| 03 | So sánh ở epoch chung, sai khác với bài báo, đồ thị, ma trận nhầm lẫn và đọc trọng số |

Train batch 64, test batch 1024, seed 2026, SGD momentum 0,5, learning rate 1/16 giảm một nửa sau mỗi bốn epoch. OxLy dùng x bit cho optimizer, y bit cho loss và posit(8,2) cho forward, backward và gradient. Tham chiếu của bài báo ở epoch 10 là 90,42% FP32 và 90,25% O12L10.

## Đầu ra

- `comparison.csv` và `PositNN_comparison.xlsx` ghi accuracy, ảnh/giây, giây/epoch, RAM đỉnh, kích thước trọng số, dung lượng checkpoint và số epoch thực tế.
- `epochs_all.csv`, `per_class.csv`, `confusion_all.csv` và các PNG lưu dữ liệu từng epoch và từng lớp.
- Mỗi cấu hình có `latest.pt` để tiếp tục train, trọng số `.bin` dùng cho inference, `weights.json` mô tả layout và `final.json` lưu môi trường đo.
- RAM đỉnh gồm dữ liệu, vùng đệm và thư viện của tiến trình. Tệp trọng số đóng gói thể hiện dung lượng lưu trữ. Tốc độ đo trên CPU của runtime đang chạy. Khi gộp kết quả từ nhiều phiên, xem CPU và số luồng trong `final.json` trước khi đối chiếu tốc độ.
