# FashionMNIST Classification — PyTorch

Lab phân loại ảnh quần áo (10 lớp) bằng mạng neural fully-connected (PyTorch), gồm: chuẩn bị dữ liệu, EDA, huấn luyện, thử nghiệm hyperparameter, và phân tích lỗi.

## Cấu trúc project

| File | Vai trò |
|---|---|
| `lab1.ipynb` | Notebook gốc — chứa toàn bộ code chạy tuần tự trong Jupyter (data, EDA, model, training, hyperparameter search, confusion matrix...) |
| `training.py` | Bản port toàn bộ `lab1.ipynb` thành script chạy độc lập ngoài terminal (không cần mở Jupyter). Chạy xong tự lưu kết quả (ảnh, log, số liệu) vào thư mục `outputs/` |
| `build_report.py` | Đọc kết quả trong `outputs/` và nhúng vào 1 markdown cell cuối notebook — kết quả không mất khi bấm *Clear Output* |
| `xem_ket_qua.ipynb` | Notebook đơn giản, đọc trực tiếp `outputs/` để xem nhanh kết quả (không cần chạy `build_report.py`) |
| `lab1_co_ket_qua.ipynb` / `lab1_hoan_chinh.ipynb` / `lab1_code_va_ketqua.ipynb` | Các bản báo cáo hoàn chỉnh để nộp bài / trình bày (đã có sẵn kết quả thật) |

## Cách chạy từ đầu

1. **Cài thư viện:**
   ```
   pip install torch torchvision scikit-learn matplotlib nbformat tqdm
   ```

2. **Chạy training** (tạo model + toàn bộ kết quả):
   ```
   python training.py
   ```
   Kết quả được lưu vào:
   - `models/fashionmnist_model.pth` — model đã huấn luyện
   - `outputs/` — biểu đồ loss/accuracy, confusion matrix, classification report, metrics.json

   > Nếu gặp lỗi tải dataset (`fashion-mnist.s3-website...`), xem mục **Lỗi thường gặp** bên dưới.

3. **(Tuỳ chọn) Nhúng kết quả vào notebook để trình bày:**
   ```
   python build_report.py lab1.ipynb lab1_co_ket_qua.ipynb outputs
   ```
   Mở file `lab1_co_ket_qua.ipynb` để xem/nộp bài.

## Tóm tắt các bước trong lab

0. Cài đặt thư viện, import
1. Chuẩn bị dữ liệu (tải FashionMNIST, chia train/val/test 54,000 / 6,000 / 10,000)
1b. EDA — khám phá dữ liệu (phân bố nhãn, ảnh mẫu, ảnh trung bình theo lớp, ma trận tương quan)
2. Định nghĩa model (mạng fully-connected: Linear → BatchNorm → ReLU → Dropout)
3. Loss function (CrossEntropyLoss) + Optimizer (Adam)
4-5. Vòng lặp training 10 epoch + validation
6. Lưu / tải lại model
7. Biểu đồ Loss/Accuracy theo epoch
8. So sánh Predicted vs Actual
9. Thử nghiệm 4 cấu hình hyperparameter (batch size, hidden size, dropout, learning rate)
10. Confusion Matrix + Classification Report

## Kết quả chính

- **Baseline** (10 epoch): Test accuracy = **0.8835**
- **Cấu hình hyperparameter tốt nhất** (batch size 128, 5 epoch): Test accuracy = **0.8773**
- Lớp dễ nhầm nhất: **Shirt** (hay lẫn với T-shirt/top, Pullover, Coat)
- Lớp phân loại tốt nhất: **Trouser, Bag, Sandal, Ankle boot**

## Lỗi thường gặp

**Lỗi tải dataset FashionMNIST** (`urlopen error`, `HTTP Error 400/403`):
- Trên máy cá nhân: `training.py` đã tự đổi sang mirror GitHub ổn định hơn.
- Trên Kaggle Notebook: cần bật **Internet = On** trong Session options, hoặc dùng dataset FashionMNIST có sẵn qua **Add Data**.

**`ModuleNotFoundError: No module named 'nbformat'`:**
```
pip install nbformat
```
