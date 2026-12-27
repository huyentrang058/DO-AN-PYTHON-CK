# Đồ án: Dự đoán điểm và gợi ý lộ trình cải thiện (Constrained Counterfactual Optimization)

## Cấu trúc mã nguồn
| Thành phần | Tệp | Người phụ trách |
|---|---|---|
| Chương trình chính | `main.py` | cả nhóm |
| EDA, làm sạch dữ liệu | `eda/` (data_loader, cleaner, analyzer, visualizer, report, pipeline) + `EDA_TranHuyenTrang.ipynb` | Huyền Trang |
| Machine Learning | `ml/` (exceptions, data_io, preprocessing, trainer, visualizer, report) + `train_model.py` + `02_Machine_Learning.ipynb` | Bảo Quyên |
| Thuật toán phản thực, giao diện | `counterfactual.py`, `app.py` (giao diện của Anh Anh), `test_counterfactual.py`, `03_Counterfactual_Optimization.ipynb` | Anh Anh |
| Dùng chung | `config.py`, `reportkit.py`, `make_diagrams.py`, `build_report.py`, `build_slides.py`, `build_qa.py`, `test_ml.py`, `test_eda.py` | |

## Cách chạy
```
pip install -r requirements.txt
# Dữ liệu: tải từ Kaggle (Student Performance Factors) -> StudentPerformanceFactors.csv cùng thư mục này
#   tự động: pip install kagglehub rồi python main.py data   |   hoặc tải thủ công
#   chạy thử khi chưa có dữ liệu: python make_sample_data.py  (tạo data/sample/..., dữ liệu mô phỏng chỉ để thử)
python main.py all            # eda -> train -> diagrams -> test -> report -> slides
streamlit run app.py          # chạy ứng dụng web
```
**Trước khi nộp:** mở 2 notebook, chọn Run All trên dữ liệu thật và LƯU để kết quả hiển thị sẵn trong file .ipynb.
Chạy từng bước: `python main.py eda | train | diagrams | test | report` (thêm `--tune` cho bước train).
Hoặc mở từng notebook (đặt cùng thư mục với config.py) và Run All.

Chụp 2 ảnh giao diện lưu vào `output/screenshots/` (giao_dien_1.png, ...) rồi `python main.py report` để báo cáo tự chèn ảnh.

## Kết quả sinh ra
- `data/clean/StudentPerformanceFactors_cleaned.csv`: dữ liệu sạch
- `models/student_model.joblib` và `.pkl`, `models/metrics.json`
- `output/tables`, `output/figures` (bảng, biểu đồ), `output/BaoCao_EDA_TranHuyenTrang.docx`, `output/BaoCao_Phan_Mo_Hinh.docx`
- `BaoCao_BTL_DuDoanDiem_PhanThuc.docx`: báo cáo tổng (15–25 trang); `output/Slide_ThuyetTrinh.pptx`: slide 13 trang; `output/CauHoi_Van_Dap.docx`: câu hỏi ôn vấn đáp

## Dùng mô hình đã lưu
```python
import joblib, pandas as pd
model = joblib.load("models/student_model.joblib")
score = model.predict(pd.DataFrame([hoso]))[0]   # hoso: dict đủ 19 cột đầu vào, tên và giá trị như dữ liệu gốc
```

## Ghi chú
- Ba notebook đã được chạy sẵn trên dữ liệu Kaggle thật (file `StudentPerformanceFactors.csv`) và lưu kết quả. Chạy lại: mở notebook, Run All.
- Thư mục `data/`, `models/`, `output/` là kết quả của lần chạy `python main.py all` trên dữ liệu thật (bảng, biểu đồ, mô hình, báo cáo, slide).
- Nếu khi nạp mô hình thấy cảnh báo `InconsistentVersionWarning` (khác phiên bản scikit-learn giữa các máy), chạy lại `python main.py train` để mô hình được lưu bằng phiên bản trên máy bạn.
