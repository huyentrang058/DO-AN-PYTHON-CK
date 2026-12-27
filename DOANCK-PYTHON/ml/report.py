"""Tạo 'Báo cáo phần mô hình' (Word) từ kết quả thực tế của lần chạy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import FIG_DIR
from reportkit import DocKit


class ModelReportBuilder:
    """Dựng báo cáo phần mô hình từ metrics, bảng và danh sách biểu đồ (có nhận xét)."""

    def __init__(self, metrics: dict, plan_table: pd.DataFrame, summary: pd.DataFrame, importance: pd.DataFrame,
                 charts: list, class_diagram=None, fig_dir=FIG_DIR):
        self.m, self.plan, self.summary, self.imp = metrics, plan_table, summary, importance
        self.charts, self.diagram, self.fig_dir = charts, class_diagram, Path(fig_dir)

    def build(self, out_path):
        k, m = DocKit(), self.m
        te, tr = m["test"], m["train"]
        k.para("BÁO CÁO PHẦN MÔ HÌNH DỰ ĐOÁN ĐIỂM", bold=True, center=True, size=16)
        k.para("Người thực hiện: Lê Ngọc Bảo Quyên – MSSV 67132800", italic=True, center=True)

        k.heading("1. Mục tiêu và phạm vi", 1)
        k.para("Phần này xây dựng mô hình học máy có giám sát dự đoán điểm thi cuối kỳ (Exam_Score) từ hồ sơ sinh viên, "
               "để làm “hàm dự đoán” cho thuật toán phản thực của đề tài. Đầu vào là dữ liệu đã làm sạch của phần EDA; đầu ra là một tệp mô hình "
               "dạng Pipeline (tiền xử lý + mô hình) cùng bộ chỉ số MAE, RMSE, R².")

        k.heading("2. Tiền xử lý dữ liệu cho mô hình", 1)
        k.heading("2.1. Kiểm tra dữ liệu đầu vào", 2)
        k.para("Trước khi huấn luyện, lớp SchemaValidator kiểm tra: đủ các cột bắt buộc; ép kiểu số cho các cột số; không còn ô thiếu; "
               "các biến có thứ tự chỉ chứa giá trị hợp lệ; điểm thi nằm trong khoảng 0–100. Tên cột và giá trị chuỗi được chuẩn hóa khoảng trắng "
               "bằng biểu thức chính quy. Nếu có sai, hệ thống ném ngoại lệ SchemaError kèm danh sách lỗi cụ thể thay vì để mô hình chạy trên dữ liệu sai.")
        k.heading("2.2. Mã hóa biến phân loại và chuẩn hóa", 2)
        k.para("Các biến được xử lý theo bảng dưới đây. Biến phân loại có thứ tự được mã hóa theo đúng thứ tự tự nhiên (ví dụ Low < Medium < High) "
               "để giữ thông tin về mức độ; biến không thứ tự và nhị phân dùng One-Hot; biến số được chuẩn hóa bằng StandardScaler.")
        compact = (self.plan.groupby(["Loại biến", "Cách xử lý"], sort=False)["Cột"].apply(lambda s: ", ".join(s)).reset_index()[["Loại biến", "Cột", "Cách xử lý"]])
        k.table(compact, "Kế hoạch mã hóa và chuẩn hóa", size=9.5, widths=[3.2, 6.6, 6.2], left=("Cột", "Cách xử lý", "Loại biến"))
        k.para("Việc chuẩn hóa không bắt buộc với mô hình dựa trên cây nhưng vẫn được đưa vào Pipeline để bộ tiền xử lý hoàn chỉnh, "
               "dễ thay mô hình khác khi cần. Quan trọng hơn, các tham số chuẩn hóa chỉ học từ tập huấn luyện (do nằm trong Pipeline) nên không có rò rỉ dữ liệu từ tập kiểm tra.")

        k.heading("3. Chia dữ liệu", 1)
        k.para(f"Dữ liệu được chia ngẫu nhiên 80% huấn luyện ({m['n_train']:,} dòng) và 20% kiểm tra ({m['n_test']:,} dòng), "
               "cố định random_state = 42 để kết quả tái lập được. Tập kiểm tra không tham gia bất kỳ bước học nào.")

        k.heading("4. Huấn luyện mô hình", 1)
        p = m["params"]
        k.para("Nhóm sử dụng một mô hình duy nhất là Gradient Boosting Regressor, vì mô hình này xử lý tốt hỗn hợp biến số và biến phân loại đã mã hóa, "
               "nắm bắt được quan hệ phi tuyến và cho dự đoán ổn định khi được gọi lặp lại nhiều lần trong thuật toán phản thực. "
               f"Siêu tham số: n_estimators = {p['n_estimators']}, learning_rate = {p['learning_rate']}, max_depth = {p['max_depth']}, "
               f"subsample = {p['subsample']}, random_state = {p['random_state']}.")
        if m.get("tuned"):
            k.para(f"Các siêu tham số trên được tinh chỉnh bằng GridSearchCV (kiểm định chéo 3 lần, tiêu chí R²) trên tập huấn luyện; "
                   f"bộ tốt nhất tìm được là {m['best_params']}.")
        else:
            k.para("Báo cáo này dùng bộ siêu tham số mặc định đã chọn trước. Có thể tinh chỉnh thêm bằng tùy chọn --tune của chương trình huấn luyện.")

        k.heading("5. Đánh giá mô hình", 1)
        k.table(self.summary, "Kết quả MAE, RMSE, R² trên tập huấn luyện và tập kiểm tra", widths=[5, 3.6, 3.6, 3.8])
        gap = tr["R2"] - te["R2"]
        lvl = "tốt" if te["R2"] >= .7 else "khá" if te["R2"] >= .5 else "ở mức trung bình"
        ovf = ("không có dấu hiệu quá khớp đáng kể" if gap < .05 else "chênh lệch nhỏ, chưa đáng lo ngại" if gap < .1 else "có dấu hiệu quá khớp nhẹ")
        k.para(f"Trên tập kiểm tra, mô hình đạt MAE = {te['MAE']:.2f}, RMSE = {te['RMSE']:.2f}, R² = {te['R2']:.2f}: mô hình giải thích được khoảng "
               f"{te['R2']*100:.0f}% phương sai của điểm thi (mức {lvl}); sai số tuyệt đối trung bình khoảng {te['MAE']:.2f} điểm trên thang 100. "
               f"Chênh lệch R² giữa tập huấn luyện và kiểm tra là {gap:.3f} ({ovf}). Kiểm định chéo 5 lần cho R² = {m['cv_r2_mean']:.2f} ± {m['cv_r2_std']:.2f}.")
        k.heading("5.1. Các biểu đồ đánh giá", 2)
        for c in self.charts:
            k.figure(self.fig_dir / c["file"], f"{c['title']} ({c['kind']})", width=12.5)
            k.para("Nhận xét: " + c["comment"], indent=False)

        k.heading("6. Lưu mô hình", 1)
        k.para("Toàn bộ Pipeline được lưu thành hai tệp: models/student_model.joblib và models/student_model.pkl. Sau khi lưu, chương trình nạp lại cả hai tệp "
               "và kiểm tra dự đoán trùng khớp với mô hình gốc. Bạn phụ trách phản thực và giao diện chỉ cần nạp tệp và gọi predict trên DataFrame có đủ các cột đầu vào "
               "với tên cột và giá trị giống dữ liệu gốc.")

        k.heading("7. Thiết kế mã nguồn", 1)
        k.para("Mã nguồn tổ chức thành gói ml/ gồm các lớp có quan hệ kết hợp và kế thừa:", indent=False)
        k.table(pd.DataFrame([
            ["DataReader", "data_io.py", "Đọc CSV/Excel/JSON; ném DataLoadError khi lỗi"],
            ["ResultWriter", "data_io.py", "Ghi bảng ra CSV, Excel, JSON; ném OutputWriteError khi lỗi"],
            ["SchemaValidator", "preprocessing.py", "Kiểm tra cấu trúc, chuẩn hóa chuỗi bằng regex; ném SchemaError"],
            ["FeatureBuilder", "preprocessing.py", "Dựng bộ mã hóa + chuẩn hóa; các @property chia nhóm cột"],
            ["DataSplitter", "preprocessing.py", "Chia 80/20, trả về Split (namedtuple)"],
            ["ModelTrainer", "trainer.py", "Dựng Pipeline, tinh chỉnh, huấn luyện, kiểm định chéo (kết hợp FeatureBuilder)"],
            ["ModelEvaluator", "trainer.py", "Tính MAE, RMSE, R² bằng NumPy; bảng độ quan trọng của biến"],
            ["ModelStore", "trainer.py", "Lưu/nạp .joblib và .pkl; ném ModelIOError"],
            ["MLVisualizer", "visualizer.py", "Vẽ 8 biểu đồ Matplotlib kèm nhận xét"],
            ["MLProjectError và 5 lớp con", "exceptions.py", "Hệ thống ngoại lệ tự định nghĩa (kế thừa)"],
        ], columns=["Lớp", "Tệp", "Trách nhiệm"]), "Các lớp của gói ml", size=9.5, widths=[4.2, 3.2, 8.6], left=("Lớp", "Tệp", "Trách nhiệm"))
        if self.diagram and Path(self.diagram).exists():
            k.figure(self.diagram, "Sơ đồ lớp của gói ml", width=15.5)
        k.para("Các điểm dễ phát sinh lỗi (đọc file, ép kiểu, ghi file, lưu/nạp mô hình) đều được bọc bằng try–except–else–finally và chuyển thành ngoại lệ tự định nghĩa "
               "có thông báo tiếng Việt rõ ràng.")

        k.heading("8. Kết luận và hạn chế", 1)
        k.bullets([
            f"Mô hình Gradient Boosting đạt R² = {te['R2']:.2f}, MAE = {te['MAE']:.2f} điểm trên tập kiểm tra và ổn định qua kiểm định chéo.",
            "Pipeline tiền xử lý + mô hình được đóng gói thành một tệp duy nhất, sẵn sàng để thuật toán phản thực và ứng dụng web sử dụng.",
            "Hạn chế: mô hình học mối liên hệ thống kê chứ không phải quan hệ nhân quả; chỉ dùng một mô hình nên chưa so sánh với phương pháp khác; "
            "dữ liệu công khai trên Kaggle có thể chưa phản ánh đầy đủ sinh viên thực tế.",
        ])
        k.save(out_path)
        return Path(out_path)
