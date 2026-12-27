"""Tạo BÁO CÁO ĐẦY ĐỦ (Word) theo mẫu cấu trúc của giảng viên, tự điền số liệu thật từ kết quả đã chạy.

Thứ tự chạy trước khi tạo báo cáo:
  1. EDA_TranHuyenTrang.ipynb  (Run All)   -> dữ liệu sạch, bảng, biểu đồ EDA
  2. python train_model.py                  -> mô hình + MAE/RMSE/R²
  3. python make_diagrams.py                -> sơ đồ kiến trúc, sơ đồ lớp
  4. python test_counterfactual.py          -> bảng kiểm thử
  5. (tùy chọn) chụp ảnh giao diện Streamlit lưu vào output/screenshots/giao_dien_1.png, giao_dien_2.png ...
  6. python build_report.py
"""
import json
import re
import sys

import numpy as np
import pandas as pd

from reportkit import DocKit
from config import BASE, DEMOGRAPHIC, EDA_CHARTS_JSON, EDA_COMMENTS_JSON, HABIT_CFG, HABITS, METRICS_PATH, ML_CHARTS_JSON

FIG = BASE / "output" / "figures"
TAB = BASE / "output" / "tables"
SHOT = BASE / "output" / "screenshots"
OUT = BASE / "BaoCao_BTL_DuDoanDiem_PhanThuc.docx"

# ------------------------------------------------------------------ kiểm tra đầu vào
need = {
    "EDA (chạy notebook)": [TAB / "01_bang_mo_ta_cot.csv", TAB / "09_xep_hang_yeu_to_anh_huong.csv",
                            EDA_COMMENTS_JSON, EDA_CHARTS_JSON],
    "Mô hình (python train_model.py)": [METRICS_PATH, TAB / "ml_importance.csv", TAB / "ml_encoding_plan.csv", ML_CHARTS_JSON],
    "Sơ đồ (python make_diagrams.py)": [FIG / "diagram_architecture.png", FIG / "diagram_class.png", FIG / "diagram_class_ml.png", FIG / "diagram_class_eda.png", FIG / "diagram_flow.png"],
    "Kiểm thử (python test_counterfactual.py)": [TAB / "test_cases.csv", TAB / "test_profiles.csv"],
}
missing = {k: [p.name for p in v if not p.exists()] for k, v in need.items()}
missing = {k: v for k, v in missing.items() if v}
if missing:
    print("Chưa đủ dữ liệu để tạo báo cáo. Hãy chạy các bước sau trước:")
    for k, v in missing.items():
        print(f"  - {k}: thiếu {', '.join(v)}")
    sys.exit(1)

rd = lambda n: pd.read_csv(TAB / f"{n}.csv")
schema_t, missing_t, dup_t = rd("01_bang_mo_ta_cot"), rd("02_bang_thong_ke_du_lieu_thieu"), rd("03_ket_qua_kiem_tra_trung_lap")
range_t, iqr_t, impute_t = rd("04a_bat_thuong_khoang_gia_tri"), rd("04c_ngoai_lai_IQR"), rd("05_bang_xu_ly_du_lieu_thieu")
sum_t, desc_t, rank_t, grp_t = rd("06_tong_ket_truoc_sau_lam_sach"), rd("07a_thong_ke_mo_ta_bien_so"), rd("09_xep_hang_yeu_to_anh_huong"), rd("10_so_sanh_nhom_bien")
imp_t, mlm_t, enc_t = rd("ml_importance"), rd("ml_metrics"), rd("ml_encoding_plan")
ML_CHARTS = json.loads(ML_CHARTS_JSON.read_text(encoding="utf-8"))
cases_t, prof_t = rd("test_cases"), rd("test_profiles")
N = json.loads(EDA_COMMENTS_JSON.read_text(encoding="utf-8"))
EDA_CHARTS = json.loads(EDA_CHARTS_JSON.read_text(encoding="utf-8"))
M = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
te, tr = M["test"], M["train"]

n_rows_raw = int(sum_t.loc[sum_t["Chỉ tiêu"] == "Số dòng", "Trước xử lý"].iloc[0])
n_rows = int(sum_t.loc[sum_t["Chỉ tiêu"] == "Số dòng", "Sau xử lý"].iloc[0])
n_cols = int(sum_t.loc[sum_t["Chỉ tiêu"] == "Số cột", "Sau xử lý"].iloc[0])

# ------------------------------------------------------------------ dựng tài liệu (dùng chung reportkit.DocKit)
kit = DocKit()
P, PH, B, H = kit.para, kit.placeholder, (lambda t: kit.bullets([t])), kit.heading
CODE, pagebreak, listing = kit.code, kit.pagebreak, kit.bullets


def TABLE(df, title, size=10, widths=None, left=(), cap=True):
    kit.table(df, title, size=size, widths=widths, left=left, numbered=cap)


def FIGURE(path, title, width=15):
    kit.figure(path, title, width, max_width=15.5 if "diagram_" in str(path) else 10)


# ------------------------------------------------------------------ 1. TRANG BÌA
for txt in ("[TÊN TRƯỜNG]", "KHOA [TÊN KHOA]"):
    kit.para(txt, bold=True, align="center", indent=False, size=14, highlight=True)
for _ in range(3): kit.doc.add_paragraph()
P("BÁO CÁO BÀI TẬP LỚN", bold=True, align="center", size=20)
P("Môn học: LẬP TRÌNH PYTHON CHO HỌC MÁY", bold=True, align="center", size=14)
for _ in range(2): kit.doc.add_paragraph()
P("ĐỀ TÀI", bold=True, align="center", size=13)
P("XÂY DỰNG HỆ THỐNG DỰ ĐOÁN KẾT QUẢ HỌC TẬP CỦA SINH VIÊN VÀ GỢI Ý LỘ TRÌNH CẢI THIỆN CÁ NHÂN HÓA "
  "DỰA TRÊN THUẬT TOÁN TỐI ƯU HÓA PHẢN THỰC CÓ RÀNG BUỘC", bold=True, align="center", size=16)
for _ in range(2): kit.doc.add_paragraph()
P("Nhóm sinh viên thực hiện:", bold=True, align="left", indent=False)
TABLE(pd.DataFrame({"STT": [1, 2, 3], "MSSV": ["67133670", "67132800", "67134436"],
                    "Họ và tên": ["Trần Huyền Trang", "Lê Ngọc Bảo Quyên", "Nguyễn Phương Anh Anh"],
                    "Nhiệm vụ chính": ["EDA và xử lý dữ liệu", "Machine Learning (mô hình dự đoán)", "Thuật toán phản thực và giao diện"]}),
      "Thông tin nhóm sinh viên", size=11, left=("Họ và tên", "Nhiệm vụ chính"), widths=[1.2, 2.6, 5, 7], cap=False)
P("Giảng viên hướng dẫn: [HỌ TÊN GIẢNG VIÊN]", align="left", indent=False, highlight=True)
P("Học kỳ [..] – Năm học [20..–20..]", align="left", indent=False, highlight=True)
pagebreak()

# ------------------------------------------------------------------ 2. MỤC LỤC
P("MỤC LỤC", bold=True, align="center", size=15)
kit.toc(); kit.page_numbers()
pagebreak()

# ------------------------------------------------------------------ 3. GIỚI THIỆU
H("1. Giới thiệu project", 1)
H("1.1. Mục tiêu của project", 2)
P("Kết quả học tập là một trong những thước đo quan trọng nhất của sinh viên, nhưng điểm số chịu tác động của rất nhiều yếu tố: "
  "một số yếu tố sinh viên có thể thay đổi (giờ tự học, chuyên cần, giờ ngủ, học phụ đạo, vận động) và một số yếu tố nằm ngoài tầm kiểm soát "
  "(thu nhập gia đình, học vấn phụ huynh, khoảng cách đến trường). Một lời khuyên chung chung như “hãy học chăm hơn” không tính đến sự khác nhau này "
  "và không cho biết cần thay đổi bao nhiêu thì đủ. Project hướng tới việc đưa ra lời khuyên cụ thể, cá nhân hóa và khả thi.")
P("Các mục tiêu cụ thể của project:", indent=False)
listing([
    "Khám phá và phân tích dữ liệu: làm rõ tác động của nhóm yếu tố hành vi và nhóm yếu tố nhân khẩu học đến điểm thi cuối kỳ.",
    "Xây dựng mô hình học máy có giám sát để dự đoán điểm thi cuối kỳ, đánh giá bằng MAE, RMSE và R².",
    "Phát triển thuật toán Tối ưu hóa phản thực có ràng buộc (Constrained Counterfactual Optimization): giải bài toán ngược để đề xuất Top 3 phương án "
    "điều chỉnh thói quen khả thi, tốn ít công sức nhất giúp sinh viên đạt điểm mục tiêu, trong khi giữ nguyên các yếu tố nhân khẩu học bất biến.",
    "Xây dựng ứng dụng web minh họa bằng Streamlit để nhập hồ sơ sinh viên, đặt điểm mục tiêu và xem 3 gợi ý.",
])
H("1.2. Phạm vi và giới hạn", 2)
listing([
    f"Dữ liệu: bộ Student Performance Factors (Kaggle), {n_rows_raw:,} bản ghi, {n_cols} thuộc tính; chưa đối chiếu với dữ liệu thực tế của trường.",
    "Mô hình: một mô hình hồi quy duy nhất (Gradient Boosting) dự đoán điểm thi cuối kỳ; không so sánh nhiều mô hình theo hướng dẫn của giảng viên.",
    "Thuật toán gợi ý: chỉ điều chỉnh 5 thói quen, tối đa 2 thói quen mỗi phương án, theo bước nguyên; hoàn cảnh nhân khẩu học luôn được giữ nguyên.",
    "Kết quả gợi ý dựa trên mối liên hệ thống kê mà mô hình học được, không phải bằng chứng nhân quả; ứng dụng chỉ mang tính tham khảo, minh họa.",
    "Ứng dụng chạy cục bộ, không có cơ sở dữ liệu người dùng và không lưu thông tin nhập vào.",
])
H("1.3. Công nghệ sử dụng", 2)
TABLE(pd.DataFrame([
    ["Python 3", "Ngôn ngữ lập trình chính, áp dụng lập trình hướng đối tượng"],
    ["Pandas, NumPy", "Đọc, làm sạch, biến đổi dữ liệu; tính toán số học"],
    ["Matplotlib, Seaborn", "Vẽ biểu đồ phân tích và sơ đồ minh họa"],
    ["SciPy", "Kiểm định thống kê, hệ số tương quan, ANOVA"],
    ["Scikit-learn", "Pipeline tiền xử lý, Gradient Boosting, đánh giá mô hình, permutation importance"],
    ["Joblib", "Lưu và nạp mô hình đã huấn luyện"],
    ["Streamlit", "Xây dựng giao diện web tương tác"],
    ["Jupyter Notebook, VS Code", "Môi trường phát triển và trình bày EDA"],
    ["python-docx", "Tự động tạo báo cáo từ kết quả chạy thực tế"],
], columns=["Công nghệ / Thư viện", "Vai trò trong project"]), "Công nghệ sử dụng", widths=[5, 11], left=("Công nghệ / Thư viện", "Vai trò trong project"))
H("1.4. Phân công thực hiện", 2)
TABLE(pd.DataFrame([
    ["Trần Huyền Trang", "EDA và xử lý dữ liệu: đọc dữ liệu, kiểm tra thiếu/trùng/bất thường, thống kê mô tả, trực quan hóa, phân tích yếu tố ảnh hưởng"],
    ["Lê Ngọc Bảo Quyên", "Machine Learning: tiền xử lý cho mô hình, mã hóa, chuẩn hóa, chia 80/20, huấn luyện, đánh giá MAE/RMSE/R², lưu mô hình"],
    ["Nguyễn Phương Anh Anh", "Lớp đối tượng sinh viên, thuật toán phản thực, kiểm thử tính khả thi, giao diện Streamlit"],
], columns=["Thành viên", "Nội dung phụ trách"]), "Phân công công việc", widths=[4.5, 11.5], left=("Thành viên", "Nội dung phụ trách"))

# ------------------------------------------------------------------ 4. PHÂN TÍCH YÊU CẦU
H("2. Phân tích yêu cầu", 1)
H("2.1. Yêu cầu chức năng", 2)
TABLE(pd.DataFrame([
    ["FR1", "Nhập hồ sơ sinh viên", "Nhập các thói quen (giờ tự học, chuyên cần, giờ ngủ, phụ đạo, vận động), hoàn cảnh (thu nhập, học vấn phụ huynh, khoảng cách, giới tính) và các yếu tố khác bằng thanh trượt và ô chọn."],
    ["FR2", "Dự đoán điểm", "Hiển thị điểm thi cuối kỳ dự đoán cho hồ sơ đã nhập."],
    ["FR3", "Đặt điểm mục tiêu", "Cho phép chọn điểm mục tiêu và hiển thị khoảng cách so với điểm dự đoán."],
    ["FR4", "Gợi ý Top 3 phương án", "Tìm tối đa 3 phương án điều chỉnh thói quen có công sức thấp nhất để đạt mục tiêu; mỗi phương án đổi tối đa 2 thói quen."],
    ["FR5", "Giữ nguyên hoàn cảnh", "Không phương án nào thay đổi các yếu tố nhân khẩu học bất biến."],
    ["FR6", "Thông báo trạng thái", "Báo khi đã đạt mục tiêu, khi chỉ có ít hơn 3 phương án hoặc không có phương án khả thi."],
    ["FR7", "Xử lý và khám phá dữ liệu", "Đọc, làm sạch, thống kê, trực quan hóa dữ liệu và xuất dữ liệu sạch."],
    ["FR8", "Huấn luyện và lưu mô hình", "Huấn luyện, đánh giá bằng MAE/RMSE/R² và lưu mô hình ra tệp."],
], columns=["Mã", "Chức năng", "Mô tả"]), "Yêu cầu chức năng", size=10, widths=[1.3, 3.7, 11], left=("Chức năng", "Mô tả"))
H("2.2. Yêu cầu phi chức năng", 2)
TABLE(pd.DataFrame([
    ["NFR1", "Độ chính xác", f"Mô hình đạt R² trên tập kiểm tra ở mức chấp nhận được (thực tế: {te['R2']:.2f}) và sai số trung bình dễ diễn giải (MAE = {te['MAE']:.2f} điểm)."],
    ["NFR2", "Hiệu năng", "Ứng dụng phản hồi trong vài giây: toàn bộ các hồ sơ ứng viên được dự đoán trong một lần gọi mô hình (xử lý theo lô)."],
    ["NFR3", "Tính khả thi và hợp lý", "Gợi ý nằm trong giới hạn thực tế (mức tăng tối đa, giờ ngủ chỉ tăng đến tối đa 9 giờ, không vượt miền dữ liệu)."],
    ["NFR4", "Khả năng tái lập", "Cố định random_state; có requirements.txt; có thể chạy lại toàn bộ từ dữ liệu gốc."],
    ["NFR5", "Dễ bảo trì", "Mã chia module (cấu hình, mô hình, thuật toán, giao diện); thuật toán đóng gói thành lớp đối tượng."],
    ["NFR6", "Dễ sử dụng", "Giao diện trực quan với thanh trượt, chỉ cần vài thao tác để có kết quả."],
    ["NFR7", "Quyền riêng tư", "Không lưu thông tin người dùng nhập; dữ liệu chỉ xử lý cục bộ."],
], columns=["Mã", "Tiêu chí", "Mô tả"]), "Yêu cầu phi chức năng", size=10, widths=[1.3, 3.2, 11.5], left=("Tiêu chí", "Mô tả"))
H("2.3. Mô tả use case", 2)
P("Tác nhân chính của hệ thống là Sinh viên (người dùng). Giảng viên khi chấm bài cũng có thể đóng vai người dùng để kiểm thử. "
  "Các use case chính được mô tả bằng văn bản như sau.")
TABLE(pd.DataFrame([
    ["UC1", "Nhập hồ sơ sinh viên", "Mở ứng dụng", "Người dùng chọn giá trị cho thói quen, hoàn cảnh và yếu tố khác trên thanh bên.", "Hồ sơ hợp lệ được hình thành"],
    ["UC2", "Xem điểm dự đoán", "Đã có hồ sơ (UC1)", "Hệ thống nạp mô hình, dự đoán và hiển thị điểm hiện tại.", "Hiển thị điểm dự đoán"],
    ["UC3", "Đặt điểm mục tiêu", "Đã có điểm dự đoán", "Người dùng kéo thanh trượt chọn điểm mục tiêu; hệ thống hiển thị khoảng cách.", "Có điểm mục tiêu"],
    ["UC4", "Nhận 3 gợi ý cải thiện", "Đã có điểm mục tiêu", "Hệ thống chạy thuật toán phản thực, trả về tối đa 3 phương án kèm điểm dự đoán sau thay đổi và chỉ số công sức.", "Hiển thị Top 3 phương án hoặc thông báo phù hợp"],
], columns=["Mã", "Use case", "Điều kiện đầu", "Luồng chính", "Kết quả"]), "Mô tả các use case", size=9.5, widths=[1.1, 3, 2.6, 6.3, 3], left=("Use case", "Điều kiện đầu", "Luồng chính", "Kết quả"))
H("2.4. Quy trình xử lý chính (mô tả tuần tự)", 2)
P("Quy trình “nhận gợi ý cải thiện” diễn ra theo các bước sau:", indent=False)
for i, s in enumerate([
    "Người dùng nhập hồ sơ và điểm mục tiêu trên giao diện Streamlit (app.py).",
    "Giao diện tạo đối tượng StudentProfile và gọi CounterfactualOptimizer.suggest(profile, target).",
    "StudentProfile.validate() kiểm tra hồ sơ có nằm trong miền dữ liệu; sai thì báo lỗi ValueError.",
    "Optimizer dự đoán điểm hiện tại. Nếu đã đạt mục tiêu thì trả về trạng thái “achieved”.",
    "Ngược lại, Optimizer sinh các hồ sơ ứng viên bằng cách tăng dần giá trị của 1 hoặc 2 thói quen trong giới hạn khả thi.",
    "Toàn bộ hồ sơ ứng viên được đưa vào mô hình để dự đoán một lần; giữ lại các ứng viên đạt mục tiêu và mỗi thay đổi đều cần thiết.",
    "Với mỗi tổ hợp thói quen, chọn ứng viên có công sức thấp nhất; sắp xếp các tổ hợp theo công sức và lấy 3 phương án đầu.",
    "Kết quả CFResult được trả về cho giao diện và hiển thị dưới dạng 3 thẻ phương án.",
], 1):
    B(f"Bước {i}: {s}")
FIGURE(FIG / "diagram_flow.png", "Sơ đồ xử lý của thuật toán gợi ý", 8)

# ------------------------------------------------------------------ 5. THIẾT KẾ
H("3. Thiết kế", 1)
H("3.1. Kiến trúc tổng thể", 2)
FIGURE(FIG / "diagram_architecture.png", "Kiến trúc tổng thể của hệ thống", width=15.5)
P("Hệ thống gồm hai giai đoạn. Giai đoạn chuẩn bị (offline) gồm làm sạch và khám phá dữ liệu, huấn luyện và lưu mô hình. "
  "Giai đoạn phục vụ (online) gồm ứng dụng Streamlit nạp mô hình đã lưu, nhận hồ sơ từ người dùng, gọi thuật toán phản thực và hiển thị kết quả.")
TABLE(pd.DataFrame([
    ["Làm sạch và EDA (gói eda)", "eda/*.py, EDA_TranHuyenTrang.ipynb", "Pandas, NumPy, Matplotlib, SciPy", "Đọc dữ liệu, làm sạch (regex), phân tích, 10 biểu đồ, báo cáo EDA"],
    ["Cấu hình dùng chung", "config.py", "Python", "Nhóm cột (thói quen, hoàn cảnh), mã hóa, giới hạn điều chỉnh"],
    ["Mô hình (gói ml)", "ml/*.py, train_model.py", "Scikit-learn, Joblib, NumPy", "Kiểm tra dữ liệu, Pipeline tiền xử lý + Gradient Boosting; huấn luyện, đánh giá, lưu .joblib/.pkl, 8 biểu đồ"],
    ["Thuật toán phản thực", "counterfactual.py", "Python OOP, Pandas", "Lớp StudentProfile, CounterfactualOptimizer; tìm Top 3 phương án"],
    ["Giao diện", "app.py", "Streamlit", "Nhập hồ sơ, hiển thị điểm và 3 gợi ý"],
    ["Kiểm thử", "test_counterfactual.py", "Python", "Kiểm thử tính khả thi trên hồ sơ mẫu và các ca biên"],
], columns=["Thành phần", "Tệp", "Công nghệ", "Nhiệm vụ"]), "Các thành phần chính của hệ thống", size=9.5, widths=[3, 4, 3.6, 5.4], left=("Thành phần", "Tệp", "Công nghệ", "Nhiệm vụ"))
H("3.2. Sơ đồ lớp", 2)
FIGURE(FIG / "diagram_class.png", "Sơ đồ lớp của thuật toán phản thực", width=15.5)
TABLE(pd.DataFrame([
    ["StudentProfile", "Hồ sơ một sinh viên. Tách riêng nhóm thói quen (habits), nhóm hoàn cảnh (demographics) và nhóm khác (others). with_changes() chỉ cho đổi thói quen, đổi hoàn cảnh sẽ báo lỗi."],
    ["DataSchema", "Lưu miền giá trị hợp lệ của từng đặc trưng rút ra từ dữ liệu huấn luyện, dùng để kiểm tra đầu vào."],
    ["CounterfactualOptimizer", "Chứa mô hình đã huấn luyện, giới hạn điều chỉnh và hàm công sức; phương thức suggest() thực hiện tìm kiếm Top 3 phương án."],
    ["Plan", "Một phương án: các thay đổi (giá trị cũ → mới), công sức, điểm dự đoán sau thay đổi."],
    ["CFResult", "Kết quả của một lần gợi ý: điểm hiện tại, điểm mục tiêu, trạng thái (achieved, ok, partial, none), thông báo và danh sách Plan."],
], columns=["Lớp", "Trách nhiệm"]), "Mô tả các lớp", size=10, widths=[4.2, 11.8], left=("Lớp", "Trách nhiệm"))
H("3.3. Lưu trữ dữ liệu", 2)
P("Hệ thống không sử dụng cơ sở dữ liệu quan hệ. Dữ liệu và mô hình được lưu dưới dạng tệp:", indent=False)
TABLE(pd.DataFrame([
    ["data/raw/StudentPerformanceFactors_raw.csv", "Dữ liệu gốc từ Kaggle"],
    ["data/clean/StudentPerformanceFactors_cleaned.csv", f"Dữ liệu sau làm sạch ({n_rows:,} dòng × {n_cols} cột), đầu vào của mô hình và thuật toán"],
    ["models/student_model.joblib", "Pipeline tiền xử lý + mô hình đã huấn luyện"],
    ["models/metrics.json", "Kết quả đánh giá và siêu tham số của mô hình"],
    ["output/tables/*.csv, output/figures/*.png", "Các bảng thống kê và biểu đồ dùng trong báo cáo"],
], columns=["Tệp", "Nội dung"]), "Các tệp dữ liệu và kết quả", size=10, widths=[8, 8], left=("Tệp", "Nội dung"))
H("3.4. Giao diện người dùng", 2)
P("Giao diện chia thành hai vùng. Thanh bên (sidebar) chứa thông tin đầu vào: nhóm “Thói quen (có thể thay đổi)” gồm 5 thanh trượt; "
  "nhóm “Hoàn cảnh (cố định)” gồm 4 ô chọn; mục mở rộng “Yếu tố khác” cho các thuộc tính còn lại. "
  "Vùng chính hiển thị ba chỉ số (điểm dự đoán hiện tại, thanh trượt điểm mục tiêu, khoảng cách tới mục tiêu) và Top 3 phương án dưới dạng ba thẻ, "
  "mỗi thẻ có bảng thay đổi, điểm dự đoán sau thay đổi và chỉ số công sức. Cuối trang có ghi chú rằng các yếu tố hoàn cảnh được giữ nguyên.")

# ------------------------------------------------------------------ 6. CÀI ĐẶT
H("4. Cài đặt", 1)
H("4.1. Cấu trúc source code", 2)
CODE("""doan/
├── main.py                       # chương trình chính: python main.py all
├── EDA_TranHuyenTrang.ipynb      # EDA, làm sạch dữ liệu (Huyền Trang)
├── eda/                          # gói EDA (Huyền Trang)
│   ├── data_loader.py            # DatasetLoader
│   ├── cleaner.py                # DataCleaner (regex, thiếu, trùng, bất thường)
│   ├── analyzer.py               # DataAnalyzer (thống kê, groupby, merge)
│   ├── visualizer.py             # EDAVisualizer (10 biểu đồ + nhận xét)
│   ├── report.py, pipeline.py    # báo cáo EDA, điều phối
├── config.py                     # nhóm cột, mã hóa, giới hạn điều chỉnh
├── ml/                           # gói Machine Learning (Bảo Quyên)
│   ├── exceptions.py             # lớp ngoại lệ tự định nghĩa
│   ├── data_io.py                # DataReader, ResultWriter (CSV/Excel/JSON)
│   ├── preprocessing.py          # SchemaValidator, FeatureBuilder, DataSplitter
│   ├── trainer.py                # ModelTrainer, ModelEvaluator, ModelStore
│   ├── visualizer.py             # MLVisualizer (8 biểu đồ + nhận xét)
│   └── report.py                 # báo cáo phần mô hình
├── train_model.py                # chương trình chính của phần ML
├── test_ml.py, test_eda.py       # kiểm thử đơn vị
├── counterfactual.py             # StudentProfile, CounterfactualOptimizer (Anh Anh)
├── test_counterfactual.py        # kiểm thử thuật toán phản thực
├── app.py                        # giao diện Streamlit
├── make_diagrams.py              # vẽ sơ đồ kiến trúc, sơ đồ lớp
├── build_report.py               # tạo báo cáo Word từ kết quả thực tế
├── requirements.txt
├── StudentPerformanceFactors.csv # dữ liệu gốc (Kaggle)
├── data/{raw,clean}/             # dữ liệu gốc, dữ liệu sạch
├── models/                       # student_model.joblib, metrics.json
└── output/{tables,figures,screenshots}/""")

H("4.2. Xử lý và khám phá dữ liệu (EDA)", 2)
H("4.2.1. Bộ dữ liệu và các thuộc tính", 3)
P(f"Bộ dữ liệu Student Performance Factors gồm {n_rows_raw:,} sinh viên và {n_cols} thuộc tính. Biến mục tiêu là điểm thi cuối kỳ (Exam_Score). "
  "Các thuộc tính được chia thành ba nhóm: hành vi (sinh viên có thể điều chỉnh), nhân khẩu học (bất biến) và các yếu tố khác.")
grp_cols = schema_t.groupby("Nhóm")["Tên cột"].apply(lambda s: ", ".join(s)).reset_index().rename(columns={"Tên cột": "Các thuộc tính"})
TABLE(grp_cols, "Các thuộc tính theo nhóm (bảng mô tả đầy đủ trong báo cáo EDA riêng)", size=10, widths=[3.2, 12.8], left=("Các thuộc tính",))
P("Phần EDA được tổ chức thành gói eda/ gồm các lớp DatasetLoader (đọc, mô tả cột), DataCleaner (chuẩn hóa chuỗi bằng biểu thức chính quy, xử lý thiếu, trùng, bất thường), "
  "DataAnalyzer (thống kê mô tả, tương quan, xếp hạng yếu tố; dùng groupby để gộp nhóm và merge để nối bảng), EDAVisualizer (10 biểu đồ Matplotlib) và EDAPipeline điều phối. "
  "Các lỗi đọc file và làm sạch được chuyển thành ngoại lệ tự định nghĩa (DataLoadError, CleaningError).")
FIGURE(FIG / "diagram_class_eda.png", "Sơ đồ lớp của gói eda", 15.5)
H("4.2.2. Kiểm tra và xử lý chất lượng dữ liệu", 3)
mt = missing_t[missing_t["Số ô thiếu"] > 0]
if len(mt): TABLE(mt, "Thống kê dữ liệu thiếu", widths=[6, 3.5, 3.5], left=("Tên cột",))
P(N["missing"])
if len(impute_t): TABLE(impute_t, "Kết quả xử lý dữ liệu thiếu", size=9.5, widths=[4.5, 2.5, 2.5, 3.2, 3.2], left=("Cột",))
P(N["dup"])
TABLE(range_t, "Kiểm tra giá trị theo khoảng hợp lý", size=9, widths=[3.3, 4, 2.3, 3, 3.5], left=("Cột", "Quy tắc hợp lý", "Cách xử lý"))
P(N["range"]); P(N["iqr"])
TABLE(sum_t, "So sánh dữ liệu trước và sau khi làm sạch", widths=[6, 3.5, 3.5], left=("Chỉ tiêu",))
H("4.2.3. Thống kê mô tả và trực quan hóa", 3)
TABLE(desc_t, "Thống kê mô tả các biến số", size=9)
kit.figure_grid([{"path": FIG / c["file"], "title": f"{c['title']} ({c['kind']})", "comment": c["comment"]} for c in EDA_CHARTS])
P("Kết quả cụ thể của các yếu tố hành vi:", indent=False)
for line in N["slopes"]: B(line)
P("Điểm trung bình theo nhóm của ba biến phân loại mạnh nhất:", indent=False)
for line in N["cats"]: B(line)
TABLE(rank_t[["Hạng", "Biến", "Nhóm", "Độ mạnh", "Mức liên hệ", "Chiều tác động", "p-value"]], "Xếp hạng các yếu tố theo độ mạnh liên hệ với điểm thi", size=9, left=("Biến", "Nhóm"))
P(N["rank"])
if "group" in N: P(N["group"])
if N.get("beh_top"): P(N["beh_top"])

H("4.3. Mô hình dự đoán điểm", 2)
H("4.3.1. Tiền xử lý cho mô hình", 3)
P("Mô hình được xây dựng dưới dạng một Pipeline của Scikit-learn, bao gồm cả tiền xử lý và mô hình để tránh rò rỉ dữ liệu "
  "(các tham số tiền xử lý chỉ học từ tập huấn luyện) và để khi triển khai chỉ cần nạp một tệp duy nhất:")
listing([
    "Biến số (giờ học, chuyên cần, giờ ngủ, điểm trước đó, phụ đạo, vận động): chuẩn hóa bằng StandardScaler.",
    "Biến phân loại có thứ tự (Low < Medium < High; Near < Moderate < Far; High School < College < Postgraduate; Negative < Neutral < Positive): mã hóa thứ tự bằng OrdinalEncoder với thứ tự khai báo tường minh.",
    "Biến phân loại không thứ tự/nhị phân (giới tính, loại trường, ngoại khóa, Internet, khó khăn học tập): One-Hot Encoding.",
])
H("4.3.2. Chia dữ liệu và huấn luyện", 3)
P(f"Dữ liệu sau làm sạch được chia ngẫu nhiên 80% huấn luyện ({M['n_train']:,} dòng) và 20% kiểm tra ({M['n_test']:,} dòng) với random_state = 42. "
  f"Mô hình sử dụng Gradient Boosting Regressor với các siêu tham số: n_estimators = {M['params']['n_estimators']}, learning_rate = {M['params']['learning_rate']}, "
  f"max_depth = {M['params']['max_depth']}, subsample = {M['params']['subsample']}. "
  "Gradient Boosting được chọn vì xử lý tốt cả biến số lẫn biến phân loại đã mã hóa, nắm bắt được quan hệ phi tuyến giữa các yếu tố "
  "và cho dự đoán ổn định, phù hợp để dùng lặp đi lặp lại trong thuật toán phản thực.")
H("4.3.3. Kết quả đánh giá", 3)
TABLE(mlm_t, "Kết quả đánh giá mô hình (MAE, RMSE, R²)", widths=[5, 3.3, 3.3, 3.3])
gap = tr["R2"] - te["R2"]
lvl = "tốt" if te["R2"] >= .7 else "khá" if te["R2"] >= .5 else "ở mức trung bình"
ovf = "không có dấu hiệu quá khớp đáng kể" if gap < .05 else "chênh lệch nhỏ, chưa đáng lo ngại" if gap < .1 else "có dấu hiệu quá khớp nhẹ"
P(f"Trên tập kiểm tra, mô hình đạt MAE = {te['MAE']:.2f}, RMSE = {te['RMSE']:.2f} và R² = {te['R2']:.2f}, tức mô hình giải thích được khoảng "
  f"{te['R2']*100:.0f}% phương sai của điểm thi, ở mức {lvl}. Sai số trung bình tuyệt đối khoảng {te['MAE']:.2f} điểm trên thang 100. "
  f"Chênh lệch R² giữa tập huấn luyện và tập kiểm tra là {gap:.3f} ({ovf}). "
  f"Kiểm định chéo 5 lần trên tập huấn luyện cho R² = {M['cv_r2_mean']:.2f} ± {M['cv_r2_std']:.2f}, cho thấy kết quả ổn định giữa các lần chia.")
MAIN_ML = ("01_", "02_", "04_", "06_")      # 4 biểu đồ chính; đủ 8 biểu đồ trong BaoCao_Phan_Mo_Hinh.docx
kit.figure_grid([{"path": FIG / c["file"], "title": f"{c['title']} ({c['kind']})", "comment": c["comment"]}
                 for c in ML_CHARTS if any(k in c["file"] for k in MAIN_ML)])
top5 = imp_t.head(5)
P("Mức quan trọng của các biến được đo bằng permutation importance trên tập kiểm tra (mức giảm R² khi xáo trộn một biến). "
  "Năm biến quan trọng nhất là " + ", ".join(f"{r['Biến']} ({r['Nhóm'].lower()})" for _, r in top5.iterrows()) + ".")
H("4.3.4. Thiết kế hướng đối tượng và xử lý ngoại lệ của phần mô hình", 3)
P("Phần mô hình được tổ chức thành gói ml/ gồm các lớp có quan hệ kết hợp (ModelTrainer dùng FeatureBuilder; ModelEvaluator và MLVisualizer dùng kết quả của ModelTrainer) "
  "và một hệ thống ngoại lệ kế thừa từ MLProjectError (DataLoadError, SchemaError, ModelNotTrainedError, ModelIOError, OutputWriteError). "
  "Các điểm dễ lỗi (đọc file, ép kiểu, ghi file, lưu/nạp mô hình) đều dùng try–except–else–finally. Phần mô hình đọc và ghi ba định dạng CSV, Excel và JSON, "
  "và có 20 ca kiểm thử đơn vị trong test_ml.py.")
FIGURE(FIG / "diagram_class_ml.png", "Sơ đồ lớp của gói ml", 16)

H("4.4. Thuật toán Tối ưu hóa phản thực có ràng buộc", 2)
H("4.4.1. Phát biểu bài toán", 3)
P("Cho hồ sơ sinh viên x với điểm dự đoán f(x) thấp hơn mục tiêu T. Cần tìm hồ sơ x′ sao cho f(x′) ≥ T và công sức C(x, x′) nhỏ nhất, với các ràng buộc:", indent=False)
listing([
    "Chỉ thay đổi nhóm thói quen (giờ tự học, chuyên cần, giờ ngủ, học phụ đạo, vận động); nhóm hoàn cảnh nhân khẩu học (thu nhập gia đình, học vấn phụ huynh, khoảng cách đến trường, giới tính) và các yếu tố khác giữ nguyên.",
    "Mỗi phương án thay đổi tối đa 2 thói quen cùng lúc.",
    "Giá trị mới nằm trong giới hạn khả thi (bảng bên dưới).",
    "Mỗi thay đổi trong phương án đều cần thiết: nếu bỏ một thay đổi mà vẫn đạt mục tiêu thì phương án đó bị loại.",
])
cfg_rows = []
for h in HABITS:
    c = HABIT_CFG[h]
    rule = (f"Chỉ tăng, tối đa +{c['max_delta']} {c['unit']}, không vượt giá trị lớn nhất trong dữ liệu" if c["mode"] == "up"
            else f"Chỉ được tăng đến tối đa {c['hi']} {c['unit']} (nếu đang ngủ quá nhiều thì kéo về {c['hi']}); không bao giờ gợi ý ngủ ít đi")
    cfg_rows.append([h, c["label"], f"{c['step']:g} {c['unit']}", rule])
TABLE(pd.DataFrame(cfg_rows, columns=["Thói quen", "Ý nghĩa", "Bước nhảy", "Giới hạn khả thi"]), "Giới hạn khả thi của từng thói quen", size=9.5, widths=[3.5, 4.3, 2.2, 6], left=("Thói quen", "Ý nghĩa", "Giới hạn khả thi"))
H("4.4.2. Hàm công sức", 3)
P("Công sức của một phương án được tính bằng tổng mức thay đổi của từng thói quen, chia cho độ lệch chuẩn của thói quen đó trong dữ liệu "
  "để các thói quen có đơn vị khác nhau (giờ, phần trăm, buổi) có thể cộng với nhau:", indent=False)
P("C(x, x′) = Σ  wᵢ · |x′ᵢ − xᵢ| / σᵢ", bold=True, align="center")
P("trong đó wᵢ là trọng số công sức của thói quen i (mặc định bằng 1, có thể chỉnh trong config.py) và σᵢ là độ lệch chuẩn của thói quen i. "
  "Thay đổi một thói quen “khó” (ít biến động trong dữ liệu, ví dụ số buổi phụ đạo) sẽ tốn công sức hơn so với một thay đổi cùng đơn vị ở thói quen biến động mạnh.")
H("4.4.3. Các bước của thuật toán", 3)
CODE("""Đầu vào : hồ sơ x, điểm mục tiêu T, số phương án k = 3, số thói quen tối đa m = 2
1. Kiểm tra hồ sơ hợp lệ; tính điểm hiện tại s = f(x).
2. Nếu s >= T: trả về trạng thái "achieved".
3. Với mỗi tổ hợp 1..m thói quen (trong 5 thói quen):
       với mỗi tổ hợp giá trị khả thi của các thói quen đó:
           tạo hồ sơ ứng viên x' (chỉ đổi các thói quen đang xét).
4. Dự đoán điểm của TẤT CẢ ứng viên trong một lần gọi mô hình (theo lô).
5. Giữ ứng viên có f(x') >= T. Với ứng viên đổi 2 thói quen, loại nếu
   chỉ riêng một trong hai thay đổi đã đạt T (thay đổi thừa).
6. Với mỗi tổ hợp thói quen, chọn ứng viên có công sức C nhỏ nhất.
7. Sắp xếp các tổ hợp theo C tăng dần, lấy k phương án đầu.
8. Trả về CFResult(status = ok | partial | none).""")
counts = []
for h in HABITS:
    c = HABIT_CFG[h]
    counts.append(c["max_delta"] // c["step"] if c["mode"] == "up" else int(c["hi"] - c["lo"]))
from itertools import combinations
n_cand = sum(counts) + sum(a * b for a, b in combinations(counts, 2))
P(f"Do mỗi thói quen chỉ có vài chục giá trị khả thi, không gian tìm kiếm rất nhỏ: tối đa khoảng {n_cand} hồ sơ ứng viên cho mỗi lần gợi ý. "
  "Vì vậy thuật toán duyệt vét cạn trong khi vẫn đảm bảo tìm được phương án tối ưu theo hàm công sức, và toàn bộ ứng viên được dự đoán chỉ trong một lần gọi mô hình.")
src = (BASE / "counterfactual.py").read_text(encoding="utf-8")
m_ = re.search(r"    def candidate_values.*?(?=    # ---------- thuật toán chính)", src, re.S)
if m_:
    P("Đoạn mã sinh giá trị ứng viên và hàm công sức:", indent=False)
    CODE(m_.group(0).rstrip())

H("4.5. Ứng dụng Streamlit", 2)
P("Ứng dụng (app.py) nạp dữ liệu sạch, mô hình và chỉ số đánh giá một lần nhờ st.cache_resource, sau đó mỗi lần người dùng thay đổi một giá trị, "
  "Streamlit chạy lại và hiển thị kết quả mới. Các thanh trượt được lấy khoảng giá trị từ dữ liệu thật, các ô chọn được sắp xếp theo thứ tự Low–Medium–High. "
  "Thông tin sai số của mô hình (MAE, R²) được hiển thị để người dùng hiểu mức tin cậy của điểm dự đoán.")
H("4.6. Hướng dẫn build và chạy chương trình", 2)
CODE("""# 1. Cài thư viện
pip install -r requirements.txt

# 2. Đặt StudentPerformanceFactors.csv cùng thư mục, rồi chạy EDA (một trong hai cách)
python main.py eda                       # hoặc mở EDA_TranHuyenTrang.ipynb và Run All

# 3. Huấn luyện và đánh giá mô hình
python main.py train

# 4. Vẽ sơ đồ và chạy kiểm thử
python main.py diagrams
python main.py test          # unittest cho gói ml, eda và kiểm thử thuật toán phản thực

# 5. Chạy ứng dụng web
streamlit run app.py

# 6. Tạo báo cáo Word từ kết quả thực tế (hoặc chạy tất cả: python main.py all)
python main.py report""")

# ------------------------------------------------------------------ 7. KIỂM THỬ
H("5. Kiểm thử", 1)
H("5.1. Kế hoạch kiểm thử", 2)
TABLE(pd.DataFrame([
    ["Dữ liệu", "Sau làm sạch không còn ô thiếu, không còn dòng trùng, giá trị nằm trong khoảng hợp lý", "assert trong notebook, bảng trước/sau xử lý"],
    ["Mô hình", "Đánh giá bằng MAE, RMSE, R² trên 20% dữ liệu chưa thấy; kiểm định chéo 5 lần; so sánh train/test để phát hiện quá khớp", "train_model.py"],
    ["Gói ml", "Đọc/ghi đúng, ngoại lệ đúng loại, mã hóa đúng thứ tự, chuẩn hóa trung bình 0 và độ lệch 1, chia 80/20 tái lập, MAE/RMSE/R² khớp scikit-learn, lưu/nạp mô hình", "python -m unittest test_ml -v"],
    ["Thuật toán phản thực", "Mọi phương án đạt mục tiêu, giữ nguyên hoàn cảnh, ≤ 2 thói quen, trong giới hạn khả thi, xếp theo công sức", "test_counterfactual.py (TC1–TC6)"],
    ["Ca biên và lỗi", "Mục tiêu thấp hơn điểm hiện tại, mục tiêu không thể đạt, cố đổi hoàn cảnh, đầu vào không hợp lệ", "test_counterfactual.py (TC7–TC10)"],
    ["Giao diện", "Ứng dụng khởi chạy không lỗi, kéo thanh trượt cập nhật điểm và gợi ý", "Chạy thủ công và chụp ảnh màn hình"],
], columns=["Đối tượng", "Tiêu chí", "Cách thực hiện"]), "Kế hoạch kiểm thử", size=10, widths=[3.2, 8.3, 4.5], left=("Đối tượng", "Tiêu chí", "Cách thực hiện"))
H("5.2. Kết quả kiểm thử", 2)
TABLE(cases_t, "Kết quả các ca kiểm thử thuật toán phản thực", size=9, widths=[1.2, 5.2, 3.6, 4, 2], left=("Nội dung kiểm thử", "Kết quả mong đợi", "Kết quả thực tế"))
n_pass = int((cases_t["Đánh giá"] == "Đạt").sum())
P(f"Có {n_pass}/{len(cases_t)} ca kiểm thử đạt. Các hồ sơ mẫu được lấy từ tập kiểm tra (không dùng để huấn luyện), trải đều từ nhóm điểm dự đoán thấp đến cao, "
  "với điểm mục tiêu bằng điểm dự đoán hiện tại cộng 3 điểm (làm tròn lên).")
view = prof_t.copy()
TABLE(view[["Hồ sơ", "Điểm dự đoán hiện tại", "Điểm mục tiêu", "Phương án", "Nội dung thay đổi", "Công sức", "Điểm sau thay đổi", "Khả thi"]]
      .rename(columns={"Điểm dự đoán hiện tại": "Điểm hiện tại", "Điểm sau thay đổi": "Điểm sau"}),
      "Các phương án gợi ý trên hồ sơ mẫu và kiểm tra tính khả thi", size=8, widths=[1.1, 1.5, 1.4, 1.3, 6.6, 1.3, 1.4, 1.4], left=("Nội dung thay đổi",))
nfail = int((view["Khả thi"] == "Không đạt").sum())
nok = int((view["Khả thi"] == "Đạt").sum())
P(f"Trong {nok + nfail} phương án được sinh ra, {nok} phương án đạt đủ bốn tiêu chí khả thi (giữ nguyên hoàn cảnh, tối đa 2 thói quen, trong giới hạn, đạt mục tiêu). "
  "Các gợi ý đều cụ thể (ghi rõ giá trị hiện tại và giá trị đề xuất), khác với lời khuyên chung chung, và luôn tôn trọng các yếu tố hoàn cảnh mà sinh viên không thể thay đổi. "
  "Trường hợp mục tiêu quá cao so với giới hạn khả thi, hệ thống thông báo thay vì đưa ra gợi ý phi thực tế.")
H("5.3. Demo các chức năng", 2)
ex = prof_t[prof_t["Phương án"] != "–"]
cnts = ex.groupby("Hồ sơ").size()
pick = cnts.idxmax()
exs = ex[ex["Hồ sơ"] == pick]
P(f"Ví dụ với hồ sơ {pick}: điểm dự đoán hiện tại {exs['Điểm dự đoán hiện tại'].iloc[0]:.1f}, điểm mục tiêu {exs['Điểm mục tiêu'].iloc[0]:.0f}. "
  f"Hệ thống đề xuất {len(exs)} phương án:", indent=False)
TABLE(exs[["Phương án", "Nội dung thay đổi", "Công sức", "Điểm sau thay đổi"]], f"Các phương án gợi ý cho hồ sơ {pick}", size=9.5,
      widths=[2, 9.5, 2.2, 2.3], left=("Nội dung thay đổi",))
shots = sorted(SHOT.glob("*.png")) if SHOT.exists() else []
if shots:
    for i, s in enumerate(shots, 1):
        FIGURE(s, f"Ảnh chụp giao diện ứng dụng ({i})", 15.5)
else:
    PH("[CHÈN ẢNH CHỤP GIAO DIỆN STREAMLIT: màn hình nhập hồ sơ và màn hình hiển thị 3 phương án. "
       "Lưu ảnh vào output/screenshots/ (ví dụ giao_dien_1.png, giao_dien_2.png) rồi chạy lại build_report.py]")

# ------------------------------------------------------------------ 8. KẾT LUẬN
H("6. Kết luận", 1)
H("6.1. Kết quả đạt được", 2)
listing([
    f"Làm sạch và khám phá bộ dữ liệu {n_rows_raw:,} sinh viên; sau xử lý còn {n_rows:,} dòng, không còn ô thiếu hay dòng trùng; chỉ ra các yếu tố ảnh hưởng mạnh nhất đến điểm.",
    f"Xây dựng mô hình Gradient Boosting dự đoán điểm với MAE = {te['MAE']:.2f}, RMSE = {te['RMSE']:.2f}, R² = {te['R2']:.2f} trên tập kiểm tra.",
    f"Cài đặt thuật toán Tối ưu hóa phản thực có ràng buộc bằng lập trình hướng đối tượng, trả về Top 3 phương án ít công sức nhất, giữ nguyên hoàn cảnh nhân khẩu học; {n_pass}/{len(cases_t)} ca kiểm thử đạt.",
    "Xây dựng ứng dụng Streamlit cho phép nhập hồ sơ, đặt điểm mục tiêu và xem gợi ý theo thời gian thực.",
])
H("6.2. Hạn chế và hướng phát triển", 2)
P("Hạn chế:", bold=True, indent=False)
listing([
    "Gợi ý dựa trên mối liên hệ thống kê mà mô hình học được, không chứng minh được quan hệ nhân quả: tăng giờ học chưa chắc làm điểm tăng đúng như dự đoán.",
    f"Điểm dự đoán có sai số (MAE ≈ {te['MAE']:.2f} điểm), nên phương án chỉ vừa đủ đạt mục tiêu trên mô hình có thể chưa đạt trong thực tế.",
    "Hàm công sức dùng trọng số bằng nhau cho các thói quen; chưa có khảo sát để biết sinh viên thấy thói quen nào khó thay đổi hơn.",
    "Bộ dữ liệu công khai trên Kaggle, chưa rõ mức độ phản ánh sinh viên thực tế của trường; chỉ dùng một mô hình, chưa tinh chỉnh siêu tham số sâu.",
    "Thuật toán duyệt vét cạn với bước nguyên và tối đa 2 thói quen; chưa xét ràng buộc về thời gian trong ngày (ví dụ tăng giờ học nhưng giảm giờ ngủ).",
])
P("Hướng phát triển:", bold=True, indent=False)
listing([
    "Thêm biên an toàn (margin) bằng RMSE vào điểm mục tiêu để gợi ý chắc chắn hơn.",
    "Cho phép người dùng tự chọn trọng số công sức và giới hạn từng thói quen; thêm ràng buộc tổng thời gian.",
    "Thu thập dữ liệu thật của sinh viên để huấn luyện lại và kiểm chứng gợi ý; so sánh thêm các mô hình khác khi cần.",
    "Dùng các thư viện giải thích phản thực như DiCE để đối chiếu, và triển khai ứng dụng lên nền tảng web.",
])
H("6.3. Bài học kinh nghiệm", 2)
listing([
    "Tiền xử lý và làm sạch dữ liệu chiếm phần lớn công sức nhưng quyết định chất lượng của mọi bước sau.",
    "Đóng gói tiền xử lý và mô hình thành một Pipeline giúp tránh rò rỉ dữ liệu và đơn giản hóa việc triển khai.",
    "Đưa ràng buộc nghiệp vụ (cái gì sinh viên có thể thay đổi) vào thuật toán làm gợi ý có ý nghĩa thực tế hơn lời khuyên chung chung.",
    "Chia module và phân công theo giao diện rõ ràng (dữ liệu sạch → mô hình → thuật toán → giao diện) giúp nhóm làm song song và ghép nối dễ dàng.",
])

# ------------------------------------------------------------------ 9. TÀI LIỆU THAM KHẢO
H("7. Tài liệu tham khảo", 1)
refs = [
    "Lưu Hoài Sang, Trần Thanh Điện, Nguyễn Thanh Hải & Nguyễn Thái Nghe (2020). Dự báo kết quả học tập bằng kỹ thuật học sâu với mạng nơ-ron đa tầng. Tạp chí Khoa học Trường Đại học Cần Thơ, 56(3A), 20–28.",
    "Trần Bá Tuấn (2022). Ứng dụng Machine Learning dự báo sinh viên diện cảnh báo học tập tại Trường Đại học Kinh tế Huế. Tạp chí Khoa học Quản lý và Kinh tế, (21), 45–54.",
    "Huỳnh Lê Uyên Minh, Phạm Trường Trinh & Nguyễn Văn Nhựt (2024). Dự báo khả năng tốt nghiệp đúng hạn của sinh viên: Nghiên cứu trường hợp tại Trường Đại học Đồng Tháp. Tạp chí Giáo dục, 24(1), 48–53.",
    "Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency (FAT*), 607–617.",
    "Tsiakmaki, M., & Ragos, O. (2021). A case study of interpretable counterfactual explanations for the task of predicting student academic performance. 2021 25th International Conference on Circuits, Systems, Communications and Computers (CSCC), 120–125.",
    "Cavus, M., & Kuzilek, J. (2024). The actionable explanations for student success prediction models. Computers and Education: Artificial Intelligence, 6, 100215.",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Student Performance Factors Dataset – Kaggle (nguồn dữ liệu thực nghiệm).",
]
for i, r in enumerate(refs, 1):
    p = P(f"[{i}] {r}", align="left", indent=False)
    from docx.shared import Cm
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(1), Cm(-1)

kit.save(OUT)
print("Đã tạo báo cáo:", OUT)
print("Lưu ý: mở file Word, chọn 'Yes' khi hỏi cập nhật trường để có mục lục; điền các ô tô vàng (tên trường, khoa, giảng viên, học kỳ, ảnh giao diện).")
