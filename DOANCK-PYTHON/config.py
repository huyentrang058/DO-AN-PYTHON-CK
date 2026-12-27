"""Cấu hình dùng chung cho toàn bộ dự án."""
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_CLEAN = BASE / "data" / "clean" / "StudentPerformanceFactors_cleaned.csv"
MODEL_PATH = BASE / "models" / "student_model.joblib"
METRICS_PATH = BASE / "models" / "metrics.json"
MODEL_PKL_PATH = BASE / "models" / "student_model.pkl"
ML_CHARTS_JSON = BASE / "output" / "ml_charts.json"
ML_REPORT_DOCX = BASE / "output" / "BaoCao_Phan_Mo_Hinh.docx"
FIG_DIR = BASE / "output" / "figures"
TAB_DIR = BASE / "output" / "tables"

TARGET = "Exam_Score"
RANDOM_STATE = 42

# Nhóm thói quen: sinh viên CÓ THỂ thay đổi
HABITS = ["Hours_Studied", "Attendance", "Sleep_Hours", "Tutoring_Sessions", "Physical_Activity"]
# Nhóm hoàn cảnh nhân khẩu học: BẤT BIẾN, thuật toán không được đụng tới
DEMOGRAPHIC = ["Family_Income", "Parental_Education_Level", "Distance_from_Home", "Gender"]

# Biến phân loại có thứ tự (mã hóa thứ tự)
ORDINAL = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
    "Distance_from_Home": ["Near", "Moderate", "Far"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Peer_Influence": ["Negative", "Neutral", "Positive"],
}
# Biến phân loại không thứ tự / nhị phân (One-Hot)
NOMINAL = ["Extracurricular_Activities", "Internet_Access", "Learning_Disabilities", "School_Type", "Gender"]

# Quy tắc điều chỉnh từng thói quen (giới hạn khả thi, bước nhảy, trọng số công sức)
#  mode "up"   : chỉ cho phép TĂNG, tối đa max_delta so với hiện tại và không vượt max của dữ liệu
#  mode "range": chỉ nhận giá trị trong [lo, hi] (giờ ngủ lành mạnh)
HABIT_CFG = {
    "Hours_Studied":     dict(label="Giờ tự học mỗi tuần", unit="giờ/tuần", mode="up", step=1, max_delta=10, weight=1.0),
    "Attendance":        dict(label="Tỷ lệ chuyên cần", unit="%", mode="up", step=1, max_delta=20, weight=1.0),
    "Sleep_Hours":       dict(label="Giờ ngủ mỗi đêm", unit="giờ", mode="range", step=1, lo=6, hi=9, weight=1.0),   # chỉ tăng đến 9; không bao giờ gợi ý ngủ ít đi
    "Tutoring_Sessions": dict(label="Số buổi học phụ đạo mỗi tháng", unit="buổi/tháng", mode="up", step=1, max_delta=4, weight=1.0),
    "Physical_Activity": dict(label="Giờ vận động thể chất mỗi tuần", unit="giờ/tuần", mode="up", step=1, max_delta=3, weight=1.0),
}


def group_of(col):
    """Nhóm của một cột: Hành vi / Nhân khẩu học / Khác."""
    return "Hành vi" if col in HABITS else "Nhân khẩu học" if col in DEMOGRAPHIC else "Khác"


# (mô tả tiếng Việt, nhóm biến) của từng cột
COLUMN_INFO = {
    "Hours_Studied": ("Số giờ tự học mỗi tuần", "Hành vi"),
    "Attendance": ("Tỷ lệ chuyên cần (% buổi học tham dự)", "Hành vi"),
    "Sleep_Hours": ("Số giờ ngủ trung bình mỗi đêm", "Hành vi"),
    "Tutoring_Sessions": ("Số buổi học phụ đạo mỗi tháng", "Hành vi"),
    "Physical_Activity": ("Số giờ vận động thể chất mỗi tuần", "Hành vi"),
    "Family_Income": ("Mức thu nhập gia đình", "Nhân khẩu học"),
    "Parental_Education_Level": ("Trình độ học vấn của phụ huynh", "Nhân khẩu học"),
    "Distance_from_Home": ("Khoảng cách từ nhà đến trường", "Nhân khẩu học"),
    "Gender": ("Giới tính", "Nhân khẩu học"),
    "Parental_Involvement": ("Mức độ quan tâm, tham gia của phụ huynh", "Khác"),
    "Access_to_Resources": ("Mức độ tiếp cận tài liệu, nguồn học tập", "Khác"),
    "Extracurricular_Activities": ("Có tham gia hoạt động ngoại khóa", "Khác"),
    "Previous_Scores": ("Điểm các kỳ thi trước", "Khác"),
    "Motivation_Level": ("Mức độ động lực học tập", "Khác"),
    "Internet_Access": ("Có truy cập Internet", "Khác"),
    "Teacher_Quality": ("Chất lượng giáo viên", "Khác"),
    "School_Type": ("Loại trường (công lập/tư thục)", "Khác"),
    "Peer_Influence": ("Ảnh hưởng của bạn bè", "Khác"),
    "Learning_Disabilities": ("Có khó khăn trong học tập", "Khác"),
    "Exam_Score": ("Điểm thi cuối kỳ (biến mục tiêu)", "Mục tiêu"),
}

# Khoảng giá trị hợp lý: (min, max, cách xử lý) - "clip": kéo về giới hạn, "nan": đặt thiếu rồi điền
RANGE_RULES = {
    "Exam_Score": (0, 100, "clip"), "Attendance": (0, 100, "clip"), "Previous_Scores": (0, 100, "clip"),
    "Hours_Studied": (0, 168, "nan"), "Sleep_Hours": (0, 24, "nan"),
    "Tutoring_Sessions": (0, None, "nan"), "Physical_Activity": (0, 168, "nan"),
}
RAW_CSV = BASE / "StudentPerformanceFactors.csv"
RAW_COPY_STEM = BASE / "data" / "raw" / "StudentPerformanceFactors_raw"
EDA_CHARTS_JSON = BASE / "output" / "eda_charts.json"
EDA_COMMENTS_JSON = BASE / "output" / "eda_comments.json"
EDA_REPORT_DOCX = BASE / "output" / "BaoCao_EDA_TranHuyenTrang.docx"
CLEAN_STEM = BASE / "data" / "clean" / "StudentPerformanceFactors_cleaned"
