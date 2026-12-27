"""Báo cáo phần EDA (Word)."""
from pathlib import Path

from config import FIG_DIR
from reportkit import DocKit


class EDAReportBuilder:
    def __init__(self, df_raw_shape, df, tables: dict, charts: list, comments: dict, n_num, n_cat, fig_dir=FIG_DIR):
        self.shape_raw, self.df, self.t, self.charts, self.N = df_raw_shape, df, tables, charts, comments
        self.n_num, self.n_cat, self.fig_dir = n_num, n_cat, Path(fig_dir)

    def build(self, out_path):
        k, t, N = DocKit(), self.t, self.N
        k.para("KHÁM PHÁ VÀ XỬ LÝ DỮ LIỆU (EDA)", bold=True, center=True, size=15)
        k.para("Người thực hiện: Trần Huyền Trang – MSSV 67133670", italic=True, center=True)
        k.heading("1. Giới thiệu bộ dữ liệu", 1)
        k.para(f"Nhóm sử dụng bộ dữ liệu Student Performance Factors từ Kaggle, gồm {self.shape_raw[0]:,} sinh viên và {self.shape_raw[1]} thuộc tính "
               f"({self.n_num} thuộc tính số, {self.n_cat} thuộc tính phân loại). Biến mục tiêu là điểm thi cuối kỳ (Exam_Score). Các thuộc tính chia làm ba nhóm: "
               "hành vi (giờ tự học, chuyên cần, giờ ngủ, học phụ đạo, vận động thể chất) là yếu tố sinh viên có thể điều chỉnh; nhân khẩu học (thu nhập gia đình, học vấn phụ huynh, "
               "khoảng cách đến trường, giới tính) là yếu tố bất biến cần giữ nguyên khi gợi ý; nhóm còn lại gồm các yếu tố môi trường, tâm lý và lịch sử học tập.")
        k.heading("2. Cấu trúc và mô tả các thuộc tính", 1)
        sc = t["schema"][["STT", "Tên cột", "Ý nghĩa", "Nhóm", "Loại biến", "Số giá trị khác nhau", "Khoảng giá trị / Các giá trị"]].rename(
            columns={"Số giá trị khác nhau": "Số giá trị", "Khoảng giá trị / Các giá trị": "Khoảng / Giá trị"})
        k.table(sc, "Bảng mô tả các thuộc tính", size=8.5, widths=[0.8, 4.4, 3.3, 1.8, 1.4, 1.2, 3.1], left=("Tên cột", "Ý nghĩa", "Khoảng / Giá trị"))
        k.heading("3. Kiểm tra và xử lý chất lượng dữ liệu", 1)
        k.heading("3.1. Dữ liệu thiếu", 2)
        mt = t["missing"][t["missing"]["Số ô thiếu"] > 0]
        if len(mt): k.table(mt, "Thống kê dữ liệu thiếu", widths=[6, 3.5, 3.5], left=("Tên cột",))
        k.para(N["missing"])
        if len(t["impute"]): k.table(t["impute"], "Kết quả xử lý dữ liệu thiếu", size=9.5, widths=[4.5, 2.5, 2.5, 3.2, 3.2], left=("Cột",))
        k.heading("3.2. Dữ liệu trùng lặp", 2); k.para(N["dup"])
        k.heading("3.3. Dữ liệu bất thường", 2)
        k.table(t["range"], "Kiểm tra giá trị theo khoảng hợp lý", size=9, widths=[3.3, 4, 2.3, 3, 3.5], left=("Cột", "Quy tắc hợp lý", "Cách xử lý"))
        k.para(N["range"]); k.table(t["iqr"], "Thống kê ngoại lai theo quy tắc IQR", size=9); k.para(N["iqr"])
        k.heading("3.4. Tổng kết sau làm sạch", 2)
        k.table(t["summary"], "So sánh dữ liệu trước và sau khi làm sạch", widths=[6, 3.5, 3.5], left=("Chỉ tiêu",))
        k.heading("4. Thống kê mô tả", 1)
        k.table(t["desc_num"], "Thống kê mô tả các biến số", size=9)
        k.table(t["desc_cat"], "Phân bố các biến phân loại", size=9, widths=[4.5, 11.5], left=("Cột", "Phân bố các giá trị"))
        k.heading("5. Trực quan hóa và phân tích các yếu tố ảnh hưởng", 1)
        for ch in self.charts:
            k.figure(self.fig_dir / ch["file"], f"{ch['title']} ({ch['kind']})", 12.5)
            k.para("Nhận xét: " + ch["comment"], indent=False)
        k.para("Kết quả cụ thể của các yếu tố hành vi:", indent=False); k.bullets(N["slopes"])
        k.para("Điểm trung bình theo nhóm của ba biến phân loại mạnh nhất:", indent=False); k.bullets(N["cats"])
        rk = t["rank"][["Hạng", "Biến", "Nhóm", "Độ mạnh", "Mức liên hệ", "Chiều tác động", "p-value"]]
        k.table(rk, "Xếp hạng các yếu tố theo độ mạnh liên hệ với điểm thi", size=9, left=("Biến", "Nhóm"))
        k.para(N["rank"]); k.para(N.get("group", "")); k.para(N.get("beh_top", ""))
        k.heading("6. Kết luận và đề xuất cho bước học máy", 1)
        k.bullets([
            f"Dữ liệu sau làm sạch gồm {len(self.df):,} dòng, {self.df.shape[1]} cột, không còn ô thiếu và không còn dòng trùng lặp.",
            N["rank"], N.get("group", ""),
            "Bài toán học máy phù hợp: hồi quy có giám sát dự đoán điểm thi cuối kỳ (biến mục tiêu liên tục từ 0 đến 100).",
            "Đặc trưng đề xuất: toàn bộ 19 thuộc tính; mã hóa thứ tự cho biến có thứ bậc (Low < Medium < High...), One-Hot cho biến không thứ tự, chuẩn hóa biến số.",
            "Các thuộc tính nhân khẩu học được giữ cố định trong thuật toán phản thực; chỉ các thuộc tính hành vi được phép điều chỉnh.",
            "Lưu ý: các phân tích chỉ phản ánh mối liên hệ thống kê, chưa thể kết luận quan hệ nhân quả.",
        ])
        k.save(out_path)
        return Path(out_path)
