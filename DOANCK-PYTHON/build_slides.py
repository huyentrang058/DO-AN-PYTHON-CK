"""Tạo slide thuyết trình (PowerPoint, 13 slide ≈ 12–14 phút) từ kết quả thực tế của lần chạy.

Chạy sau khi đã có kết quả:  python main.py slides
Số liệu, bảng và biểu đồ được lấy tự động; ghi chú người nói nằm trong phần Notes của từng slide.
"""
import json
import sys

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from config import BASE, EDA_CHARTS_JSON, EDA_COMMENTS_JSON, METRICS_PATH, ML_CHARTS_JSON

FIG, TAB, SHOT = BASE / "output" / "figures", BASE / "output" / "tables", BASE / "output" / "screenshots"
OUT = BASE / "output" / "Slide_ThuyetTrinh.pptx"
NAVY, BLUE, ORANGE, GREY, DARK, WHITE = (RGBColor.from_string(c) for c in ("1F3864", "2E75B6", "F28C28", "F2F2F2", "262626", "FFFFFF"))
FONT = "Calibri"
W, H = Inches(13.333), Inches(7.5)

required = [METRICS_PATH, EDA_COMMENTS_JSON, EDA_CHARTS_JSON, ML_CHARTS_JSON, TAB / "09_xep_hang_yeu_to_anh_huong.csv",
            TAB / "06_tong_ket_truoc_sau_lam_sach.csv", TAB / "ml_importance.csv", TAB / "test_cases.csv", TAB / "test_profiles.csv",
            FIG / "diagram_architecture.png", FIG / "diagram_flow.png"]
absent = [p.name for p in required if not p.exists()]
if absent:
    print("Chưa đủ kết quả để tạo slide. Hãy chạy `python main.py eda`, `train`, `diagrams`, `test` trước. Thiếu:", ", ".join(absent))
    sys.exit(1)

M = json.loads(METRICS_PATH.read_text(encoding="utf-8")); N = json.loads(EDA_COMMENTS_JSON.read_text(encoding="utf-8"))
EDA = {c["file"].split("_", 2)[2].rsplit(".", 1)[0]: c for c in json.loads(EDA_CHARTS_JSON.read_text(encoding="utf-8"))}
rank, imp = pd.read_csv(TAB / "09_xep_hang_yeu_to_anh_huong.csv"), pd.read_csv(TAB / "ml_importance.csv")
summ, cases, prof = pd.read_csv(TAB / "06_tong_ket_truoc_sau_lam_sach.csv"), pd.read_csv(TAB / "test_cases.csv"), pd.read_csv(TAB / "test_profiles.csv")
te, tr = M["test"], M["train"]
grab = lambda name: int(summ.loc[summ["Chỉ tiêu"] == name, "Trước xử lý"].iloc[0])
n_rows, n_cols, n_miss, n_dup = grab("Số dòng"), grab("Số cột"), grab("Tổng số ô thiếu"), grab("Số dòng trùng lặp")

prs = Presentation(); prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
state = {"n": 0}


def text(slide, x, y, w, h, content, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    items = content if isinstance(content, list) else [content]
    for i, t in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = t; r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT; r.font.color.rgb = color
        p.alignment = align
    return tb


def bullets(slide, x, y, w, h, items, size=18):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
    for i, t in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(9)
        r1 = p.add_run(); r1.text = "▪  "; r1.font.color.rgb, r1.font.size = ORANGE, Pt(size)
        r2 = p.add_run(); r2.text = t; r2.font.size, r2.font.name = Pt(size), FONT; r2.font.color.rgb = DARK
    return tb


def new_slide(title, presenter="", notes=""):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.9), title, 30, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.2), Inches(1.2), Inches(0.06)); line.fill.solid(); line.fill.fore_color.rgb = ORANGE; line.line.fill.background()
    text(s, Inches(0.6), Inches(7.0), Inches(8), Inches(0.35), f"Trình bày: {presenter}" if presenter else "", 11, color=BLUE)
    text(s, Inches(11.9), Inches(7.0), Inches(0.9), Inches(0.35), str(state["n"]), 11, color=BLUE, align=PP_ALIGN.RIGHT)
    if notes: s.notes_slide.notes_text_frame.text = (f"[{presenter}] " if presenter else "") + notes
    return s


def picture(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih); pw, ph = int(iw * scale), int(ih * scale)
    return slide.shapes.add_picture(str(path), x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def card(slide, x, y, w, h, head, body, color=BLUE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h); box.fill.solid(); box.fill.fore_color.rgb = GREY; box.line.color.rgb = color
    box.adjustments[0] = .06
    text(slide, x + Inches(.15), y + Inches(.1), w - Inches(.3), Inches(.5), head, 16, True, color)
    text(slide, x + Inches(.15), y + Inches(.6), w - Inches(.3), h - Inches(.7), body, 15)


def table(slide, df, x, y, w, h, size=13, col_w=None):
    gt = slide.shapes.add_table(len(df) + 1, len(df.columns), x, y, w, h).table
    for j, c in enumerate(df.columns):
        cell = gt.cell(0, j); cell.text = str(c); cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]; p.runs[0].font.size, p.runs[0].font.bold, p.runs[0].font.color.rgb = Pt(size), True, WHITE
    for i, row in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(row):
            cell = gt.cell(i, j); cell.text = f"{v:g}" if isinstance(v, float) else str(v)
            cell.fill.solid(); cell.fill.fore_color.rgb = GREY if i % 2 else WHITE
            cell.text_frame.paragraphs[0].runs[0].font.size = Pt(size)
    if col_w:
        for j, cw in enumerate(col_w): gt.columns[j].width = Inches(cw)
    return gt


def native_bar(slide, cats, vals, x, y, w, h, title, number_format="0.00"):
    cd = CategoryChartData(); cd.categories = cats; cd.add_series(title, vals)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, x, y, w, h, cd).chart
    ch.has_legend = False; ch.has_title = True; ch.chart_title.text_frame.text = title
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    pl = ch.plots[0]; pl.has_data_labels = True; pl.data_labels.number_format = number_format; pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(11); pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END; pl.series[0].format.fill.solid(); pl.series[0].format.fill.fore_color.rgb = BLUE
    ch.category_axis.reverse_order = True; ch.category_axis.tick_labels.font.size = Pt(11); ch.value_axis.tick_labels.font.size = Pt(10)
    ch.value_axis.has_major_gridlines = False
    return ch


# ---------------------------------------------------------------- 1. Tiêu đề
s = prs.slides.add_slide(BLANK); state["n"] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, Inches(.8), Inches(1.5), Inches(11.7), Inches(.5), "BÀI TẬP LỚN – LẬP TRÌNH PYTHON CHO HỌC MÁY", 18, True, ORANGE)
text(s, Inches(.8), Inches(2.1), Inches(11.7), Inches(2.4), "Dự đoán kết quả học tập của sinh viên và gợi ý lộ trình cải thiện cá nhân hóa bằng Tối ưu hóa phản thực có ràng buộc", 38, True, WHITE)
text(s, Inches(.8), Inches(5.0), Inches(11.7), Inches(1.6), ["Trần Huyền Trang – 67133670: EDA và xử lý dữ liệu", "Lê Ngọc Bảo Quyên – 67132800: Machine Learning",
     "Nguyễn Phương Anh Anh – 67134436: Thuật toán phản thực và giao diện"], 18, color=WHITE)
s.notes_slide.notes_text_frame.text = "[Cả nhóm] Chào thầy/cô. Nhóm trình bày hệ thống dự đoán điểm thi và gợi ý cách cải thiện cá nhân hóa. Thời gian khoảng 12–14 phút."

# ---------------------------------------------------------------- 2. Bài toán
s = new_slide("Bài toán và câu hỏi nghiên cứu", "Trần Huyền Trang",
              "Nêu vấn đề: lời khuyên chung chung không cá nhân hóa. Nhấn mạnh ràng buộc: sinh viên chỉ đổi được thói quen, không đổi được hoàn cảnh gia đình.")
bullets(s, Inches(.6), Inches(1.5), Inches(7.2), Inches(5), [
    "Lời khuyên “học chăm hơn” không nói rõ cần đổi gì và đổi bao nhiêu",
    "Điểm số chịu ảnh hưởng của cả thói quen (sửa được) lẫn hoàn cảnh (không sửa được)",
    "Câu hỏi 1: Yếu tố nào ảnh hưởng mạnh nhất đến điểm thi?",
    "Câu hỏi 2: Dự đoán điểm của một sinh viên chính xác đến đâu?",
    "Câu hỏi 3: Cần thay đổi tối thiểu những thói quen nào để đạt điểm mục tiêu?"], 19)
card(s, Inches(8.2), Inches(1.6), Inches(4.5), Inches(2.0), "Thói quen (có thể thay đổi)", "Giờ tự học, chuyên cần, giờ ngủ, học phụ đạo, vận động", ORANGE)
card(s, Inches(8.2), Inches(3.9), Inches(4.5), Inches(2.0), "Hoàn cảnh (bất biến)", "Thu nhập gia đình, học vấn phụ huynh, khoảng cách đến trường, giới tính", NAVY)

# ---------------------------------------------------------------- 3. Dữ liệu và quy trình
s = new_slide("Dữ liệu và quy trình tổng thể", "Trần Huyền Trang",
              f"Bộ dữ liệu Kaggle Student Performance Factors, {n_rows:,} sinh viên, {n_cols} thuộc tính. Chỉ vào sơ đồ: dữ liệu → làm sạch/EDA → mô hình → thuật toán phản thực → Streamlit.")
picture(s, FIG / "diagram_architecture.png", Inches(.5), Inches(1.5), Inches(8.2), Inches(5.3))
card(s, Inches(9.0), Inches(1.6), Inches(3.8), Inches(1.6), "Dữ liệu", f"{n_rows:,} sinh viên × {n_cols} thuộc tính (Kaggle)")
card(s, Inches(9.0), Inches(3.4), Inches(3.8), Inches(1.6), "Biến mục tiêu", "Điểm thi cuối kỳ (Exam_Score, thang 100)")
card(s, Inches(9.0), Inches(5.2), Inches(3.8), Inches(1.5), "Công nghệ", "Pandas, NumPy, Matplotlib, scikit-learn, Streamlit", ORANGE)

# ---------------------------------------------------------------- 4. Làm sạch
s = new_slide("Làm sạch dữ liệu", "Trần Huyền Trang",
              "Giải thích lựa chọn: điền thiếu bằng trung vị/mode thay vì xóa dòng vì tỷ lệ thiếu thấp; giữ ngoại lai IQR vì là hồ sơ thật; chỉ sửa giá trị vô lý như điểm trên 100. Dùng regex để chuẩn hóa chuỗi.")
table(s, summ, Inches(.6), Inches(1.6), Inches(6.2), Inches(2.4), 15, [2.8, 1.7, 1.7])
bullets(s, Inches(7.1), Inches(1.5), Inches(5.8), Inches(5), [
    "Thiếu: số → trung vị, phân loại → mode (không xóa dòng)",
    "Trùng lặp: loại bỏ dòng trùng hoàn toàn",
    "Bất thường: điểm vượt 0–100 kéo về giới hạn; số vô lý đặt thiếu rồi điền",
    "Ngoại lai IQR: giữ lại vì là hồ sơ thật",
    "Chuỗi: chuẩn hóa khoảng trắng bằng biểu thức chính quy"], 17)
text(s, Inches(.6), Inches(4.4), Inches(6.2), Inches(2.2), N["missing"][:330] + ("…" if len(N["missing"]) > 330 else ""), 13, color=DARK)

# ---------------------------------------------------------------- 5. EDA: yếu tố ảnh hưởng
s = new_slide("EDA: yếu tố nào ảnh hưởng mạnh nhất đến điểm?", "Trần Huyền Trang",
              "Đọc top 3 từ biểu đồ. Giải thích độ mạnh: |r| cho biến số, η (từ ANOVA) cho biến phân loại, cùng thang 0–1. Nhấn mạnh tương quan không phải nhân quả.")
top = rank.head(10)
native_bar(s, list(top["Biến"]), [float(v) for v in top["Độ mạnh"]], Inches(.5), Inches(1.45), Inches(7.6), Inches(5.4), "Top 10 yếu tố theo độ mạnh liên hệ với điểm thi")
bullets(s, Inches(8.4), Inches(1.6), Inches(4.5), Inches(5), [N["rank"], N.get("group", "")[:260], "Đo bằng |r| (biến số) và η (biến phân loại)"], 15)

# ---------------------------------------------------------------- 6. EDA: hành vi vs điểm
s = new_slide("EDA: thói quen và điểm thi", "Trần Huyền Trang",
              "Hai biểu đồ phân tán cho thấy chiều và độ dốc. Biểu đồ đường: điểm trung bình tăng khi mức chuyên cần/giờ học tăng. Đây là cơ sở để thuật toán chỉ gợi ý thay đổi thói quen.")
scat = [c for k, c in EDA.items() if k.startswith("scatter")][:2]
for i, c in enumerate(scat):
    picture(s, FIG / c["file"], Inches(.5 + i * 4.3), Inches(1.5), Inches(4.2), Inches(3.4))
line = [c for k, c in EDA.items() if k.startswith("line")]
if line: picture(s, FIG / line[0]["file"], Inches(9.1), Inches(1.5), Inches(3.9), Inches(3.4))
bullets(s, Inches(.6), Inches(5.1), Inches(12.2), Inches(1.8), [c["comment"] for c in scat], 14)

# ---------------------------------------------------------------- 7. Mô hình
s = new_slide("Mô hình dự đoán điểm", "Lê Ngọc Bảo Quyên",
              "Giải thích Pipeline: tiền xử lý và mô hình gói chung nên không rò rỉ dữ liệu. Mã hóa thứ tự cho Low<Medium<High, One-Hot cho biến không thứ tự, chuẩn hóa biến số. Chia 80/20, random_state=42.")
bullets(s, Inches(.6), Inches(1.5), Inches(6.6), Inches(5.2), [
    "Pipeline: tiền xử lý + Gradient Boosting Regressor",
    "Biến số: StandardScaler; biến có thứ tự: OrdinalEncoder; biến không thứ tự: One-Hot",
    f"Chia dữ liệu 80% huấn luyện ({M['n_train']:,}) / 20% kiểm tra ({M['n_test']:,}), random_state = 42",
    f"Siêu tham số: {M['params']['n_estimators']} cây, learning_rate {M['params']['learning_rate']}, max_depth {M['params']['max_depth']}",
    "Kiểm định chéo 5 lần để kiểm tra độ ổn định",
    "Lưu mô hình .joblib và .pkl; nạp lại kiểm tra trùng khớp"], 17)
card(s, Inches(7.6), Inches(1.6), Inches(5.2), Inches(2.3), "Vì sao Pipeline?", "Bộ chuẩn hóa chỉ học trên tập huấn luyện nên tập kiểm tra hoàn toàn “chưa thấy”; chỉ cần một tệp để triển khai.")
card(s, Inches(7.6), Inches(4.2), Inches(5.2), Inches(2.3), "Vì sao Gradient Boosting?", "Xử lý tốt hỗn hợp biến, bắt được quan hệ phi tuyến, dự đoán ổn định khi thuật toán gọi nhiều lần.", ORANGE)

# ---------------------------------------------------------------- 8. Kết quả mô hình
s = new_slide("Kết quả đánh giá mô hình", "Lê Ngọc Bảo Quyên",
              f"MAE = trung bình lệch bao nhiêu điểm; RMSE phạt nặng sai số lớn; R² = tỷ lệ phương sai giải thích. R² train {tr['R2']:.2f} so với test {te['R2']:.2f}: chênh lệch nhỏ nghĩa là không quá khớp.")
mt = pd.DataFrame({"Tập": ["Huấn luyện", "Kiểm tra"], "MAE": [round(tr["MAE"], 2), round(te["MAE"], 2)], "RMSE": [round(tr["RMSE"], 2), round(te["RMSE"], 2)], "R²": [round(tr["R2"], 3), round(te["R2"], 3)]})
table(s, mt, Inches(.6), Inches(1.6), Inches(5.6), Inches(1.5), 16)
bullets(s, Inches(.6), Inches(3.5), Inches(5.7), Inches(3.3), [
    f"Sai số trung bình khoảng {te['MAE']:.2f} điểm trên thang 100",
    f"Giải thích khoảng {te['R2']*100:.0f}% phương sai của điểm thi",
    f"CV 5 lần: R² = {M['cv_r2_mean']:.2f} ± {M['cv_r2_std']:.2f}"], 17)
pva = [c for c in json.loads(ML_CHARTS_JSON.read_text(encoding="utf-8")) if c["file"].startswith("ml_01")]
if pva: picture(s, FIG / pva[0]["file"], Inches(6.5), Inches(1.5), Inches(6.4), Inches(5.3))

# ---------------------------------------------------------------- 9. Phản thực
s = new_slide("Tối ưu hóa phản thực có ràng buộc", "Nguyễn Phương Anh Anh",
              "Bài toán ngược: thay vì hỏi 'điểm là bao nhiêu', hỏi 'cần đổi gì để đạt T'. Ràng buộc: chỉ đổi thói quen, tối đa 2, trong giới hạn khả thi, mỗi thay đổi đều cần thiết. Công sức = tổng |thay đổi| chia độ lệch chuẩn của thói quen.")
picture(s, FIG / "diagram_flow.png", Inches(.4), Inches(1.4), Inches(4.4), Inches(5.5))
bullets(s, Inches(5.0), Inches(1.5), Inches(7.9), Inches(5.3), [
    "Cho hồ sơ x và điểm mục tiêu T: tìm x′ có f(x′) ≥ T với công sức nhỏ nhất",
    "Chỉ thay đổi 5 thói quen; hoàn cảnh nhân khẩu học giữ nguyên",
    "Tối đa 2 thói quen mỗi phương án, giá trị nằm trong giới hạn khả thi (giờ ngủ chỉ tăng, tối đa 9 giờ; không bao giờ khuyên ngủ ít đi)",
    "Công sức C = Σ wᵢ·|x′ᵢ − xᵢ| / σᵢ: quy mọi thói quen về cùng thang",
    "Duyệt vét cạn vài trăm ứng viên, dự đoán một lần theo lô, loại thay đổi thừa, lấy Top 3"], 17)

# ---------------------------------------------------------------- 10. Ví dụ + kiểm thử
ex = prof[prof["Phương án"] != "–"]
pick = ex.groupby("Hồ sơ").size().idxmax(); exs = ex[ex["Hồ sơ"] == pick]
n_pass = int((cases["Đánh giá"] == "Đạt").sum())
s = new_slide("Ví dụ gợi ý và kiểm thử", "Nguyễn Phương Anh Anh",
              f"Đọc từng phương án của hồ sơ {pick}. Kiểm thử: {n_pass}/{len(cases)} ca đạt, gồm kiểm tra giữ nguyên hoàn cảnh, tối đa 2 thói quen, trong giới hạn, đạt mục tiêu, ca biên và ca lỗi.")
text(s, Inches(.6), Inches(1.45), Inches(12), Inches(.5), f"Hồ sơ {pick}: điểm dự đoán {exs['Điểm dự đoán hiện tại'].iloc[0]:.1f} → mục tiêu {exs['Điểm mục tiêu'].iloc[0]:.0f}", 18, True, BLUE)
table(s, exs[["Phương án", "Nội dung thay đổi", "Công sức", "Điểm sau thay đổi"]].rename(columns={"Điểm sau thay đổi": "Điểm sau"}), Inches(.6), Inches(2.0), Inches(12.1), Inches(2.0), 13, [1.4, 7.9, 1.3, 1.5])
bullets(s, Inches(.6), Inches(4.6), Inches(12), Inches(2.2), [
    f"{n_pass}/{len(cases)} ca kiểm thử thuật toán đạt (hoàn cảnh giữ nguyên, ≤ 2 thói quen, trong giới hạn, đạt mục tiêu)",
    "Ca biên: mục tiêu đã đạt, mục tiêu không thể đạt, cố đổi hoàn cảnh, đầu vào sai → báo lỗi bằng ngoại lệ tự định nghĩa",
    "Gợi ý cụ thể, ghi rõ giá trị hiện tại và đề xuất, khác với lời khuyên chung chung"], 16)

# ---------------------------------------------------------------- 11. Demo
s = new_slide("Demo ứng dụng Streamlit", "Nguyễn Phương Anh Anh",
              "Demo trực tiếp: kéo thanh trượt thói quen, chọn hoàn cảnh, đặt điểm mục tiêu, xem 3 phương án. Chỉ ra rằng hoàn cảnh không bao giờ bị thay đổi.")
shots = sorted(SHOT.glob("*.png")) if SHOT.exists() else []
if shots:
    n = min(len(shots), 2)
    for i, f in enumerate(shots[:n]): picture(s, f, Inches(.5 + i * 6.3), Inches(1.5), Inches(6.2), Inches(5.3))
else:
    card(s, Inches(.8), Inches(1.8), Inches(11.7), Inches(3.5), "Chèn ảnh chụp màn hình giao diện", "Chạy `streamlit run app.py`, chụp màn hình, lưu vào output/screenshots/ rồi chạy lại `python main.py slides`. Hoặc demo trực tiếp.", ORANGE)

# ---------------------------------------------------------------- 12. Kết luận
s = new_slide("Kết luận, hạn chế và hướng phát triển", "Cả nhóm",
              "Tóm tắt 3 kết quả chính; trung thực về hạn chế: tương quan không phải nhân quả, dữ liệu Kaggle, một mô hình; hướng phát triển: thêm biên an toàn bằng RMSE, trọng số công sức theo khảo sát, dữ liệu thật.")
card(s, Inches(.5), Inches(1.5), Inches(4.0), Inches(3.0), "Kết quả",
     f"Dữ liệu sạch {n_rows:,} dòng; mô hình R² = {te['R2']:.2f}, MAE = {te['MAE']:.2f} điểm; thuật toán trả Top 3 phương án khả thi, {n_pass}/{len(cases)} test đạt.")
card(s, Inches(4.7), Inches(1.5), Inches(4.0), Inches(3.0), "Hạn chế", "Tương quan chưa phải nhân quả; sai số mô hình ≈ MAE; một mô hình; dữ liệu công khai chưa kiểm chứng thực tế.", ORANGE)
card(s, Inches(8.9), Inches(1.5), Inches(4.0), Inches(3.0), "Hướng phát triển", "Biên an toàn theo RMSE; trọng số công sức do người dùng chọn; dữ liệu thật của trường; triển khai web.", NAVY)
bullets(s, Inches(.6), Inches(4.8), Inches(12.2), Inches(2), ["Hệ thống cá nhân hóa lời khuyên và tôn trọng ràng buộc hoàn cảnh của sinh viên", "Kết quả mang tính tham khảo, không thay thế tư vấn học tập"], 17)

# ---------------------------------------------------------------- 13. Phân công + hỏi đáp
s = new_slide("Phân công và hỏi đáp", "Cả nhóm", "Mỗi thành viên sẵn sàng giải thích phần mã mình phụ trách. Xem tệp CauHoi_Van_Dap.docx để luyện trả lời.")
table(s, pd.DataFrame({"Thành viên": ["Trần Huyền Trang", "Lê Ngọc Bảo Quyên", "Nguyễn Phương Anh Anh"],
                       "Phần phụ trách": ["Gói eda: đọc, làm sạch, phân tích, 10 biểu đồ", "Gói ml: tiền xử lý, huấn luyện, đánh giá, lưu mô hình", "counterfactual.py, app.py: thuật toán, giao diện, kiểm thử"]}),
      Inches(.6), Inches(1.7), Inches(12.1), Inches(2.4), 16, [3.6, 8.5])
text(s, Inches(.6), Inches(4.8), Inches(12), Inches(1.5), "Cảm ơn thầy/cô đã lắng nghe. Nhóm xin nhận câu hỏi!", 30, True, NAVY, PP_ALIGN.CENTER)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("Đã tạo slide:", OUT, f"({state['n']} slide)")
