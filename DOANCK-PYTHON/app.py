"""Ứng dụng Streamlit: dự đoán điểm và gợi ý Top 3 lộ trình cải thiện.

Giao diện tiếng Việt do Nguyễn Phương Anh Anh thiết kế; thuật toán phản thực là lớp CounterfactualOptimizer (counterfactual.py).
Chạy:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

from config import DATA_CLEAN, HABIT_CFG, HABITS, METRICS_PATH, MODEL_PATH, TARGET
from counterfactual import CounterfactualOptimizer, StudentProfile
from ml import DataReader, MLProjectError, ModelStore

st.set_page_config(page_title="Gợi ý Lộ trình Học tập", page_icon="🎓", layout="wide")


@st.cache_resource
def load():
    data = DataReader().read(DATA_CLEAN)
    model = ModelStore().load(MODEL_PATH)
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metrics = {}
    return data, CounterfactualOptimizer(model, data), metrics


try:
    data, opt, metrics = load()
except MLProjectError as err:
    st.error(f"Chưa chạy được ứng dụng: {err}")
    st.info("Hãy chạy `python main.py eda` và `python main.py train` trước để tạo dữ liệu sạch và mô hình.")
    st.stop()

# ánh xạ Việt -> Anh (giữ đúng schema dataset gốc)
MAP_LEVEL = {"Thấp": "Low", "Trung bình": "Medium", "Cao": "High"}
MAP_EDU = {"Trung học phổ thông": "High School", "Cao đẳng / Đại học": "College", "Sau đại học": "Postgraduate"}
MAP_DIST = {"Gần": "Near", "Trung bình": "Moderate", "Xa": "Far"}
MAP_GENDER = {"Nam": "Male", "Nữ": "Female"}
MAP_SCHOOL = {"Công lập": "Public", "Tư thục": "Private"}
MAP_YN = {"Có": "Yes", "Không": "No"}
MAP_PEER = {"Tiêu cực": "Negative", "Trung lập": "Neutral", "Tích cực": "Positive"}

st.markdown("""
<style>
    /* Nền tổng thể xanh dương rất nhạt, dịu mắt */
    .stApp {
        background-color: #f4f8fc;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.2rem;
        max-width: 1180px;
    }
    /* Sidebar trắng sạch, viền xanh nhạt */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #dbeafe;
    }
    /* Hero Header tông xanh dương dịu */
    .hero-box {
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 55%, #38bdf8 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 22px -6px rgba(37, 99, 235, 0.28);
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #e0f2fe;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    div.stButton > button { width: 100%; }
    /* Nút bấm xanh dương đồng bộ */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2563eb, #0ea5e9) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.72rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.28) !important;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35) !important;
    }
    /* Thẻ Metric mềm mại */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #dbeafe;
        padding: 16px 20px;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(30, 64, 175, 0.04);
    }
    /* Badge trên thẻ phương án */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    .badge-best {
        background-color: #dbeafe;
        color: #1e40af;
    }
    .badge-alt {
        background-color: #e0f2fe;
        color: #0369a1;
    }
    /* Thẻ phương án */
    .opt-card {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-top: 4px solid #38bdf8;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 14px rgba(30, 64, 175, 0.05);
        height: 100%;
    }
    .opt-card-best {
        border-top: 4px solid #2563eb;
    }
    .opt-score {
        font-size: 2rem;
        font-weight: 800;
        color: #1e3a8a;
        line-height: 1.1;
    }
    .opt-gain {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 0.85rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 6px;
        margin-top: 6px;
    }
    .opt-effort {
        font-size: 0.83rem;
        color: #64748b;
        margin: 0.75rem 0 0.9rem 0;
        padding-bottom: 0.7rem;
        border-bottom: 1px dashed #cbd5e1;
    }
    .change-item {
        background: #f8fbff;
        border: 1px solid #e0f2fe;
        border-radius: 9px;
        padding: 8px 12px;
        margin-bottom: 8px;
        font-size: 0.9rem;
        color: #1e293b;
    }
    /* Ẩn footer mặc định */
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-box">
    <p class="hero-title">🎓 Hệ thống Dự đoán Điểm &amp; Gợi ý Lộ trình Cải thiện</p>
    <p class="hero-sub">Mô hình: <b>Gradient Boosting (Pipeline)</b> &nbsp;•&nbsp; Thuật toán: <b>Tối ưu hóa phản thực có ràng buộc (Counterfactual Optimization)</b></p>
</div>
""", unsafe_allow_html=True)


def num_slider(label, col, default):
    lo, hi = int(data[col].min()), int(data[col].max())
    return st.slider(label, lo, hi, min(max(default, lo), hi))


with st.sidebar:
    st.markdown("### 📋 Hồ sơ sinh viên")
    with st.expander("1. Nền tảng & Học lực (cố định)", expanded=True):
        previous_scores = num_slider("Điểm kỳ trước", "Previous_Scores", 70)
        motivation = st.selectbox("Động lực học tập", list(MAP_LEVEL), index=1)
        family_income = st.selectbox("Thu nhập gia đình", list(MAP_LEVEL), index=1)
        parent_edu = st.selectbox("Học vấn phụ huynh", list(MAP_EDU), index=1)
        distance = st.selectbox("Khoảng cách đến trường", list(MAP_DIST), index=0)
        gender = st.selectbox("Giới tính", list(MAP_GENDER), index=0)
        school_type = st.selectbox("Loại trường", list(MAP_SCHOOL), index=0)
    with st.expander("2. Thói quen hiện tại (có thể cải thiện)", expanded=True):
        hours = num_slider("Giờ tự học mỗi tuần", "Hours_Studied", 20)
        attendance = num_slider("Tỷ lệ chuyên cần (%)", "Attendance", 80)
        sleep = num_slider("Giờ ngủ mỗi ngày", "Sleep_Hours", 7)
        tutoring = num_slider("Số buổi học phụ đạo/tháng", "Tutoring_Sessions", 1)
        physical = num_slider("Giờ vận động thể chất/tuần", "Physical_Activity", 3)
    with st.expander("3. Yếu tố khác (cố định khi gợi ý)"):
        involvement = st.selectbox("Phụ huynh quan tâm, tham gia", list(MAP_LEVEL), index=1)
        resources = st.selectbox("Tiếp cận tài liệu học tập", list(MAP_LEVEL), index=1)
        teacher = st.selectbox("Chất lượng giáo viên", list(MAP_LEVEL), index=1)
        peer = st.selectbox("Ảnh hưởng của bạn bè", list(MAP_PEER), index=1)
        extra = st.selectbox("Tham gia ngoại khóa", list(MAP_YN), index=1)
        internet = st.selectbox("Có Internet", list(MAP_YN), index=0)
        disability = st.selectbox("Khó khăn trong học tập", list(MAP_YN), index=1)
    st.markdown("### 🎯 Mục tiêu điểm số")
    target_score = st.number_input("Điểm mục tiêu", min_value=50.0, max_value=100.0, value=70.0, step=1.0)
    st.caption("ℹ️ Giao diện tự ánh xạ tiếng Việt sang định dạng gốc của bộ dữ liệu (19 cột). Chỉ nhóm thói quen được phép thay đổi trong gợi ý.")

profile = StudentProfile({
    "Hours_Studied": hours, "Attendance": attendance, "Sleep_Hours": sleep, "Tutoring_Sessions": tutoring, "Physical_Activity": physical,
    "Previous_Scores": previous_scores, "Motivation_Level": MAP_LEVEL[motivation], "Family_Income": MAP_LEVEL[family_income],
    "Parental_Education_Level": MAP_EDU[parent_edu], "Distance_from_Home": MAP_DIST[distance], "Gender": MAP_GENDER[gender],
    "School_Type": MAP_SCHOOL[school_type], "Parental_Involvement": MAP_LEVEL[involvement], "Access_to_Resources": MAP_LEVEL[resources],
    "Extracurricular_Activities": MAP_YN[extra], "Internet_Access": MAP_YN[internet], "Teacher_Quality": MAP_LEVEL[teacher],
    "Peer_Influence": MAP_PEER[peer], "Learning_Disabilities": MAP_YN[disability]})

if st.button("✨ Phân tích & Đề xuất Lộ trình", type="primary"):
    try:
        res = opt.suggest(profile, float(target_score), top_k=3)
    except MLProjectError as err:
        st.error(f"Không tạo được gợi ý: {err}")
        st.stop()
    current, gap = res.current_score, round(target_score - res.current_score, 2)

    c1, c2, c3 = st.columns(3)
    c1.metric("Điểm dự đoán hiện tại", f"{current:.2f}")
    c2.metric("Điểm mục tiêu", f"{target_score:.2f}")
    c3.metric("Khoảng cách cần tăng", f"{max(0.0, gap):.2f} điểm",
              delta="Đã đạt mục tiêu" if gap <= 0 else f"Còn thiếu {gap:.2f}", delta_color="normal" if gap <= 0 else "inverse")
    progress = min(1.0, max(0.0, current / target_score)) if target_score > 0 else 1.0
    st.progress(progress, text=f"Mức độ tiệm cận mục tiêu: {progress * 100:.1f}%")
    if metrics:
        st.caption(f"Sai số trung bình của mô hình trên tập kiểm tra: ±{metrics['test']['MAE']:.2f} điểm (MAE), R² = {metrics['test']['R2']:.2f}.")

    if res.status == "achieved":
        st.success("🎉 Chúc mừng! Điểm dự đoán hiện tại của bạn đã đạt hoặc vượt mục tiêu.")
    elif res.status == "none":
        st.warning("⚠️ Chưa tìm thấy phương án khả thi chỉ bằng cách sửa tối đa 2 thói quen trong giới hạn hợp lý. "
                   "Hãy thử giảm nhẹ điểm mục tiêu hoặc điều chỉnh các yếu tố nền tảng.")
    else:
        if res.message:
            st.info(res.message)
        tab1, tab2 = st.tabs(["🎯 Lộ trình đề xuất", "📊 Biểu đồ so sánh"])
        with tab1:
            cols = st.columns(len(res.plans) if len(res.plans) >= 2 else [1, 1])
            for idx, plan in enumerate(res.plans, 1):
                with cols[idx - 1]:
                    best = idx == 1
                    badge = ('<span class="badge badge-best">★ Phương án 1 • Ít nỗ lực nhất</span>' if best
                             else f'<span class="badge badge-alt">Phương án {idx}</span>')
                    items = "".join(
                        f'<div class="change-item"><b>{HABIT_CFG[h]["label"]}:</b> {o:g} → <b>{n:g}</b> '
                        f'<span style="color:#1d4ed8;font-weight:700;">({n - o:+g} {HABIT_CFG[h]["unit"]})</span></div>'
                        for h, (o, n) in plan.changes.items())
                    st.markdown(f"""
                    <div class="opt-card{' opt-card-best' if best else ''}">
                        {badge}
                        <div class="opt-score">{plan.new_score:.2f}</div>
                        <div class="opt-gain">↑ +{plan.new_score - current:.2f} điểm</div>
                        <div class="opt-effort">Chỉ số nỗ lực: <b>{plan.cost:.2f}</b> (càng thấp càng dễ làm)</div>
                        <div style="font-size:0.85rem;font-weight:700;color:#475569;margin-bottom:8px;">Cần thay đổi:</div>
                        {items}
                    </div>""", unsafe_allow_html=True)
            st.caption("🔒 Các yếu tố hoàn cảnh (thu nhập, học vấn phụ huynh, khoảng cách, giới tính, loại trường) được giữ nguyên trong mọi phương án.")
        with tab2:
            chart = pd.DataFrame({"Phương án": ["Hiện tại"] + [f"Phương án {i}" for i in range(1, len(res.plans) + 1)],
                                  "Điểm dự đoán": [current] + [p.new_score for p in res.plans]}).set_index("Phương án")
            st.bar_chart(chart, color="#3b82f6", height=320)
        export = pd.DataFrame([{"Phương án": i, "Thói quen": HABIT_CFG[h]["label"], "Hiện tại": o, "Đề xuất": n,
                                "Công sức": round(p.cost, 2), "Điểm sau thay đổi": round(p.new_score, 1)}
                               for i, p in enumerate(res.plans, 1) for h, (o, n) in p.changes.items()])
        st.download_button("⬇️ Tải các phương án (CSV)", export.to_csv(index=False).encode("utf-8-sig"), "goi_y_cai_thien.csv", "text/csv")
else:
    st.info("👈 Điền hồ sơ sinh viên ở thanh bên trái, sau đó bấm **Phân tích & Đề xuất Lộ trình** để xem gợi ý.")
