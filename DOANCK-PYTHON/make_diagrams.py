"""Vẽ sơ đồ kiến trúc tổng thể và sơ đồ lớp bằng matplotlib."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from config import FIG_DIR

FIG_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, color="#DCE6F5", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, text=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=8, style="italic")


# ---------- Kiến trúc tổng thể ----------
fig, ax = plt.subplots(figsize=(11, 5.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
box(ax, 0.2, 3.6, 2.2, 1.0, "Dữ liệu gốc\nStudentPerformance\nFactors.csv (Kaggle)", "#F5E6C8")
box(ax, 3.2, 3.6, 2.4, 1.0, "Làm sạch & EDA\nEDA_TranHuyenTrang\n.ipynb", "#DCE6F5")
box(ax, 6.4, 3.6, 2.2, 1.0, "Dữ liệu sạch\n(.csv)", "#F5E6C8")
box(ax, 9.0, 3.6, 1.8, 1.0, "Báo cáo EDA,\nbảng, biểu đồ", "#E6F2E0")
box(ax, 6.4, 1.9, 2.2, 1.0, "Huấn luyện mô hình\ntrain_model.py\n(Gradient Boosting)", "#DCE6F5")
box(ax, 3.2, 1.9, 2.4, 1.0, "Mô hình đã huấn luyện\nstudent_model.joblib", "#F5E6C8")
box(ax, 0.2, 1.9, 2.4, 1.0, "Thuật toán phản thực\ncounterfactual.py", "#DCE6F5")
box(ax, 0.2, 0.2, 2.4, 1.0, "Giao diện Streamlit\napp.py", "#DCE6F5", bold=True)
box(ax, 4.6, 0.2, 2.2, 1.0, "Người dùng\n(sinh viên)", "#E6F2E0")
arrow(ax, 2.4, 4.1, 3.2, 4.1); arrow(ax, 5.6, 4.1, 6.4, 4.1); arrow(ax, 8.6, 4.1, 9.0, 4.1)
arrow(ax, 7.5, 3.6, 7.5, 2.9); arrow(ax, 6.4, 2.4, 5.6, 2.4); arrow(ax, 3.2, 2.4, 2.6, 2.4)
arrow(ax, 1.4, 1.9, 1.4, 1.2); arrow(ax, 4.6, 0.95, 2.6, 0.95, "nhập hồ sơ, điểm mục tiêu"); arrow(ax, 2.6, 0.45, 4.6, 0.45); ax.text(3.6, 0.2, "3 gợi ý cải thiện", ha="center", fontsize=8, style="italic")
ax.set_title("Kiến trúc tổng thể của hệ thống", fontsize=12, fontweight="bold")
plt.savefig(FIG_DIR / "diagram_architecture.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- Sơ đồ lớp ----------
def cls(ax, x, y, w, name, attrs, methods, color):
    h = 0.55 + 0.24 * (len(attrs) + len(methods)) + (0.12 if methods else 0)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=color, ec="#333", lw=1.3))
    ax.text(x + w / 2, y + h - 0.2, name, ha="center", va="center", fontsize=10, fontweight="bold")
    ya = y + h - 0.4
    ax.plot([x, x + w], [ya, ya], color="#333", lw=1)
    for i, a in enumerate(attrs):
        ax.text(x + 0.08, ya - 0.18 - 0.24 * i, a, fontsize=8, va="center")
    ym = ya - 0.12 - 0.24 * len(attrs)
    if methods:
        ax.plot([x, x + w], [ym, ym], color="#333", lw=1)
    for i, m in enumerate(methods):
        ax.text(x + 0.08, ym - 0.18 - 0.24 * i, m, fontsize=8, va="center")
    return (x, y, w, h)

fig, ax = plt.subplots(figsize=(11.5, 6.2)); ax.set_xlim(0, 11.5); ax.set_ylim(0, 6.2); ax.axis("off")
a = cls(ax, 0.2, 3.2, 3.2, "StudentProfile", ["+ values: dict"],
        ["+ habits / demographics / others", "+ to_frame(): DataFrame", "+ with_changes(changes)", "+ validate(schema)"], "#E6F2E0")
b = cls(ax, 0.2, 0.3, 3.2, "DataSchema", ["+ num_ranges: dict", "+ cat_values: dict"], ["+ from_dataframe(df)"], "#F5E6C8")
c = cls(ax, 4.2, 2.6, 3.6, "CounterfactualOptimizer",
        ["+ model: Pipeline", "+ max_changes: int", "+ bounds, sigma, schema"],
        ["+ predict(profile): float", "+ candidate_values(habit, cur)", "+ cost(changes): float", "+ suggest(profile, target, top_k)"], "#DCE6F5")
d = cls(ax, 8.6, 3.9, 2.7, "CFResult", ["+ current_score", "+ target, status", "+ message", "+ plans: list[Plan]"], [], "#F5E6C8")
e = cls(ax, 8.6, 0.6, 2.7, "Plan", ["+ changes: dict", "+ cost: float", "+ new_score: float"], ["+ describe(): str"], "#F5E6C8")
arrow(ax, 4.2, 4.2, 3.4, 4.2, "dùng"); arrow(ax, 4.2, 3.2, 3.4, 1.3, "kiểm tra miền"); arrow(ax, 7.8, 4.6, 8.6, 4.6, "trả về")
arrow(ax, 9.95, 3.9, 9.95, 2.5, "chứa 0..3"); arrow(ax, 7.8, 3.1, 8.6, 2.0, "tạo")
ax.set_title("Sơ đồ lớp của thuật toán phản thực", fontsize=12, fontweight="bold")
plt.savefig(FIG_DIR / "diagram_class.png", dpi=150, bbox_inches="tight"); plt.close()
print("Đã vẽ 2 sơ đồ trong", FIG_DIR)


# ---------- Sơ đồ lớp của gói ml (phần Machine Learning) ----------
fig, ax = plt.subplots(figsize=(15.5, 9)); ax.set_xlim(0, 17.6); ax.set_ylim(0, 9.6); ax.axis("off")
A, Bc, C = 7.3, 3.9, 0.3
cls(ax, 0.2, A, 3.8, "DataReader", ["+ read_attempts: int", "+ last_rows: int"], ["+ supported_formats (property)", "+ read(path): DataFrame"], "#E6F2E0")
cls(ax, 4.5, A, 4.0, "SchemaValidator", ["+ target: str"], ["+ required_columns (property)", "+ normalize_name / normalize_text", "+ validate(df): DataFrame"], "#E6F2E0")
cls(ax, 9.0, A, 3.9, "FeatureBuilder", ["+ columns: list"], ["+ ordinal/nominal/numeric_columns (property)", "+ build(): ColumnTransformer", "+ plan_table(): DataFrame"], "#DCE6F5")
cls(ax, 0.2, Bc, 3.8, "ResultWriter", ["+ files_written: list"], ["+ write_table(df, stem, formats)", "+ write_excel_sheets(...)", "+ write_json(obj, path)"], "#F5E6C8")
cls(ax, 4.5, Bc, 4.0, "ModelTrainer", ["+ params: dict", "+ pipeline_, best_params_, cv_scores_"], ["+ is_fitted / pipeline (property)", "+ build_pipeline(columns)", "+ tune(X, y) / fit(X, y)", "+ cross_validate(X, y)"], "#DCE6F5")
cls(ax, 9.0, Bc, 3.9, "DataSplitter", ["+ test_size, random_state"], ["+ train_fraction (property)", "+ split(df): Split"], "#DCE6F5")
cls(ax, 0.2, C, 3.8, "ModelStore", ["+ joblib_path, pkl_path"], ["+ save(pipeline) / load(path)", "+ verify_roundtrip(...)"], "#F5E6C8")
cls(ax, 4.5, C, 4.0, "ModelEvaluator", [], ["+ metrics(y, ŷ): MAE, RMSE, R²", "+ evaluate(model, X, y)", "+ importance_table(...)", "+ error_by_quartile(...)"], "#DCE6F5")
cls(ax, 9.0, C, 3.9, "MLVisualizer", ["+ charts (property)"], ["+ pred_vs_actual … (8 biểu đồ)", "+ save_index(path)"], "#DCE6F5")
cls(ax, 13.5, 3.0, 3.9, "Hệ thống ngoại lệ", ["MLProjectError ◁ Exception", "  ◁ DataLoadError(path)", "  ◁ SchemaError(problems)", "  ◁ ModelNotTrainedError", "  ◁ ModelIOError(path)", "  ◁ OutputWriteError"], [], "#F9DCDC")
arrow(ax, 4.0, A + 0.7, 4.5, A + 0.7, "df")
arrow(ax, 8.5, A + 0.7, 9.0, A + 0.7)
arrow(ax, 10.9, A, 10.9, Bc + 1.4)
arrow(ax, 9.0, Bc + 0.8, 8.5, Bc + 0.8, "dùng")
arrow(ax, 6.5, Bc, 6.5, C + 1.5, "mô hình")
arrow(ax, 4.5, Bc + 0.5, 4.0, C + 1.1, "lưu")
arrow(ax, 8.5, C + 0.7, 9.0, C + 0.7, "sai số")
arrow(ax, 12.9, 4.6, 13.5, 4.6)
ax.text(13.2, 5.2, "ném", fontsize=8, style="italic")
ax.set_title("Sơ đồ lớp của gói ml (phần Machine Learning)", fontsize=12, fontweight="bold")
plt.savefig(FIG_DIR / "diagram_class_ml.png", dpi=150, bbox_inches="tight"); plt.close()
print("Đã vẽ sơ đồ lớp gói ml")


# ---------- Sơ đồ lớp của gói eda (phần EDA) ----------
fig, ax = plt.subplots(figsize=(14, 6.4)); ax.set_xlim(0, 15.2); ax.set_ylim(0, 6.6); ax.axis("off")
cls(ax, 0.2, 3.5, 3.6, "DatasetLoader", ["+ reader: DataReader", "+ writer: ResultWriter"], ["+ load(path, raw_copy_stem)", "+ split_columns(df)", "+ schema_table(df)"], "#E6F2E0")
cls(ax, 4.4, 3.5, 3.9, "DataCleaner", ["+ target, range_rules"], ["+ normalize_text(value)  [regex]", "+ run(df_raw): (df, report)"], "#DCE6F5")
cls(ax, 8.9, 3.5, 3.0, "CleaningReport", ["+ missing_table, dup_table", "+ range_table, iqr_table", "+ impute_table, summary_table"], ["+ tables(): dict"], "#F5E6C8")
cls(ax, 4.4, 0.2, 4.2, "DataAnalyzer", ["+ df, schema, rank_"], ["+ numeric/categorical/behavior_columns", "+ describe_numeric/categorical()", "+ factor_ranking()  [groupby, merge]", "+ build_comments(report)"], "#DCE6F5")
cls(ax, 9.3, 0.2, 3.2, "EDAVisualizer", ["+ charts (property)"], ["+ draw_all(): 10 biểu đồ", "+ save_index(path)"], "#DCE6F5")
cls(ax, 12.3, 3.5, 2.8, "EDAPipeline", ["+ loader, cleaner, writer"], ["+ run(path): dict"], "#F9DCDC")
cls(ax, 0.2, 0.2, 3.6, "EDAReportBuilder", ["+ tables, charts, comments"], ["+ build(out_path)"], "#F5E6C8")
arrow(ax, 3.8, 4.4, 4.4, 4.4, "df"); arrow(ax, 8.3, 4.4, 8.9, 4.4, "tạo"); arrow(ax, 6.4, 3.5, 6.4, 2.6, "df sạch"); arrow(ax, 8.6, 1.3, 9.3, 1.3)
arrow(ax, 12.3, 4.4, 11.9, 4.4, "điều phối"); arrow(ax, 4.4, 1.2, 3.8, 1.2)
ax.set_title("Sơ đồ lớp của gói eda (phần EDA và xử lý dữ liệu)", fontsize=12, fontweight="bold")
plt.savefig(FIG_DIR / "diagram_class_eda.png", dpi=150, bbox_inches="tight"); plt.close()
print("Đã vẽ sơ đồ lớp gói eda")


# ---------- Sơ đồ xử lý (lưu đồ) của thuật toán gợi ý ----------
from matplotlib.patches import Polygon

fig, ax = plt.subplots(figsize=(7.6, 10)); ax.set_xlim(0, 10); ax.set_ylim(0, 13.2); ax.axis("off")
def fbox(y, text, color="#DCE6F5", w=5.6, h=0.95):
    box(ax, 5 - w / 2, y, w, h, text, color, fs=9)
steps = [(12.0, "Người dùng nhập hồ sơ và điểm mục tiêu T"), (10.7, "Kiểm tra hồ sơ hợp lệ (StudentProfile.validate)"),
         (9.4, "Dự đoán điểm hiện tại s = f(x)")]
for y, t in steps: fbox(y, t)
ax.add_patch(Polygon([[5, 8.9], [7.4, 7.9], [5, 6.9], [2.6, 7.9]], closed=True, fc="#FFF2CC", ec="#333", lw=1.2))
ax.text(5, 7.9, "s ≥ T ?", ha="center", va="center", fontsize=10, fontweight="bold")
box(ax, 7.7, 7.45, 2.1, 0.9, "Trạng thái\n'achieved',\nkhông cần đổi", "#E6F2E0", fs=8)
arrow(ax, 7.4, 7.9, 7.7, 7.9, "Có")
fbox(5.5, "Sinh hồ sơ ứng viên: đổi 1 hoặc 2 thói quen\ntrong giới hạn khả thi; giữ nguyên hoàn cảnh")
fbox(4.2, "Dự đoán điểm của TẤT CẢ ứng viên (một lần, theo lô)")
fbox(2.9, "Giữ ứng viên có f(x') ≥ T; loại phương án\ncó thay đổi thừa")
fbox(1.6, "Mỗi tổ hợp thói quen chọn phương án công sức nhỏ nhất;\nsắp xếp tăng dần, lấy Top 3", h=1.0, w=6.4)
fbox(0.3, "Trả về CFResult và hiển thị 3 phương án", "#F5E6C8")
for y1, y2 in ((12.0, 11.65), (10.7, 10.35), (9.4, 8.9), (6.9, 6.45), (5.5, 5.15), (4.2, 3.85), (2.9, 2.6), (1.6, 1.25)):
    arrow(ax, 5, y1, 5, y2)
arrow(ax, 5, 6.9, 5, 6.45, "Không")
ax.set_title("Sơ đồ xử lý của thuật toán Tối ưu hóa phản thực có ràng buộc", fontsize=11, fontweight="bold")
plt.savefig(FIG_DIR / "diagram_flow.png", dpi=150, bbox_inches="tight"); plt.close()
print("Đã vẽ lưu đồ xử lý")
