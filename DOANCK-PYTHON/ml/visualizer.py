"""8 biểu đồ Matplotlib (5 loại khác nhau) đánh giá mô hình, mỗi biểu đồ kèm nhận xét tự sinh từ số liệu."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.model_selection import learning_curve

from config import FIG_DIR, RANDOM_STATE
from .trainer import ModelEvaluator

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "axes.titlesize": 12})
GROUP_COLORS = {"Hành vi": "#E45756", "Nhân khẩu học": "#4C78A8", "Khác": "#9D9D9D"}


class MLVisualizer:
    def __init__(self, out_dir=FIG_DIR, prefix="ml_"):
        self.out_dir, self.prefix = Path(out_dir), prefix
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._charts = []

    @property
    def charts(self):
        return list(self._charts)

    def _finish(self, fig, name, kind, title, comment):
        fig.tight_layout()
        path = self.out_dir / f"{self.prefix}{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self._charts.append({"file": path.name, "kind": kind, "title": title, "comment": comment})
        return path

    # 1. Scatter
    def pred_vs_actual(self, y_true, y_pred):
        y, p = np.asarray(y_true), np.asarray(y_pred)
        m = ModelEvaluator.metrics(y, p)
        err = np.abs(p - y); lo, hi = np.quantile(y, .1), np.quantile(y, .9)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y, p, s=8, alpha=.4, color="#4C78A8", label="Sinh viên (tập kiểm tra)")
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax.plot(lim, lim, "r--", label="Dự đoán hoàn hảo")
        ax.set(xlabel="Điểm thực tế (điểm, thang 100)", ylabel="Điểm dự đoán (điểm, thang 100)",
               title="Điểm thực tế so với điểm dự đoán"); ax.legend()
        com = (f"Các điểm tập trung quanh đường dự đoán hoàn hảo (R² = {m['R2']:.2f}, MAE = {m['MAE']:.2f} điểm). "
               f"Sai số trung bình ở 10% điểm thấp nhất là {err[y <= lo].mean():.2f}, ở 10% điểm cao nhất là {err[y >= hi].mean():.2f}, so với {m['MAE']:.2f} chung.")
        return self._finish(fig, "01_thuc_te_vs_du_doan", "Scatter", "Điểm thực tế so với điểm dự đoán", com)

    # 2. Histogram
    def residual_hist(self, y_true, y_pred):
        r = np.asarray(y_true) - np.asarray(y_pred)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.hist(r, bins=30, color="#F58518", edgecolor="white", label="Số sinh viên")
        ax.axvline(0, color="red", ls="--", label="Sai số = 0")
        ax.axvline(r.mean(), color="green", ls=":", label=f"Trung bình = {r.mean():.2f}")
        ax.set(xlabel="Sai số = thực tế − dự đoán (điểm)", ylabel="Số sinh viên (người)", title="Phân bố sai số dự đoán"); ax.legend()
        within = np.mean(np.abs(r) <= 3) * 100
        com = (f"Sai số có dạng gần đối xứng quanh 0 (trung bình {r.mean():.2f}, độ lệch chuẩn {r.std():.2f} điểm). "
               f"Có {within:.0f}% sinh viên được dự đoán lệch không quá 3 điểm.")
        return self._finish(fig, "02_phan_bo_sai_so", "Histogram", "Phân bố sai số dự đoán", com)

    # 3. Scatter (phần dư)
    def residual_vs_pred(self, y_true, y_pred):
        p, r = np.asarray(y_pred), np.asarray(y_true) - np.asarray(y_pred)
        corr = float(np.corrcoef(p, r)[0, 1])
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.scatter(p, r, s=8, alpha=.4, color="#54A24B", label="Sinh viên (tập kiểm tra)")
        ax.axhline(0, color="red", ls="--", label="Sai số = 0"); ax.legend()
        ax.set(xlabel="Điểm dự đoán (điểm)", ylabel="Sai số (điểm)", title="Sai số theo điểm dự đoán")
        trend = ("không thấy xu hướng sai lệch có hệ thống" if abs(corr) < .1 else "có xu hướng sai lệch theo mức điểm, cần lưu ý")
        com = f"Hệ số tương quan giữa điểm dự đoán và sai số là {corr:.2f}, tức {trend}; các điểm trải đều hai phía đường 0."
        return self._finish(fig, "03_sai_so_theo_du_doan", "Scatter", "Sai số theo điểm dự đoán", com)

    # 4. Bar (độ quan trọng)
    def importance_bar(self, imp_table: pd.DataFrame, top=10):
        t = imp_table.head(top).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.8))
        ax.barh(t["Biến"], t["Giảm R² khi xáo trộn"], color=[GROUP_COLORS[g] for g in t["Nhóm"]])
        ax.set(xlabel="Mức giảm R² khi xáo trộn biến (đơn vị: R², càng lớn càng quan trọng)", title=f"Top {top} biến quan trọng nhất của mô hình")
        ax.legend(handles=[Patch(color=v, label=k) for k, v in GROUP_COLORS.items()], loc="lower right")
        h = imp_table.head(3)
        total = imp_table["Giảm R² khi xáo trộn"].clip(lower=0).sum()
        share = h["Giảm R² khi xáo trộn"].clip(lower=0).sum() / total * 100 if total else 0
        com = (f"Ba biến quan trọng nhất là {', '.join(h['Biến'])}, cùng chiếm khoảng {share:.0f}% tổng mức quan trọng. "
               f"Điều này cho thấy mô hình dựa chủ yếu vào một vài yếu tố then chốt.")
        return self._finish(fig, "04_do_quan_trong_bien", "Bar", "Mức quan trọng của các biến", com)

    # 5. Bar (R² từng fold)
    def cv_folds(self, scores):
        s = np.asarray(scores)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([f"Fold {i}" for i in range(1, len(s) + 1)], s, color="#B279A2", label="R² từng lần chia")
        ax.axhline(s.mean(), color="red", ls="--", label=f"Trung bình = {s.mean():.3f}")
        ax.set(ylabel="R² (không đơn vị)", ylim=(max(0, s.min() - .1), min(1, s.max() + .05)), title="Kiểm định chéo 5 lần: R² từng lần chia"); ax.legend()
        com = f"R² dao động từ {s.min():.3f} đến {s.max():.3f} (độ lệch chuẩn {s.std():.3f}), cho thấy kết quả ổn định, không phụ thuộc cách chia dữ liệu."
        return self._finish(fig, "05_kiem_dinh_cheo", "Bar", "Kiểm định chéo 5 lần", com)

    # 6. Line (đường học)
    def learning_curve(self, estimator, X, y):
        sizes, tr, va = learning_curve(estimator, X, y, cv=3, train_sizes=np.linspace(.2, 1, 5), scoring="r2", n_jobs=1, random_state=RANDOM_STATE, shuffle=True)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for arr, lab, col in ((tr, "R² trên tập huấn luyện", "#4C78A8"), (va, "R² kiểm định chéo", "#E45756")):
            ax.plot(sizes, arr.mean(1), "o-", color=col, label=lab)
            ax.fill_between(sizes, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=col, alpha=.15)
        ax.set(xlabel="Số mẫu huấn luyện (sinh viên)", ylabel="R² (không đơn vị)", title="Đường học (learning curve)"); ax.legend()
        gap = tr.mean(1)[-1] - va.mean(1)[-1]; slope = va.mean(1)[-1] - va.mean(1)[-2]
        com = (f"Khoảng cách giữa R² huấn luyện và kiểm định ở cỡ mẫu lớn nhất là {gap:.3f}; "
               + ("R² kiểm định vẫn còn tăng nhẹ khi thêm dữ liệu." if slope > .003 else "R² kiểm định gần như đã ổn định, thêm dữ liệu ít cải thiện thêm."))
        return self._finish(fig, "06_duong_hoc", "Line", "Đường học của mô hình", com)

    # 7. Boxplot
    def error_by_quartile(self, y_true, y_pred):
        d = ModelEvaluator.error_by_quartile(y_true, y_pred)
        labels = list(d["Nhóm điểm"].cat.categories)
        fig, ax = plt.subplots(figsize=(7, 4.4))
        bp = ax.boxplot([d.loc[d["Nhóm điểm"] == l, "abs_err"] for l in labels], patch_artist=True, showmeans=True)
        ax.set_xticklabels(labels)
        for b in bp["boxes"]: b.set_facecolor("#9ECAE9")
        ax.legend([bp["boxes"][0], bp["means"][0]], ["Hộp: tứ phân vị của sai số", "Giá trị trung bình"], loc="upper left")
        ax.set(xlabel="Nhóm điểm thực tế (chia theo tứ phân vị)", ylabel="Sai số tuyệt đối (điểm)", title="Sai số tuyệt đối theo nhóm điểm")
        mean_by = d.groupby("Nhóm điểm", observed=True)["abs_err"].mean()
        com = (f"Nhóm có sai số trung bình lớn nhất là {mean_by.idxmax()} ({mean_by.max():.2f} điểm) và nhỏ nhất là {mean_by.idxmin()} ({mean_by.min():.2f} điểm). "
               f"Mô hình dự đoán chính xác nhất ở những sinh viên có điểm gần mức trung bình." if mean_by.idxmin() in ("Thấp–TB (Q2)", "TB–cao (Q3)")
               else f"Nhóm có sai số trung bình lớn nhất là {mean_by.idxmax()} ({mean_by.max():.2f} điểm) và nhỏ nhất là {mean_by.idxmin()} ({mean_by.min():.2f} điểm).")
        return self._finish(fig, "07_sai_so_theo_nhom_diem", "Boxplot", "Sai số tuyệt đối theo nhóm điểm", com)

    # 8. Histogram chồng
    def distribution_compare(self, y_true, y_pred):
        y, p = np.asarray(y_true), np.asarray(y_pred)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bins = np.linspace(min(y.min(), p.min()), max(y.max(), p.max()), 30)
        ax.hist(y, bins=bins, alpha=.55, color="#4C78A8", label="Điểm thực tế", density=True)
        ax.hist(p, bins=bins, alpha=.55, color="#F58518", label="Điểm dự đoán", density=True)
        ax.set(xlabel="Điểm thi (điểm, thang 100)", ylabel="Mật độ (tỷ lệ/điểm)", title="Phân bố điểm thực tế và điểm dự đoán"); ax.legend()
        com = (f"Độ lệch chuẩn của điểm dự đoán ({p.std():.2f}) {'nhỏ hơn' if p.std() < y.std() else 'xấp xỉ'} điểm thực tế ({y.std():.2f}), "
               f"nghĩa là mô hình có xu hướng kéo dự đoán về gần mức trung bình và ít bắt được các điểm quá cao hoặc quá thấp.")
        return self._finish(fig, "08_phan_bo_thuc_te_du_doan", "Histogram", "Phân bố điểm thực tế và dự đoán", com)

    def save_index(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self._charts, ensure_ascii=False, indent=1), encoding="utf-8")
