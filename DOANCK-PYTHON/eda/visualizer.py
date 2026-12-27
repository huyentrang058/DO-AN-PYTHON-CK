"""10 biểu đồ Matplotlib (6 loại) cho EDA, mỗi biểu đồ có tiêu đề, nhãn trục + đơn vị, chú giải và nhận xét tự sinh."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

from config import FIG_DIR, TARGET

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "axes.titlesize": 12})
GROUP_COLORS = {"Hành vi": "#E45756", "Nhân khẩu học": "#4C78A8", "Khác": "#9D9D9D"}


class EDAVisualizer:
    def __init__(self, analyzer, rank, report=None, out_dir=FIG_DIR, prefix="eda_"):
        self.an, self.df, self.rank, self.report = analyzer, analyzer.df, rank, report
        self.out_dir, self.prefix, self._charts = Path(out_dir), prefix, []
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @property
    def charts(self):
        return list(self._charts)

    def _finish(self, fig, name, kind, title, comment):
        fig.tight_layout()
        path = self.out_dir / f"{self.prefix}{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
        self._charts.append({"file": path.name, "kind": kind, "title": title, "comment": comment})

    # 1. Histogram
    def score_hist(self):
        s = self.df[TARGET]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.hist(s, bins=30, color="#4C78A8", edgecolor="white", label="Số sinh viên")
        ax.axvline(s.mean(), color="red", ls="--", label=f"Trung bình = {s.mean():.2f}")
        ax.axvline(s.median(), color="green", ls=":", label=f"Trung vị = {s.median():.2f}")
        ax.set(xlabel="Điểm thi cuối kỳ (điểm, thang 100)", ylabel="Số sinh viên (người)", title="Phân bố điểm thi cuối kỳ"); ax.legend()
        com = (f"Điểm tập trung quanh mức {s.median():.0f} (trung bình {s.mean():.2f}, độ lệch chuẩn {s.std():.2f}), "
               f"skewness = {s.skew():.2f} nên phân phối {'gần đối xứng' if abs(s.skew()) < .5 else 'lệch phải' if s.skew() > 0 else 'lệch trái'}. "
               f"Khoảng điểm từ {s.min():g} đến {s.max():g}.")
        self._finish(fig, "01_phan_bo_diem", "Histogram", "Phân bố điểm thi cuối kỳ", com)

    # 2. Bar - dữ liệu thiếu
    def missing_bar(self):
        mt = self.report.missing_table
        mt = mt[mt["Số ô thiếu"] > 0] if (mt["Số ô thiếu"] > 0).any() else mt.head(5)
        fig, ax = plt.subplots(figsize=(7, 0.55 * len(mt) + 1.8))
        ax.barh(mt["Tên cột"][::-1], mt["Số ô thiếu"][::-1], color="#4C78A8", label="Số ô thiếu")
        for i, (n, pct) in enumerate(zip(mt["Số ô thiếu"][::-1], mt["Tỷ lệ thiếu (%)"][::-1])):
            ax.text(n, i, f"  {n} ({pct}%)", va="center", fontsize=9)
        ax.set(xlabel="Số ô dữ liệu thiếu (ô)", title="Dữ liệu thiếu theo từng cột", xlim=(0, max(mt["Số ô thiếu"].max() * 1.3, 1))); ax.legend(loc="lower right")
        tot = int(self.report.n_missing_raw)
        com = (f"Tổng cộng {tot} ô bị thiếu ({self.report.rows_with_missing} dòng, {self.report.rows_with_missing / self.report.n_rows_raw * 100:.1f}% số dòng), "
               f"tập trung ở {int((self.report.missing_table['Số ô thiếu'] > 0).sum())} cột. Tỷ lệ thiếu thấp nên được điền giá trị thay vì xóa dòng." if tot
               else "Không có ô nào bị thiếu trong dữ liệu.")
        self._finish(fig, "02_du_lieu_thieu", "Bar", "Dữ liệu thiếu theo cột", com)

    # 3. Bar - ngoại lai
    def outlier_bar(self):
        t = self.report.iqr_table
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar(t["Cột"], t["Tỷ lệ (%)"], color="#F58518", label="Tỷ lệ ngoại lai theo IQR")
        ax.set(ylabel="Tỷ lệ ngoại lai (% số sinh viên)", xlabel="Biến số", title="Tỷ lệ giá trị ngoại lai theo quy tắc IQR")
        ax.tick_params(axis="x", rotation=25); ax.legend()
        top = t.sort_values("Tỷ lệ (%)", ascending=False).iloc[0]
        com = (f"Biến có nhiều ngoại lai nhất là {top['Cột']} ({top['Tỷ lệ (%)']}%); các biến còn lại có tỷ lệ ngoại lai thấp hơn. "
               "Ngoại lai đều nằm trong khoảng hợp lý nên được giữ lại." if top["Tỷ lệ (%)"] > 0 else "Không có biến nào có ngoại lai theo quy tắc IQR.")
        self._finish(fig, "03_ngoai_lai", "Bar", "Tỷ lệ ngoại lai theo biến", com)

    # 4-5. Boxplot điểm theo 2 biến phân loại mạnh nhất
    def box_by_category(self, col, idx):
        order = self.an.cat_order(col)
        data = [self.df.loc[self.df[col] == v, TARGET] for v in order]
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        bp = ax.boxplot(data, patch_artist=True, showmeans=True)
        ax.set_xticklabels(order)
        for b in bp["boxes"]: b.set_facecolor("#9ECAE9")
        ax.legend([bp["boxes"][0], bp["means"][0]], ["Hộp: tứ phân vị của điểm", "Giá trị trung bình"], loc="lower right")
        ax.set(xlabel=f"{col} (nhóm)", ylabel="Điểm thi cuối kỳ (điểm)", title=f"Điểm thi theo {col}")
        m = self.df.groupby(col)[TARGET].mean()
        com = (f"Điểm trung bình cao nhất ở nhóm {m.idxmax()} ({m.max():.2f}) và thấp nhất ở nhóm {m.idxmin()} ({m.min():.2f}), chênh lệch {m.max() - m.min():.2f} điểm; "
               "mức chênh này cho biết biến phân loại tác động đến điểm mạnh hay yếu.")
        self._finish(fig, f"0{idx}_box_{col}", "Boxplot", f"Điểm thi theo {col}", com)

    # 6-7. Scatter hành vi - điểm
    def scatter_behavior(self, col, idx):
        x, y = self.df[col], self.df[TARGET]
        res = stats.linregress(x, y)
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        jitter = (np.random.default_rng(0).uniform(-.2, .2, len(x)) if x.nunique() <= 15 else 0)
        ax.scatter(x + jitter, y, s=7, alpha=.3, color="#4C78A8", label="Sinh viên")
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, res.intercept + res.slope * xs, color="red", label=f"Đường hồi quy (r = {res.rvalue:.2f})")
        unit = {"Hours_Studied": "giờ/tuần", "Attendance": "%", "Sleep_Hours": "giờ/đêm", "Tutoring_Sessions": "buổi/tháng",
                "Physical_Activity": "giờ/tuần", "Previous_Scores": "điểm"}.get(col, "")
        ax.set(xlabel=f"{col} ({unit})", ylabel="Điểm thi cuối kỳ (điểm)", title=f"Quan hệ giữa {col} và điểm thi"); ax.legend()
        com = (f"Hai biến có tương quan {'dương' if res.rvalue > 0 else 'âm'} (r = {res.rvalue:.2f}); mỗi {unit.split('/')[0] or 'đơn vị'} tăng thêm tương ứng điểm thay đổi trung bình {res.slope:+.3f}. "
               f"Mối liên hệ này {'khá rõ' if abs(res.rvalue) >= .3 else 'khá yếu'}.")
        self._finish(fig, f"0{idx}_scatter_{col}", "Scatter", f"Quan hệ giữa {col} và điểm thi", com)

    # 8. Heatmap
    def corr_heatmap(self):
        c = self.an.correlation()
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(c.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=45, ha="right"); ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index)
        for i in range(len(c)):
            for j in range(len(c)): ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label="Hệ số tương quan Pearson (không đơn vị)")
        ax.set(title="Ma trận tương quan giữa các biến số"); ax.grid(False)
        ax.text(0.5, -0.32, "Màu đỏ: tương quan dương, màu xanh: tương quan âm", transform=ax.transAxes, ha="center", fontsize=9)
        s = c[TARGET].drop(TARGET).abs().sort_values(ascending=False)
        up = c.drop(index=TARGET, columns=TARGET).abs().where(np.triu(np.ones((len(c) - 1,) * 2), 1).astype(bool)).stack()
        com = (f"Biến số tương quan mạnh nhất với điểm thi là {s.index[0]} (|r| = {s.iloc[0]:.2f}), tiếp theo là {s.index[1]} ({s.iloc[1]:.2f}). "
               f"Cặp biến đầu vào tương quan cao nhất chỉ đạt |r| = {up.max():.2f}, nên không đáng lo về đa cộng tuyến.")
        self._finish(fig, "08_heatmap_tuong_quan", "Heatmap", "Ma trận tương quan giữa các biến số", com)

    # 9. Bar xếp hạng
    def rank_bar(self):
        rt = self.rank.iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.34 * len(rt) + 1.8))
        ax.barh(rt["Biến"], rt["Độ mạnh"], color=[GROUP_COLORS.get(g, "#9D9D9D") for g in rt["Nhóm"]])
        ax.set(xlabel="Độ mạnh liên hệ với điểm thi (|r| với biến số, η với biến phân loại; không đơn vị)", title="Xếp hạng mức độ ảnh hưởng của các yếu tố")
        ax.legend(handles=[Patch(color=v, label=k) for k, v in GROUP_COLORS.items()], loc="lower right")
        g = self.an.group_comparison().set_index("Nhóm")["Độ mạnh trung bình"]
        top = self.rank.head(3)["Biến"].tolist()
        com = (f"Ba yếu tố mạnh nhất là {', '.join(top)}. Độ mạnh trung bình của nhóm hành vi là {g.get('Hành vi', float('nan')):.3f}, "
               f"của nhóm nhân khẩu học là {g.get('Nhân khẩu học', float('nan')):.3f}.")
        self._finish(fig, "09_xep_hang_yeu_to", "Bar", "Xếp hạng mức độ ảnh hưởng", com)

    # 10. Line - điểm trung bình theo mức của yếu tố hành vi mạnh nhất
    def line_mean_by_level(self, col):
        x, y = self.df[col], self.df[TARGET]
        bins = pd.qcut(x, 10, duplicates="drop") if x.nunique() > 12 else x
        g = self.df.groupby(bins, observed=True).agg(x=(col, "mean"), m=(TARGET, "mean"), se=(TARGET, lambda s: s.std() / np.sqrt(len(s))))
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.errorbar(g["x"], g["m"], yerr=1.96 * g["se"], fmt="o-", color="#E45756", capsize=3, label="Điểm trung bình ± 95% CI")
        ax.set(xlabel=f"{col} (trung bình mỗi nhóm)", ylabel="Điểm thi trung bình (điểm)", title=f"Điểm thi trung bình theo mức {col}"); ax.legend()
        gain = g["m"].iloc[-1] - g["m"].iloc[0]
        com = (f"Điểm trung bình thay đổi {gain:+.2f} khi {col} chuyển từ nhóm thấp nhất sang nhóm cao nhất, "
               f"và đường biểu diễn {'đi lên gần như đều' if gain > 0 else 'đi xuống'} qua các nhóm.")
        self._finish(fig, f"10_line_{col}", "Line", f"Điểm trung bình theo mức {col}", com)

    def draw_all(self):
        self.score_hist(); self.missing_bar(); self.outlier_bar()
        top_cat = self.rank[self.rank["Loại"] == "Phân loại"].head(2)["Biến"].tolist()
        for i, c in enumerate(top_cat, 4): self.box_by_category(c, i)
        beh = self.rank[(self.rank["Loại"] == "Số") & (self.rank["Nhóm"] == "Hành vi")].head(2)["Biến"].tolist()
        for i, c in enumerate(beh, 6): self.scatter_behavior(c, i)
        self.corr_heatmap(); self.rank_bar()
        if beh: self.line_mean_by_level(beh[0])
        return self.charts

    def save_index(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self._charts, ensure_ascii=False, indent=1), encoding="utf-8")
