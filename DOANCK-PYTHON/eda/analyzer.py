"""Thống kê mô tả, tương quan và xếp hạng yếu tố ảnh hưởng đến điểm."""
import numpy as np
import pandas as pd
from scipy import stats

from config import COLUMN_INFO, TARGET

ORDER = {"Low": 0, "Medium": 1, "High": 2, "Near": 0, "Moderate": 1, "Far": 2, "High School": 0, "College": 1,
         "Postgraduate": 2, "Negative": 0, "Neutral": 1, "Positive": 2, "No": 0, "Yes": 1, "Male": 0, "Female": 1,
         "Public": 0, "Private": 1}


def fmt_list(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " và " + items[-1]


class DataAnalyzer:
    """Phân tích dữ liệu đã làm sạch."""

    def __init__(self, df: pd.DataFrame, schema_table: pd.DataFrame = None, target=TARGET):
        self.df, self.target, self.schema = df, target, schema_table
        self.rank_ = None

    # ---- nhóm cột (property)
    @property
    def numeric_columns(self):
        return self.df.select_dtypes(include="number").columns.tolist()

    @property
    def categorical_columns(self):
        return [c for c in self.df.columns if c not in self.numeric_columns]

    @property
    def feature_numeric(self):
        return [c for c in self.numeric_columns if c != self.target]

    @property
    def behavior_numeric(self):
        return [c for c in self.feature_numeric if COLUMN_INFO.get(c, ("", "Khác"))[1] == "Hành vi"]

    def cat_order(self, col):
        return sorted(self.df[col].unique(), key=lambda v: (ORDER.get(v, 99), str(v)))

    @staticmethod
    def group_of(col):
        return COLUMN_INFO.get(col, ("", "Khác"))[1]

    # ---- thống kê mô tả
    def describe_numeric(self):
        d = self.df[self.numeric_columns].describe().T
        d["skew"] = self.df[self.numeric_columns].skew()
        d = d.round(2).reset_index().rename(columns={"index": "Cột", "count": "Số lượng", "mean": "Trung bình", "std": "Độ lệch chuẩn",
                                                     "min": "Min", "25%": "Q1", "50%": "Trung vị", "75%": "Q3", "max": "Max", "skew": "Độ lệch (skew)"})
        d["Số lượng"] = d["Số lượng"].astype(int)
        return d

    def describe_categorical(self):
        rows = []
        for c in self.categorical_columns:
            vc = self.df[c].value_counts(normalize=True)
            rows.append({"Cột": c, "Phân bố các giá trị": "; ".join(f"{v}: {vc[v]*100:.1f}%" for v in self.cat_order(c))})
        return pd.DataFrame(rows)

    def correlation(self):
        return self.df[self.numeric_columns].corr()

    # ---- xếp hạng yếu tố ảnh hưởng
    @staticmethod
    def _strength(v):
        return "Rất yếu" if v < .1 else "Yếu" if v < .3 else "Trung bình" if v < .5 else "Mạnh"

    def factor_ranking(self):
        df, T = self.df, self.target
        rows = []
        pear = df[self.feature_numeric].corrwith(df[T])                             # Pearson, vector hóa
        spear = df[self.feature_numeric].rank().corrwith(df[T].rank())              # Spearman = Pearson trên hạng
        for c in self.feature_numeric:
            p = stats.pearsonr(df[c], df[T])[1]
            rows.append({"Biến": c, "Nhóm": self.group_of(c), "Loại": "Số", "Độ mạnh": abs(pear[c]),
                         "Chiều tác động": "Cùng chiều" if pear[c] > 0 else "Ngược chiều",
                         "Chi tiết": f"r = {pear[c]:.3f}; Spearman = {spear[c]:.3f}", "p-value": p})
        grand, sst = df[T].mean(), ((df[T] - df[T].mean()) ** 2).sum()
        for c in self.categorical_columns:
            g = df.groupby(c)[T].agg(["count", "mean"])
            eta = np.sqrt((g["count"] * (g["mean"] - grand) ** 2).sum() / sst)
            f, p = stats.f_oneway(*[x.values for _, x in df.groupby(c)[T]])
            rows.append({"Biến": c, "Nhóm": self.group_of(c), "Loại": "Phân loại", "Độ mạnh": eta, "Chiều tác động": "–",
                         "Chi tiết": f"η = {eta:.3f}; F = {f:.1f}; chênh lệch TB giữa các nhóm = {g['mean'].max() - g['mean'].min():.2f} điểm",
                         "p-value": p})
        rank = pd.DataFrame(rows).sort_values("Độ mạnh", ascending=False).reset_index(drop=True)
        rank.insert(0, "Hạng", rank.index + 1)
        rank["Mức liên hệ"] = rank["Độ mạnh"].map(self._strength)
        rank["Ý nghĩa thống kê (α=0,05)"] = np.where(rank["p-value"] < .05, "Có", "Không")
        rank["Độ mạnh"] = rank["Độ mạnh"].round(3)
        rank["p-value"] = rank["p-value"].map(lambda v: "< 0.001" if v < .001 else f"{v:.3f}")
        if self.schema is not None:       # NỐI BẢNG: ghép ý nghĩa của từng biến từ bảng mô tả cột
            rank = rank.merge(self.schema[["Tên cột", "Ý nghĩa"]], left_on="Biến", right_on="Tên cột", how="left").drop(columns="Tên cột")
        self.rank_ = rank
        return rank

    def group_comparison(self):
        rank = self.rank_ if self.rank_ is not None else self.factor_ranking()
        return (rank.groupby("Nhóm")["Độ mạnh"].agg(["count", "mean", "max"]).round(3)
                .rename(columns={"count": "Số biến", "mean": "Độ mạnh trung bình", "max": "Độ mạnh lớn nhất"}).reset_index())

    def slopes(self):
        d = {}
        for c in self.behavior_numeric + [x for x in ("Previous_Scores",) if x in self.feature_numeric]:
            d[c] = (stats.pearsonr(self.df[c], self.df[self.target])[0], stats.linregress(self.df[c], self.df[self.target]).slope)
        return d

    # ---- nhận xét tự động
    def build_comments(self, report) -> dict:
        df, T = self.df, self.target
        rank, grp, N = self.rank_, self.group_comparison(), {}
        s = df[T]; sk = s.skew()
        shape = ("gần đối xứng" if abs(sk) < .5 else
                 "lệch phải (đa số sinh viên có điểm ở mức thấp đến trung bình, ít sinh viên đạt điểm rất cao)" if sk > 0 else
                 "lệch trái (đa số sinh viên có điểm ở mức khá đến cao, một số ít có điểm thấp)")
        N["score"] = (f"Điểm thi cuối kỳ có trung bình {s.mean():.2f}, trung vị {s.median():.2f}, độ lệch chuẩn {s.std():.2f}, "
                      f"nằm trong khoảng {s.min():g} – {s.max():g}. Phân phối {shape} với hệ số skewness = {sk:.2f}.")
        mt = report.missing_table[report.missing_table["Số ô thiếu"] > 0]
        if len(mt):
            parts = [f"{r['Tên cột']} ({r['Số ô thiếu']} ô, {r['Tỷ lệ thiếu (%)']}%)" for _, r in mt.iterrows()]
            low = mt["Tỷ lệ thiếu (%)"].max() < 5
            N["missing"] = (f"Bộ dữ liệu có {report.n_missing_raw} ô bị thiếu, tập trung ở {len(mt)} cột: {fmt_list(parts)}. "
                            f"Có {report.rows_with_missing} dòng ({report.rows_with_missing / report.n_rows_raw * 100:.2f}%) chứa ít nhất một ô thiếu. "
                            + ("Tỷ lệ thiếu ở mọi cột đều dưới 5%, nên nhóm chọn điền giá trị thay vì xóa dòng để không làm mất thông tin của các sinh viên còn lại. "
                               if low else "Tỷ lệ thiếu ở một số cột khá đáng kể, nên việc điền giá trị được thực hiện cẩn thận và ghi lại để đối chiếu. ")
                            + "Biến số được điền bằng trung vị (ít bị ảnh hưởng bởi ngoại lai), biến phân loại được điền bằng giá trị xuất hiện nhiều nhất (mode).")
        else:
            N["missing"] = "Bộ dữ liệu không có ô nào bị thiếu."
        N["dup"] = (f"Phát hiện {report.n_dup} dòng trùng lặp hoàn toàn và đã loại bỏ, còn lại {len(df)} dòng." if report.n_dup
                    else "Không phát hiện dòng nào bị trùng lặp hoàn toàn nên giữ nguyên toàn bộ số dòng.")
        nb = report.range_table[report.range_table["Số giá trị vi phạm"] > 0]
        if len(nb):
            parts = [f"{r['Cột']} ({r['Số giá trị vi phạm']} giá trị, gồm {r['Giá trị vi phạm']})" for _, r in nb.iterrows()]
            N["range"] = (f"Kiểm tra theo khoảng giá trị hợp lý phát hiện bất thường ở: {fmt_list(parts)}. "
                          "Các giá trị vượt thang điểm 0–100 được kéo về giới hạn hợp lệ, các giá trị vô lý khác được đặt thiếu và điền theo quy tắc ở mục trên.")
        else:
            N["range"] = "Không có giá trị nào vi phạm khoảng hợp lý (điểm, tỷ lệ chuyên cần, số giờ ngủ, số giờ học…)."
        oc = report.iqr_table[report.iqr_table["Số ngoại lai"] > 0].sort_values("Số ngoại lai", ascending=False)
        if len(oc):
            parts = [f"{r['Cột']} ({r['Số ngoại lai']} giá trị, {r['Tỷ lệ (%)']}%)" for _, r in oc.iterrows()]
            N["iqr"] = (f"Theo quy tắc IQR, ngoại lai xuất hiện ở: {fmt_list(parts)}. Các giá trị này nằm trong khoảng hợp lý về mặt thực tế nên được giữ lại "
                        "vì đại diện cho những sinh viên có hành vi hoặc kết quả đặc biệt, và cần có mặt trong dữ liệu để mô hình học được cả các trường hợp cực đoan.")
        else:
            N["iqr"] = "Quy tắc IQR không phát hiện ngoại lai ở các biến số."
        top3 = rank.head(3)
        N["rank"] = "Ba yếu tố có liên hệ mạnh nhất với điểm thi là " + fmt_list([f"{r['Biến']} ({r['Nhóm'].lower()}, độ mạnh {r['Độ mạnh']:.2f})" for _, r in top3.iterrows()]) + "."
        g = grp.set_index("Nhóm")
        if {"Hành vi", "Nhân khẩu học"} <= set(g.index):
            hv, nk = g.loc["Hành vi", "Độ mạnh trung bình"], g.loc["Nhân khẩu học", "Độ mạnh trung bình"]
            N["group"] = (f"Độ mạnh trung bình của nhóm yếu tố hành vi là {hv:.3f}, {'mạnh hơn' if hv > nk else 'yếu hơn'} nhóm nhân khẩu học ({nk:.3f}). "
                          + ("Điều này cho thấy những yếu tố sinh viên có thể tự điều chỉnh có vai trò đáng kể, phù hợp với hướng gợi ý lộ trình cải thiện của đề tài."
                             if hv > nk else "Các yếu tố hoàn cảnh có liên hệ không kém, vì vậy thuật toán phản thực cần giữ cố định nhóm này và chỉ gợi ý điều chỉnh trên các thói quen có tác động rõ rệt."))
        beh = rank[rank["Nhóm"] == "Hành vi"]
        N["beh_top"] = (f"Trong nhóm hành vi, yếu tố có liên hệ mạnh nhất là {beh.iloc[0]['Biến']} (độ mạnh {beh.iloc[0]['Độ mạnh']:.2f}); "
                        f"yếu tố yếu nhất là {beh.iloc[-1]['Biến']} (độ mạnh {beh.iloc[-1]['Độ mạnh']:.2f}).") if len(beh) else ""
        N["slopes"] = [(f"{c}: r = {r:.2f}, gần như không có liên hệ tuyến tính với điểm thi (tăng 1 đơn vị chỉ thay đổi trung bình {b:+.3f} điểm)"
                        if abs(r) < .05 else
                        f"{c}: r = {r:.2f}, {'cùng chiều' if r > 0 else 'ngược chiều'}, tăng 1 đơn vị tương ứng thay đổi trung bình {b:+.3f} điểm")
                       for c, (r, b) in self.slopes().items()]
        N["cats"] = []
        for c in rank[rank["Loại"] == "Phân loại"].head(3)["Biến"]:
            m = df.groupby(c)[T].mean()
            N["cats"].append(f"{c}: " + " → ".join(f"{v} ({m[v]:.2f})" for v in self.cat_order(c)) + f"; chênh lệch lớn nhất {m.max() - m.min():.2f} điểm")
        corr = self.correlation().drop(index=T, columns=T).abs()
        upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
        N["multi"] = (f"Cặp biến đầu vào có tương quan cao nhất là {upper.idxmax()[0]} và {upper.idxmax()[1]} (|r| = {upper.max():.2f}). "
                      + ("Mức này thấp, không đáng lo ngại về hiện tượng đa cộng tuyến khi huấn luyện mô hình." if upper.max() < .7
                         else "Mức này cao, cần lưu ý đa cộng tuyến khi huấn luyện mô hình."))
        return N
