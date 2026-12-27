"""Làm sạch dữ liệu: chuẩn hóa chuỗi (regex), thiếu, trùng, bất thường, điền giá trị."""
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from config import RANGE_RULES, TARGET
from ml.exceptions import CleaningError


@dataclass
class CleaningReport:
    missing_table: pd.DataFrame = None
    dup_table: pd.DataFrame = None
    range_table: pd.DataFrame = None
    ws_table: pd.DataFrame = None
    iqr_table: pd.DataFrame = None
    impute_table: pd.DataFrame = None
    summary_table: pd.DataFrame = None
    n_dup: int = 0
    n_missing_raw: int = 0
    rows_with_missing: int = 0
    n_rows_raw: int = 0
    coerced: dict = field(default_factory=dict)

    def tables(self):
        return {"02_bang_thong_ke_du_lieu_thieu": self.missing_table, "03_ket_qua_kiem_tra_trung_lap": self.dup_table,
                "04a_bat_thuong_khoang_gia_tri": self.range_table, "04b_bat_thuong_khoang_trang": self.ws_table,
                "04c_ngoai_lai_IQR": self.iqr_table, "05_bang_xu_ly_du_lieu_thieu": self.impute_table,
                "06_tong_ket_truoc_sau_lam_sach": self.summary_table}


class DataCleaner:
    """Quy trình làm sạch theo đúng thứ tự: chuẩn hóa chuỗi -> thống kê thiếu -> loại trùng -> sửa bất thường -> IQR -> điền thiếu."""

    def __init__(self, target=TARGET, range_rules=None):
        self.target = target
        self.range_rules = dict(range_rules or RANGE_RULES)

    @staticmethod
    def normalize_text(value):
        """Gộp khoảng trắng liên tiếp và cắt hai đầu bằng biểu thức chính quy."""
        return re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else value

    def _coerce_numeric(self, df, report):
        """Cột lẽ ra là số nhưng bị đọc thành chuỗi: ép về số, giá trị không ép được thành thiếu."""
        for col in list(self.range_rules):
            if col in df.columns and not is_numeric_dtype(df[col]):
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    before = int(df[col].isna().sum())
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                    report.coerced[col] = int(df[col].isna().sum()) - before
                else:
                    report.coerced[col] = 0
        return df

    def run(self, df_raw: pd.DataFrame):
        if self.target not in df_raw.columns:
            raise CleaningError(f"Thiếu cột mục tiêu '{self.target}' trong dữ liệu.")
        rep = CleaningReport(n_rows_raw=len(df_raw))
        df = df_raw.copy()
        text_cols = [c for c in df.columns if not is_numeric_dtype(df[c])]

        # 1. Chuẩn hóa chuỗi bằng regex; ô chỉ chứa khoảng trắng coi như thiếu
        ws_rows = []
        for c in text_cols:
            before = df[c].copy()
            df[c] = df[c].map(self.normalize_text).replace(r"^$", np.nan, regex=True)
            changed = int(((before != df[c]) & before.notna() & df[c].notna()).sum())
            ws_rows.append({"Cột": c, "Số giá trị có khoảng trắng thừa": changed})
        rep.ws_table = pd.DataFrame(ws_rows, columns=["Cột", "Số giá trị có khoảng trắng thừa"])
        df = self._coerce_numeric(df, rep)
        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols]

        # 2. Thống kê dữ liệu thiếu
        miss = df.isna().sum()
        rep.n_missing_raw = int(miss.sum())
        rep.rows_with_missing = int(df.isna().any(axis=1).sum())
        rep.missing_table = (pd.DataFrame({"Tên cột": miss.index, "Số ô thiếu": miss.values,
                                           "Tỷ lệ thiếu (%)": (miss.values / len(df) * 100).round(2)})
                             .sort_values("Số ô thiếu", ascending=False).reset_index(drop=True))

        # 3. Dòng trùng
        rep.n_dup = int(df.duplicated().sum())
        df = df.drop_duplicates().reset_index(drop=True)
        rep.dup_table = pd.DataFrame({"Chỉ tiêu": ["Số dòng ban đầu", "Số dòng trùng lặp", "Số dòng sau khi loại trùng"],
                                      "Giá trị": [len(df_raw), rep.n_dup, len(df)]})

        # 4a. Khoảng giá trị hợp lý
        rows = []
        for c, (lo, hi, how) in self.range_rules.items():
            if c not in df.columns:
                continue
            s = df[c]
            bad = pd.Series(False, index=s.index)
            if lo is not None: bad |= s < lo
            if hi is not None: bad |= s > hi
            n_bad = int(bad.sum())
            rule = f"{'' if lo is None else lo} ≤ {c} ≤ {'' if hi is None else hi}".replace("  ", " ")
            action = ("Kéo về giới hạn hợp lệ" if how == "clip" else "Đặt thiếu, điền ở bước sau") if n_bad else "Không cần xử lý"
            rows.append({"Cột": c, "Quy tắc hợp lý": rule, "Số giá trị vi phạm": n_bad,
                         "Giá trị vi phạm": ", ".join(map(str, sorted(s[bad].unique())[:5])) if n_bad else "–", "Cách xử lý": action})
            if n_bad:
                if how == "clip": df[c] = s.clip(lower=lo, upper=hi)
                else: df.loc[bad, c] = np.nan
        rep.range_table = pd.DataFrame(rows)

        # 4c. Ngoại lai IQR (vector hóa bằng quantile cả bảng)
        q = df[num_cols].quantile([.25, .75])
        iqr = q.loc[.75] - q.loc[.25]
        lo_b, hi_b = q.loc[.25] - 1.5 * iqr, q.loc[.75] + 1.5 * iqr
        n_out = ((df[num_cols] < lo_b) | (df[num_cols] > hi_b)).sum()
        rep.iqr_table = pd.DataFrame({"Cột": num_cols, "Q1": q.loc[.25].round(2).values, "Q3": q.loc[.75].round(2).values,
                                      "Cận dưới": lo_b.round(2).values, "Cận trên": hi_b.round(2).values,
                                      "Min": df[num_cols].min().values, "Max": df[num_cols].max().values,
                                      "Số ngoại lai": n_out.values, "Tỷ lệ (%)": (n_out / df[num_cols].count() * 100).round(2).values})

        # 5. Điền thiếu: số -> trung vị, phân loại -> mode
        rows = []
        for c in df.columns[df.isna().any()]:
            n = int(df[c].isna().sum())
            val, method = (df[c].median(), "Trung vị") if c in num_cols else (df[c].mode().iloc[0], "Yếu vị (mode)")
            df[c] = df[c].fillna(val)
            rows.append({"Cột": c, "Loại biến": "Số" if c in num_cols else "Phân loại", "Số ô được điền": n,
                         "Phương pháp": method, "Giá trị điền": val})
        rep.impute_table = pd.DataFrame(rows, columns=["Cột", "Loại biến", "Số ô được điền", "Phương pháp", "Giá trị điền"])
        if df.isna().sum().sum():
            raise CleaningError("Sau khi điền vẫn còn ô thiếu, kiểm tra lại dữ liệu.")
        rep.summary_table = pd.DataFrame({
            "Chỉ tiêu": ["Số dòng", "Số cột", "Tổng số ô thiếu", "Số dòng trùng lặp"],
            "Trước xử lý": [len(df_raw), df_raw.shape[1], rep.n_missing_raw, rep.n_dup],
            "Sau xử lý": [len(df), df.shape[1], 0, int(df.duplicated().sum())]})
        return df, rep
