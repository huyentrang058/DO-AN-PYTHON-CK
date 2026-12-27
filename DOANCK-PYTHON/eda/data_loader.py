"""Đọc dữ liệu gốc và mô tả cấu trúc các cột."""
from pathlib import Path

import pandas as pd

from config import COLUMN_INFO, TARGET
from ml.data_io import DataReader, ResultWriter


class DatasetLoader:
    """Đọc bộ dữ liệu (CSV/Excel/JSON), lưu bản gốc và lập bảng mô tả cột."""

    def __init__(self, reader: DataReader = None, writer: ResultWriter = None):
        self.reader = reader or DataReader()
        self.writer = writer or ResultWriter()

    def load(self, path, raw_copy_stem=None) -> pd.DataFrame:
        df = self.reader.read(path)
        if raw_copy_stem:
            self.writer.write_table(df, raw_copy_stem, formats=("csv",))
        return df

    @staticmethod
    def split_columns(df: pd.DataFrame):
        """Trả về (cột số, cột phân loại)."""
        num = df.select_dtypes(include="number").columns.tolist()
        return num, [c for c in df.columns if c not in num]

    def schema_table(self, df: pd.DataFrame) -> pd.DataFrame:
        num, _ = self.split_columns(df)
        rows = []
        for i, c in enumerate(df.columns, 1):
            s = df[c]
            rng = f"{s.min():g} – {s.max():g}" if c in num else ", ".join(map(str, sorted(s.dropna().unique())))
            desc, group = COLUMN_INFO.get(c, ("", "Khác"))
            rows.append({"STT": i, "Tên cột": c, "Ý nghĩa": desc, "Nhóm": group, "Kiểu dữ liệu": str(s.dtype),
                         "Loại biến": "Số" if c in num else "Phân loại", "Số giá trị khác nhau": s.nunique(),
                         "Khoảng giá trị / Các giá trị": rng})
        return pd.DataFrame(rows)
