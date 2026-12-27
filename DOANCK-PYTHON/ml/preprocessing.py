"""Kiểm tra dữ liệu đầu vào, mã hóa + chuẩn hóa, chia train/test."""
import logging
import re
from collections import namedtuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import HABITS, NOMINAL, ORDINAL, RANDOM_STATE, TARGET
from .exceptions import SchemaError

log = logging.getLogger("ml.preprocessing")
Split = namedtuple("Split", "X_train X_test y_train y_test")


class SchemaValidator:
    """Kiểm tra cấu trúc dữ liệu sạch (từ bạn Trang) trước khi đưa vào mô hình.

    Không làm sạch lại dữ liệu (đó là phần của EDA); chỉ chuẩn hóa định dạng chuỗi
    bằng biểu thức chính quy rồi báo lỗi rõ ràng nếu dữ liệu chưa đạt.
    """

    def __init__(self, target=TARGET):
        self.target = target
        self.columns_checked = 0

    @property
    def required_columns(self):
        return set(ORDINAL) | set(NOMINAL) | set(HABITS) | {"Previous_Scores", self.target}

    @property
    def categorical_columns(self):
        return set(ORDINAL) | set(NOMINAL)

    @staticmethod
    def normalize_name(name):
        """' Hours  Studied ' -> 'Hours_Studied' (regex)."""
        return re.sub(r"\s+", "_", str(name).strip())

    @staticmethod
    def normalize_text(value):
        """Gộp nhiều khoảng trắng và cắt hai đầu (regex)."""
        return re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else value

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.rename(columns=self.normalize_name).copy()
        missing = self.required_columns - set(out.columns)
        if missing:
            raise SchemaError("Thiếu cột bắt buộc.", [f"Thiếu cột: {c}" for c in sorted(missing)])

        problems = []
        for col in out.columns:                       # chuẩn hóa chuỗi
            if col in self.categorical_columns:
                out[col] = out[col].map(self.normalize_text)
        for col in [c for c in out.columns if c not in self.categorical_columns]:   # ép kiểu số
            try:
                converted = pd.to_numeric(out[col])
            except (ValueError, TypeError) as exc:
                problems.append(f"{col}: không ép được sang số ({exc})")
            else:
                out[col] = converted
            finally:
                self.columns_checked += 1

        n_na = int(out[sorted(self.required_columns)].isna().sum().sum())
        if n_na:
            problems.append(f"Còn {n_na} ô thiếu: hãy dùng file dữ liệu đã làm sạch của bạn Trang.")
        for col, allowed in ORDINAL.items():
            unknown = set(out[col].dropna().unique()) - set(allowed)
            if unknown:
                problems.append(f"{col}: giá trị lạ {sorted(unknown)}, chỉ nhận {allowed}")
        if not problems and not out[self.target].between(0, 100).all():
            problems.append(f"{self.target} có giá trị ngoài khoảng 0–100.")
        if problems:
            raise SchemaError("Dữ liệu đầu vào chưa hợp lệ.", problems)
        return out


class FeatureBuilder:
    """Dựng bộ tiền xử lý: chuẩn hóa biến số, mã hóa thứ tự và One-Hot cho biến phân loại."""

    def __init__(self, columns):
        self.columns = list(columns)

    @property
    def ordinal_columns(self):
        return [c for c in self.columns if c in ORDINAL]

    @property
    def nominal_columns(self):
        return [c for c in self.columns if c in NOMINAL]

    @property
    def numeric_columns(self):
        used = set(self.ordinal_columns) | set(self.nominal_columns)
        return [c for c in self.columns if c not in used]

    def build(self) -> ColumnTransformer:
        return ColumnTransformer([
            ("num", StandardScaler(), self.numeric_columns),
            ("ord", OrdinalEncoder(categories=[ORDINAL[c] for c in self.ordinal_columns]), self.ordinal_columns),
            ("nom", OneHotEncoder(drop="if_binary", handle_unknown="error", sparse_output=False), self.nominal_columns),
        ])

    def plan_table(self) -> pd.DataFrame:
        rows = [(c, "Biến số", "Chuẩn hóa StandardScaler (trung bình 0, độ lệch chuẩn 1)") for c in self.numeric_columns]
        rows += [(c, "Phân loại có thứ tự", "OrdinalEncoder: " + " < ".join(ORDINAL[c]) + " → 0, 1, 2") for c in self.ordinal_columns]
        rows += [(c, "Phân loại không thứ tự / nhị phân", "OneHotEncoder (bỏ một cột nếu nhị phân)") for c in self.nominal_columns]
        return pd.DataFrame(rows, columns=["Cột", "Loại biến", "Cách xử lý"])


class DataSplitter:
    """Chia dữ liệu 80% huấn luyện / 20% kiểm tra, cố định random_state để tái lập."""

    def __init__(self, test_size=0.2, random_state=RANDOM_STATE, target=TARGET):
        self.test_size, self.random_state, self.target = test_size, random_state, target

    @property
    def train_fraction(self):
        return 1 - self.test_size

    def split(self, df: pd.DataFrame) -> Split:
        X, y = df.drop(columns=self.target), df[self.target]
        return Split(*train_test_split(X, y, test_size=self.test_size, random_state=self.random_state))
