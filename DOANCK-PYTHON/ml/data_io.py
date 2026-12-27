"""Đọc/ghi dữ liệu nhiều định dạng (CSV, Excel, JSON) với xử lý ngoại lệ try-except-else-finally."""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .exceptions import DataLoadError, OutputWriteError

log = logging.getLogger("ml.data_io")


class DataReader:
    """Đọc bảng dữ liệu từ CSV, Excel (.xlsx/.xls) hoặc JSON."""

    READERS = {".csv": pd.read_csv, ".xlsx": pd.read_excel, ".xls": pd.read_excel, ".json": pd.read_json}

    def __init__(self):
        self.read_attempts = 0
        self.last_rows = 0

    @property
    def supported_formats(self):
        return sorted(self.READERS)

    def read(self, path) -> pd.DataFrame:
        path = Path(path)
        try:
            reader = self.READERS.get(path.suffix.lower())
            if reader is None:
                raise DataLoadError(f"Định dạng '{path.suffix}' chưa được hỗ trợ. Dùng một trong {self.supported_formats}.", path)
            df = reader(path)
        except DataLoadError:
            raise
        except FileNotFoundError as exc:
            raise DataLoadError(f"Không tìm thấy file dữ liệu: {path}. Hãy chạy notebook EDA của bạn Trang trước.", path) from exc
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError, ImportError) as exc:
            raise DataLoadError(f"File {path.name} bị lỗi định dạng hoặc thiếu thư viện đọc: {exc}", path) from exc
        else:
            if df.empty:
                raise DataLoadError(f"File {path.name} không có dòng dữ liệu nào.", path)
            self.last_rows = len(df)
            log.info("Đã đọc %s dòng từ %s", len(df), path.name)
            return df
        finally:
            self.read_attempts += 1


def _to_builtin(obj):
    """Chuyển kiểu NumPy sang kiểu Python để ghi JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Không ghi được kiểu {type(obj).__name__}")


class ResultWriter:
    """Ghi kết quả (bảng, JSON) ra tệp; bảng có thể ghi đồng thời CSV và Excel."""

    def __init__(self):
        self.files_written = []

    def _guarded_write(self, path, action):
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            action(path)
        except (OSError, ValueError, TypeError, ImportError) as exc:
            raise OutputWriteError(f"Không ghi được {path}: {exc}") from exc
        else:
            self.files_written.append(path)
            log.info("Đã ghi %s", path)
        finally:
            pass  # chỗ giải phóng tài nguyên nếu mở file thủ công

    def write_table(self, df: pd.DataFrame, stem, formats=("csv",)):
        """Ghi bảng ra các định dạng cho trước. stem là đường dẫn không có đuôi file."""
        stem = Path(stem)
        writers = {"csv": lambda p: df.to_csv(p, index=False, encoding="utf-8-sig"),
                   "xlsx": lambda p: df.to_excel(p, index=False),
                   "json": lambda p: df.to_json(p, orient="records", force_ascii=False, indent=1)}
        for fmt in formats:
            if fmt not in writers:
                raise OutputWriteError(f"Định dạng ghi '{fmt}' chưa được hỗ trợ.")
            self._guarded_write(stem.with_suffix(f".{fmt}"), writers[fmt])

    def write_excel_sheets(self, sheets: dict, path):
        def action(p):
            with pd.ExcelWriter(p) as xw:
                for name, frame in sheets.items():
                    frame.to_excel(xw, sheet_name=str(name)[:31], index=False)
        self._guarded_write(path, action)

    def write_json(self, obj, path):
        def action(p):
            Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_to_builtin), encoding="utf-8")
        self._guarded_write(path, action)
