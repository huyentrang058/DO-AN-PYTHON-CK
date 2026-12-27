"""Hệ thống lớp ngoại lệ tự định nghĩa (kế thừa từ một lớp gốc chung)."""


class MLProjectError(Exception):
    """Lớp ngoại lệ gốc của toàn bộ phần Machine Learning."""


class DataLoadError(MLProjectError):
    """Không đọc được file dữ liệu (không tồn tại, sai định dạng, file rỗng...)."""

    def __init__(self, message, path=None):
        super().__init__(message)
        self.path = path


class SchemaError(MLProjectError):
    """Dữ liệu không đúng cấu trúc mong đợi (thiếu cột, giá trị lạ, còn ô thiếu...)."""

    def __init__(self, message, problems=None):
        super().__init__(message)
        self.problems = list(problems or [])

    def __str__(self):
        base = super().__str__()
        return base + ("\n  - " + "\n  - ".join(self.problems) if self.problems else "")


class ModelNotTrainedError(MLProjectError):
    """Dùng mô hình (dự đoán, đánh giá, lưu) khi chưa huấn luyện."""


class ModelIOError(MLProjectError):
    """Lỗi khi lưu hoặc nạp file mô hình."""

    def __init__(self, message, path=None):
        super().__init__(message)
        self.path = path


class OutputWriteError(MLProjectError):
    """Lỗi khi ghi file kết quả (bảng, JSON, Excel...)."""


class CleaningError(MLProjectError):
    """Lỗi trong quá trình làm sạch dữ liệu (không ép được kiểu, thiếu cột mục tiêu...)."""


class ProfileError(MLProjectError, ValueError):
    """Hồ sơ sinh viên không hợp lệ hoặc cố tình đổi thuộc tính bất biến (cũng là ValueError)."""


class PredictionError(MLProjectError):
    """Mô hình không dự đoán được cho hồ sơ đưa vào."""
