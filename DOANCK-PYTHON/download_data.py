"""Tải bộ dữ liệu Student Performance Factors từ Kaggle về StudentPerformanceFactors.csv.

Cách 1 (tự động): pip install kagglehub, đăng nhập Kaggle (https://github.com/Kaggle/kagglehub), rồi chạy file này.
Cách 2 (thủ công): vào trang dataset trên Kaggle, tìm "Student Performance Factors", bấm Download, giải nén,
                    chép StudentPerformanceFactors.csv vào thư mục dự án.
Cách 3: python make_sample_data.py để có dữ liệu mẫu chạy thử.
"""
import shutil
import sys
from pathlib import Path

from config import RAW_CSV

HANDLE = "lainguyn123/student-performance-factors"   # kiểm tra lại tên dataset trên trang Kaggle nếu tải lỗi


def main():
    if RAW_CSV.exists():
        print("Đã có", RAW_CSV.name); return 0
    try:
        import kagglehub
        folder = Path(kagglehub.dataset_download(HANDLE))
        src = next(folder.rglob("StudentPerformanceFactors.csv"))
    except ImportError:
        print("Chưa cài kagglehub (pip install kagglehub). Xem hướng dẫn trong file này."); return 1
    except (StopIteration, OSError, Exception) as exc:      # lỗi mạng/đăng nhập/sai tên dataset
        print(f"Không tải được tự động ({exc}). Hãy tải thủ công hoặc chạy make_sample_data.py."); return 1
    shutil.copy(src, RAW_CSV)
    print("Đã tải:", RAW_CSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())
