"""Chương trình chính của đồ án.

  python main.py data           # tải dữ liệu Kaggle (hoặc python make_sample_data.py để có dữ liệu mẫu)
  python main.py eda            # EDA + làm sạch dữ liệu (cần StudentPerformanceFactors.csv)
  python main.py train          # huấn luyện + đánh giá mô hình (thêm --tune để tinh chỉnh)
  python main.py diagrams       # vẽ sơ đồ kiến trúc, sơ đồ lớp
  python main.py test           # kiểm thử đơn vị (gói ml, eda) và kiểm thử thuật toán phản thực
  python main.py report         # tạo báo cáo Word tổng (15–25 trang)
  python main.py slides         # tạo slide thuyết trình (.pptx) và bộ câu hỏi vấn đáp (.docx)
  python main.py all            # chạy lần lượt eda -> train -> diagrams -> test -> report -> slides
  streamlit run app.py          # chạy ứng dụng web
"""
import argparse
import subprocess
import sys

from config import RAW_CSV


def run(*args):
    print("\n>>>", " ".join(args), flush=True)
    return subprocess.call([sys.executable, *args])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["data", "eda", "train", "diagrams", "test", "report", "slides", "all"])
    ap.add_argument("--data", default=str(RAW_CSV), help="đường dẫn dữ liệu gốc cho bước eda")
    ap.add_argument("--tune", action="store_true", help="tinh chỉnh siêu tham số ở bước train")
    a = ap.parse_args(argv)
    steps = ["eda", "train", "diagrams", "test", "report", "slides"] if a.step == "all" else [a.step]
    for s in steps:
        if s == "eda":
            from ml import MLProjectError
            from eda import EDAPipeline
            try:
                out = EDAPipeline().run(a.data)
                print(f"EDA xong: {out['df'].shape}, {len(out['charts'])} biểu đồ, báo cáo {out['docx']}")
            except MLProjectError as exc:
                print("LỖI:", exc, file=sys.stderr); return 1
        elif s == "train":
            code = run("train_model.py", *(["--tune"] if a.tune else []))
        elif s == "data":
            code = run("download_data.py")
        elif s == "slides":
            code = run("build_slides.py") or run("build_qa.py")
        elif s == "diagrams":
            code = run("make_diagrams.py")
        elif s == "test":
            code = run("-m", "unittest", "test_ml", "test_eda", "-v") or run("test_counterfactual.py")
        else:
            code = run("build_report.py")
        if s != "eda" and code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
