"""Tạo dữ liệu mẫu để chạy thử dự án mà không cần Kaggle.

  python make_sample_data.py            # nếu có StudentPerformanceFactors.csv: lấy ngẫu nhiên 500 dòng THẬT làm mẫu
                                        # nếu không: sinh dữ liệu MÔ PHỎNG cùng cấu trúc (chỉ để chạy thử, KHÔNG dùng làm kết quả báo cáo)
  python main.py eda --data data/sample/StudentPerformanceFactors_sample.csv
"""
import sys

import numpy as np
import pandas as pd

from config import BASE, RAW_CSV

OUT = BASE / "data" / "sample" / "StudentPerformanceFactors_sample.csv"


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    lv = lambda p: rng.choice(["Low", "Medium", "High"], n, p=p)
    df = pd.DataFrame({
        "Hours_Studied": np.clip(rng.normal(20, 6, n), 1, 44).round().astype(int), "Attendance": rng.integers(60, 101, n),
        "Parental_Involvement": lv([.3, .5, .2]), "Access_to_Resources": lv([.2, .6, .2]),
        "Extracurricular_Activities": rng.choice(["Yes", "No"], n, p=[.6, .4]), "Sleep_Hours": rng.integers(4, 11, n),
        "Previous_Scores": rng.integers(50, 101, n), "Motivation_Level": lv([.3, .5, .2]),
        "Internet_Access": rng.choice(["Yes", "No"], n, p=[.92, .08]), "Tutoring_Sessions": np.clip(rng.poisson(1.5, n), 0, 8),
        "Family_Income": lv([.3, .4, .3]), "Teacher_Quality": lv([.1, .6, .3]), "School_Type": rng.choice(["Public", "Private"], n, p=[.7, .3]),
        "Peer_Influence": rng.choice(["Positive", "Neutral", "Negative"], n), "Physical_Activity": rng.integers(0, 7, n),
        "Learning_Disabilities": rng.choice(["Yes", "No"], n, p=[.1, .9]),
        "Parental_Education_Level": rng.choice(["High School", "College", "Postgraduate"], n, p=[.5, .3, .2]),
        "Distance_from_Home": rng.choice(["Near", "Moderate", "Far"], n, p=[.6, .3, .1]), "Gender": rng.choice(["Male", "Female"], n)})
    df["Exam_Score"] = (45 + .29 * df.Hours_Studied + .2 * df.Attendance + .05 * df.Previous_Scores + .5 * df.Tutoring_Sessions
                        + df.Parental_Involvement.map({"Low": 0, "Medium": 1, "High": 2}) + rng.normal(0, 2, n)).round().astype(int)
    df.loc[3, "Exam_Score"] = 101
    for c, k in (("Teacher_Quality", 20), ("Parental_Education_Level", 25), ("Distance_from_Home", 15)):
        df.loc[rng.choice(n, k, replace=False), c] = np.nan
    return df


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if RAW_CSV.exists():
        df = pd.read_csv(RAW_CSV).sample(500, random_state=42)
        print(f"Đã lấy 500 dòng thật từ {RAW_CSV.name}")
    else:
        df = synthetic()
        print("CẢNH BÁO: không có dữ liệu Kaggle nên sinh dữ liệu MÔ PHỎNG (chỉ để chạy thử, không dùng làm kết quả báo cáo).")
    df.to_csv(OUT, index=False)
    print("Đã ghi:", OUT)


if __name__ == "__main__":
    sys.exit(main())
