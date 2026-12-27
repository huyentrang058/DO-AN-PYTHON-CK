"""Kiểm thử đơn vị cho gói eda.  Chạy:  python -m unittest test_eda -v"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from eda import DataAnalyzer, DataCleaner, DatasetLoader, EDAVisualizer
from ml import CleaningError, DataLoadError
from test_ml import make_df


def dirty(n=400, seed=1):
    df = make_df(n, seed)
    df.loc[0, "Exam_Score"] = 101                                  # vượt thang
    df.loc[1, "Sleep_Hours"] = 30                                  # vô lý
    df.loc[2:6, "Teacher_Quality"] = np.nan                        # thiếu (phân loại)
    df.loc[7:9, "Hours_Studied"] = np.nan                          # thiếu (số)
    df.loc[10, "Gender"] = "  Male   "                             # khoảng trắng
    df.loc[11, "School_Type"] = "   "                              # ô trống chỉ có khoảng trắng
    return pd.concat([df, df.iloc[[20, 21]]], ignore_index=True)   # 2 dòng trùng


class TestLoader(unittest.TestCase):
    def test_missing_file(self):
        with self.assertRaises(DataLoadError):
            DatasetLoader().load("khong_co.csv")

    def test_schema_table(self):
        t = DatasetLoader().schema_table(make_df(50))
        self.assertEqual(len(t), 20)
        self.assertIn("Hành vi", set(t["Nhóm"]))

    def test_load_and_copy_raw(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "a.csv"; make_df(30).to_csv(src, index=False)
            df = DatasetLoader().load(src, Path(d) / "raw" / "copy")
            self.assertEqual(len(df), 30); self.assertTrue((Path(d) / "raw" / "copy.csv").exists())


class TestCleaner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = dirty()
        cls.df, cls.rep = DataCleaner().run(cls.raw)

    def test_no_missing_no_dup(self):
        self.assertEqual(int(self.df.isna().sum().sum()), 0)
        self.assertEqual(int(self.df.duplicated().sum()), 0)
        self.assertGreaterEqual(self.rep.n_dup, 2)

    def test_score_clipped(self):
        self.assertLessEqual(self.df["Exam_Score"].max(), 100)

    def test_nonsense_sleep_replaced(self):
        self.assertLessEqual(self.df["Sleep_Hours"].max(), 24)
        self.assertEqual(int(self.rep.range_table.set_index("Cột").loc["Sleep_Hours", "Số giá trị vi phạm"]), 1)

    def test_regex_whitespace(self):
        self.assertNotIn("  Male   ", set(self.df["Gender"]))
        self.assertEqual(DataCleaner.normalize_text("  a   b  "), "a b")

    def test_blank_counts_as_missing(self):
        t = self.rep.missing_table.set_index("Tên cột")
        self.assertGreaterEqual(int(t.loc["School_Type", "Số ô thiếu"]), 1)
        self.assertEqual(int(t.loc["Teacher_Quality", "Số ô thiếu"]), 5)

    def test_impute_uses_mode_and_median(self):
        imp = self.rep.impute_table.set_index("Cột")
        self.assertEqual(imp.loc["Teacher_Quality", "Phương pháp"], "Yếu vị (mode)")
        self.assertEqual(imp.loc["Hours_Studied", "Phương pháp"], "Trung vị")

    def test_no_target_raises(self):
        with self.assertRaises(CleaningError):
            DataCleaner().run(make_df(20).drop(columns=["Exam_Score"]))


class TestAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.rep = DataCleaner().run(dirty())
        cls.schema = DatasetLoader().schema_table(cls.df)
        cls.an = DataAnalyzer(cls.df, cls.schema)
        cls.rank = cls.an.factor_ranking()

    def test_rank_sorted_and_merged(self):
        self.assertTrue(self.rank["Độ mạnh"].is_monotonic_decreasing)
        self.assertIn("Ý nghĩa", self.rank.columns)          # kết quả của merge
        self.assertEqual(len(self.rank), 19)

    def test_pearson_matches_numpy(self):
        v = float(self.rank.loc[self.rank["Biến"] == "Hours_Studied", "Độ mạnh"].iloc[0])
        r = abs(np.corrcoef(self.df["Hours_Studied"], self.df["Exam_Score"])[0, 1])
        self.assertAlmostEqual(v, round(r, 3), places=3)

    def test_eta_between_0_1(self):
        e = self.rank.loc[self.rank["Loại"] == "Phân loại", "Độ mạnh"]
        self.assertTrue(((e >= 0) & (e <= 1)).all())

    def test_comments_and_groups(self):
        N = self.an.build_comments(self.rep)
        for k in ("score", "missing", "dup", "range", "iqr", "rank", "slopes", "cats"):
            self.assertIn(k, N)
        self.assertEqual(set(self.an.group_comparison()["Nhóm"]), {"Hành vi", "Nhân khẩu học", "Khác"})


class TestVisualizer(unittest.TestCase):
    def test_charts_have_comments_and_kinds(self):
        df, rep = DataCleaner().run(dirty())
        an = DataAnalyzer(df, DatasetLoader().schema_table(df)); rank = an.factor_ranking()
        with tempfile.TemporaryDirectory() as d:
            charts = EDAVisualizer(an, rank, rep, out_dir=d).draw_all()
            self.assertGreaterEqual(len(charts), 8)
            self.assertGreaterEqual(len({c["kind"] for c in charts}), 4)
            for c in charts:
                self.assertTrue(c["comment"].strip()); self.assertTrue((Path(d) / c["file"]).exists())


if __name__ == "__main__":
    unittest.main()
