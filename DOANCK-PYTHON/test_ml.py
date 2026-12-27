"""Kiểm thử đơn vị cho gói ml.  Chạy:  python -m unittest test_ml -v"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import HABITS, NOMINAL, ORDINAL, TARGET
from ml import (DataLoadError, DataReader, DataSplitter, FeatureBuilder, MLProjectError, ModelEvaluator,
                ModelIOError, ModelNotTrainedError, ModelStore, ModelTrainer, OutputWriteError, ResultWriter,
                SchemaError, SchemaValidator)


def make_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.choice(v, n) for c, v in ORDINAL.items()}
    d.update({"Extracurricular_Activities": rng.choice(["Yes", "No"], n), "Internet_Access": rng.choice(["Yes", "No"], n),
              "Learning_Disabilities": rng.choice(["Yes", "No"], n), "School_Type": rng.choice(["Public", "Private"], n),
              "Gender": rng.choice(["Male", "Female"], n)})
    d.update({"Hours_Studied": rng.integers(1, 40, n), "Attendance": rng.integers(60, 101, n), "Sleep_Hours": rng.integers(4, 11, n),
              "Tutoring_Sessions": rng.integers(0, 6, n), "Physical_Activity": rng.integers(0, 7, n), "Previous_Scores": rng.integers(50, 101, n)})
    df = pd.DataFrame(d)
    df[TARGET] = (45 + .3 * df.Hours_Studied + .2 * df.Attendance + rng.normal(0, 2, n)).round().clip(0, 100).astype(int)
    return df


class TestExceptions(unittest.TestCase):
    def test_hierarchy(self):
        for exc in (DataLoadError, SchemaError, ModelNotTrainedError, ModelIOError, OutputWriteError):
            self.assertTrue(issubclass(exc, MLProjectError))

    def test_schema_error_lists_problems(self):
        self.assertIn("abc", str(SchemaError("Lỗi", ["abc"])))


class TestDataReaderWriter(unittest.TestCase):
    def test_missing_file(self):
        with self.assertRaises(DataLoadError):
            DataReader().read("khong_ton_tai.csv")

    def test_unsupported_format(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.txt"; p.write_text("x")
            with self.assertRaises(DataLoadError):
                DataReader().read(p)

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.csv"; p.write_text("")
            with self.assertRaises(DataLoadError):
                DataReader().read(p)

    def test_roundtrip_three_formats(self):
        df = make_df(20)
        with tempfile.TemporaryDirectory() as t:
            w, r = ResultWriter(), DataReader()
            w.write_table(df, Path(t) / "x", formats=("csv", "xlsx", "json"))
            for ext in ("csv", "xlsx", "json"):
                self.assertEqual(len(r.read(Path(t) / f"x.{ext}")), 20)
            self.assertEqual(r.read_attempts, 3)

    def test_unsupported_write_format(self):
        with self.assertRaises(OutputWriteError):
            ResultWriter().write_table(make_df(5), "x", formats=("pdf",))

    def test_write_json_numpy(self):
        with tempfile.TemporaryDirectory() as t:
            ResultWriter().write_json({"a": np.float64(1.5), "b": np.int64(2)}, Path(t) / "m.json")
            self.assertEqual(json.loads((Path(t) / "m.json").read_text()), {"a": 1.5, "b": 2})


class TestValidator(unittest.TestCase):
    def test_ok_and_regex_normalization(self):
        df = make_df(30).rename(columns={"Hours_Studied": " Hours  Studied "})
        df["Gender"] = df["Gender"].map(lambda v: f"  {v}  ")
        out = SchemaValidator().validate(df)
        self.assertIn("Hours_Studied", out.columns)
        self.assertTrue(set(out["Gender"]) <= {"Male", "Female"})

    def test_missing_column(self):
        with self.assertRaises(SchemaError):
            SchemaValidator().validate(make_df(30).drop(columns=["Attendance"]))

    def test_bad_category(self):
        df = make_df(30); df.loc[0, "Family_Income"] = "Rich"
        with self.assertRaises(SchemaError) as cm:
            SchemaValidator().validate(df)
        self.assertTrue(any("Family_Income" in p for p in cm.exception.problems))

    def test_nan_rejected(self):
        df = make_df(30); df.loc[0, "Teacher_Quality"] = np.nan
        with self.assertRaises(SchemaError):
            SchemaValidator().validate(df)

    def test_non_numeric_rejected(self):
        df = make_df(30).astype({"Hours_Studied": object}); df.loc[0, "Hours_Studied"] = "abc"
        with self.assertRaises(SchemaError):
            SchemaValidator().validate(df)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = make_df(400)
        cls.split = DataSplitter().split(cls.df)
        cls.trainer = ModelTrainer({"n_estimators": 40}).fit(cls.split.X_train, cls.split.y_train)

    def test_split_80_20(self):
        s = self.split
        self.assertEqual(len(s.X_train), 320); self.assertEqual(len(s.X_test), 80)
        again = DataSplitter().split(self.df)
        pd.testing.assert_frame_equal(s.X_test, again.X_test)

    def test_feature_groups(self):
        fb = FeatureBuilder(self.split.X_train.columns)
        self.assertEqual(set(fb.ordinal_columns), set(ORDINAL))
        self.assertEqual(set(fb.nominal_columns), set(NOMINAL))
        self.assertNotIn(TARGET, fb.numeric_columns)
        self.assertTrue(set(HABITS) <= set(fb.numeric_columns))

    def test_standardization_on_train(self):
        pre = FeatureBuilder(self.split.X_train.columns).build().fit(self.split.X_train)
        Z = pd.DataFrame(pre.transform(self.split.X_train), columns=pre.get_feature_names_out())
        num = [c for c in Z.columns if c.startswith("num__")]
        self.assertTrue(np.allclose(Z[num].mean(), 0, atol=1e-8)); self.assertTrue(np.allclose(Z[num].std(ddof=0), 1, atol=1e-8))

    def test_ordinal_order(self):
        pre = FeatureBuilder(self.split.X_train.columns).build().fit(self.split.X_train)
        Z = pd.DataFrame(pre.transform(self.split.X_train), columns=pre.get_feature_names_out(), index=self.split.X_train.index)
        low = Z.loc[self.split.X_train["Family_Income"] == "Low", "ord__Family_Income"]
        high = Z.loc[self.split.X_train["Family_Income"] == "High", "ord__Family_Income"]
        self.assertTrue((low == 0).all() and (high == 2).all())

    def test_metrics_match_sklearn(self):
        y, p = self.split.y_test, self.trainer.predict(self.split.X_test)
        m = ModelEvaluator.metrics(y, p)
        self.assertAlmostEqual(m["MAE"], mean_absolute_error(y, p)); self.assertAlmostEqual(m["R2"], r2_score(y, p))
        self.assertAlmostEqual(m["RMSE"], mean_squared_error(y, p) ** .5)

    def test_not_trained(self):
        with self.assertRaises(ModelNotTrainedError):
            ModelTrainer().predict(self.split.X_test)

    def test_store_roundtrip_and_errors(self):
        with tempfile.TemporaryDirectory() as t:
            st = ModelStore(Path(t) / "m.joblib", Path(t) / "m.pkl")
            st.save(self.trainer.pipeline)
            self.assertTrue(st.verify_roundtrip(self.trainer.pipeline, self.split.X_test.head(20)))
            with self.assertRaises(ModelIOError):
                st.load(Path(t) / "none.joblib")
            (Path(t) / "bad.pkl").write_bytes(b"not a pickle")
            with self.assertRaises(ModelIOError):
                st.load(Path(t) / "bad.pkl")


if __name__ == "__main__":
    unittest.main()
