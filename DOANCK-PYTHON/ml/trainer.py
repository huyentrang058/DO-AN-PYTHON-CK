"""Huấn luyện, đánh giá (NumPy vector hóa) và lưu/nạp mô hình."""
import logging
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline

from config import MODEL_PATH, MODEL_PKL_PATH, RANDOM_STATE, group_of
from .exceptions import ModelIOError, ModelNotTrainedError
from .preprocessing import FeatureBuilder

log = logging.getLogger("ml.trainer")

DEFAULT_PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=RANDOM_STATE)
TUNING_GRID = {"model__max_depth": [2, 3, 4], "model__learning_rate": [0.05, 0.1], "model__n_estimators": [200, 400]}


class ModelTrainer:
    """Dựng Pipeline (tiền xử lý + Gradient Boosting), huấn luyện, tinh chỉnh và kiểm định chéo."""

    def __init__(self, params=None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.pipeline_ = None
        self.best_params_ = None
        self.cv_scores_ = None

    @property
    def is_fitted(self):
        return self.pipeline_ is not None

    @property
    def pipeline(self) -> Pipeline:
        if not self.is_fitted:
            raise ModelNotTrainedError("Mô hình chưa được huấn luyện: hãy gọi fit() trước.")
        return self.pipeline_

    def build_pipeline(self, columns) -> Pipeline:
        return Pipeline([("pre", FeatureBuilder(columns).build()),
                         ("model", GradientBoostingRegressor(**self.params))])

    def tune(self, X, y, cv=3):
        """Tinh chỉnh siêu tham số của CHÍNH mô hình này bằng GridSearchCV (không so sánh mô hình khác)."""
        search = GridSearchCV(self.build_pipeline(X.columns), TUNING_GRID, cv=cv, scoring="r2", n_jobs=1)
        search.fit(X, y)
        self.best_params_ = {k.split("__", 1)[1]: v for k, v in search.best_params_.items()}
        self.params.update(self.best_params_)
        log.info("Siêu tham số tốt nhất: %s", self.best_params_)
        return self.best_params_

    def fit(self, X, y):
        self.pipeline_ = self.build_pipeline(X.columns).fit(X, y)
        return self

    def cross_validate(self, X, y, cv=5):
        folds = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
        self.cv_scores_ = cross_val_score(self.build_pipeline(X.columns), X, y, cv=folds, scoring="r2")
        return self.cv_scores_

    def predict(self, X):
        return self.pipeline.predict(X)


class ModelEvaluator:
    """Tính MAE, RMSE, R² bằng NumPy và các bảng phân tích sai số."""

    @staticmethod
    def metrics(y_true, y_pred) -> dict:
        y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
        err = y_pred - y_true
        ss_res, ss_tot = np.sum(err ** 2), np.sum((y_true - y_true.mean()) ** 2)
        return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))), "R2": float(1 - ss_res / ss_tot)}

    def evaluate(self, model, X, y) -> dict:
        return self.metrics(y, model.predict(X))

    @staticmethod
    def summary_table(train_metrics, test_metrics) -> pd.DataFrame:
        return pd.DataFrame({"Tập dữ liệu": ["Huấn luyện (80%)", "Kiểm tra (20%)"],
                             "MAE": [train_metrics["MAE"], test_metrics["MAE"]],
                             "RMSE": [train_metrics["RMSE"], test_metrics["RMSE"]],
                             "R²": [train_metrics["R2"], test_metrics["R2"]]}).round(3)

    @staticmethod
    def error_by_quartile(y_true, y_pred) -> pd.DataFrame:
        df = pd.DataFrame({"y": np.asarray(y_true), "abs_err": np.abs(np.asarray(y_pred) - np.asarray(y_true))})
        df["Nhóm điểm"] = pd.qcut(df["y"], 4, labels=["Thấp nhất (Q1)", "Thấp–TB (Q2)", "TB–cao (Q3)", "Cao nhất (Q4)"])
        return df

    @staticmethod
    def importance_table(model, X, y, n_repeats=5) -> pd.DataFrame:
        imp = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=RANDOM_STATE, scoring="r2")
        out = pd.DataFrame({"Biến": X.columns, "Giảm R² khi xáo trộn": imp.importances_mean, "Độ lệch chuẩn": imp.importances_std})
        out["Nhóm"] = [group_of(c) for c in out["Biến"]]
        return out.sort_values("Giảm R² khi xáo trộn", ascending=False).reset_index(drop=True).round(4)


class ModelStore:
    """Lưu và nạp mô hình ở hai định dạng .joblib và .pkl."""

    def __init__(self, joblib_path=MODEL_PATH, pkl_path=MODEL_PKL_PATH):
        self.joblib_path, self.pkl_path = Path(joblib_path), Path(pkl_path)
        self.save_count = 0

    @property
    def paths(self):
        return [self.joblib_path, self.pkl_path]

    def save(self, pipeline):
        try:
            self.joblib_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, self.joblib_path)
            with open(self.pkl_path, "wb") as fh:
                pickle.dump(pipeline, fh)
        except (OSError, pickle.PicklingError) as exc:
            raise ModelIOError(f"Không lưu được mô hình: {exc}", self.joblib_path) from exc
        else:
            log.info("Đã lưu mô hình: %s", [p.name for p in self.paths])
            return self.paths
        finally:
            self.save_count += 1

    def load(self, path=None):
        path = Path(path or self.joblib_path)
        try:
            if path.suffix == ".pkl":
                with open(path, "rb") as fh:
                    model = pickle.load(fh)
            else:
                model = joblib.load(path)
        except FileNotFoundError as exc:
            raise ModelIOError(f"Không tìm thấy file mô hình: {path}", path) from exc
        except (EOFError, pickle.UnpicklingError, ValueError, AttributeError, ImportError) as exc:
            raise ModelIOError(f"File mô hình hỏng hoặc khác phiên bản thư viện: {exc}", path) from exc
        else:
            return model
        finally:
            log.debug("Đã thử nạp %s", path)

    def verify_roundtrip(self, pipeline, X_sample) -> bool:
        """Nạp lại cả hai file và kiểm tra dự đoán trùng với mô hình gốc."""
        ref = pipeline.predict(X_sample)
        return all(np.allclose(self.load(p).predict(X_sample), ref) for p in self.paths)
