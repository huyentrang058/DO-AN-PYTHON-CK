"""Chương trình chính của phần Machine Learning (Lê Ngọc Bảo Quyên).

Chạy:   python train_model.py                 # dùng data/clean/StudentPerformanceFactors_cleaned.csv
        python train_model.py --tune          # tinh chỉnh siêu tham số bằng GridSearchCV
        python train_model.py --data duong_dan.xlsx --no-report
"""
import argparse
import logging
import sys

import pandas as pd

from config import (DATA_CLEAN, FIG_DIR, METRICS_PATH, ML_CHARTS_JSON, ML_REPORT_DOCX, TAB_DIR, TARGET)
from ml import (DataReader, DataSplitter, FeatureBuilder, MLProjectError, MLVisualizer, ModelEvaluator,
                ModelStore, ModelTrainer, ResultWriter, SchemaValidator)
from ml.report import ModelReportBuilder

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Huấn luyện và đánh giá mô hình dự đoán điểm")
    ap.add_argument("--data", default=str(DATA_CLEAN), help="CSV/Excel/JSON dữ liệu đã làm sạch")
    ap.add_argument("--tune", action="store_true", help="tinh chỉnh siêu tham số (chậm hơn)")
    ap.add_argument("--no-report", action="store_true", help="không tạo báo cáo Word")
    args = ap.parse_args(argv)

    try:
        # 1-2. Đọc, kiểm tra, (mã hóa/chuẩn hóa được dựng trong Pipeline)
        df = SchemaValidator().validate(DataReader().read(args.data))
        # 4. Chia 80/20
        split = DataSplitter().split(df)
        print(f"Train {len(split.X_train)} | Test {len(split.X_test)} | Số đặc trưng {split.X_train.shape[1]}")
        # 5. Huấn luyện
        trainer = ModelTrainer()
        if args.tune:
            print("Tinh chỉnh siêu tham số:", trainer.tune(split.X_train, split.y_train))
        trainer.fit(split.X_train, split.y_train)
        cv = trainer.cross_validate(split.X_train, split.y_train)
        # 6. Đánh giá
        ev = ModelEvaluator()
        m_tr, m_te = ev.evaluate(trainer.pipeline, split.X_train, split.y_train), ev.evaluate(trainer.pipeline, split.X_test, split.y_test)
        summary = ev.summary_table(m_tr, m_te)
        print(summary.to_string(index=False)); print(f"CV 5-fold R² = {cv.mean():.3f} ± {cv.std():.3f}")
        # 7. Lưu mô hình + kiểm tra nạp lại
        store = ModelStore(); store.save(trainer.pipeline)
        assert store.verify_roundtrip(trainer.pipeline, split.X_test.head(50)), "Mô hình nạp lại cho kết quả khác!"
        # Bảng và JSON (nhiều định dạng)
        imp = ev.importance_table(trainer.pipeline, split.X_test, split.y_test)
        writer = ResultWriter()
        writer.write_table(summary, TAB_DIR / "ml_metrics", formats=("csv", "xlsx"))
        writer.write_table(imp, TAB_DIR / "ml_importance", formats=("csv",))
        plan = FeatureBuilder(split.X_train.columns).plan_table()
        writer.write_table(plan, TAB_DIR / "ml_encoding_plan", formats=("csv",))
        metrics = {"n_train": len(split.X_train), "n_test": len(split.X_test), "n_features": split.X_train.shape[1],
                   "params": trainer.params, "tuned": bool(args.tune), "best_params": trainer.best_params_,
                   "train": m_tr, "test": m_te, "cv_r2_mean": float(cv.mean()), "cv_r2_std": float(cv.std()),
                   "cv_r2_folds": [float(x) for x in cv]}
        writer.write_json(metrics, METRICS_PATH)
        # 8 biểu đồ + nhận xét
        pred = trainer.predict(split.X_test); viz = MLVisualizer()
        viz.pred_vs_actual(split.y_test, pred); viz.residual_hist(split.y_test, pred); viz.residual_vs_pred(split.y_test, pred)
        viz.importance_bar(imp); viz.cv_folds(cv)
        viz.learning_curve(trainer.build_pipeline(split.X_train.columns), split.X_train, split.y_train)
        viz.error_by_quartile(split.y_test, pred); viz.distribution_compare(split.y_test, pred)
        viz.save_index(ML_CHARTS_JSON)
        print(f"Đã vẽ {len(viz.charts)} biểu đồ trong {FIG_DIR}")
        if not args.no_report:
            diagram = FIG_DIR / "diagram_class_ml.png"
            out = ModelReportBuilder(metrics, plan, summary, imp, viz.charts, diagram).build(ML_REPORT_DOCX)
            print("Đã tạo báo cáo phần mô hình:", out)
    except MLProjectError as exc:
        print(f"\nLỖI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
