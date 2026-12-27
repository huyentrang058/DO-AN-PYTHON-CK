"""Điều phối toàn bộ quy trình EDA: đọc -> làm sạch -> phân tích -> biểu đồ -> báo cáo."""
import json
from pathlib import Path

from config import (CLEAN_STEM, EDA_CHARTS_JSON, EDA_COMMENTS_JSON, EDA_REPORT_DOCX, RAW_COPY_STEM, TAB_DIR)
from ml.data_io import ResultWriter
from .analyzer import DataAnalyzer
from .cleaner import DataCleaner
from .data_loader import DatasetLoader
from .report import EDAReportBuilder
from .visualizer import EDAVisualizer


class EDAPipeline:
    def __init__(self):
        self.loader, self.cleaner, self.writer = DatasetLoader(), DataCleaner(), ResultWriter()

    def run(self, path, make_report=True):
        df_raw = self.loader.load(path, RAW_COPY_STEM)
        schema = self.loader.schema_table(df_raw)
        df, rep = self.cleaner.run(df_raw)
        self.writer.write_table(df, CLEAN_STEM, formats=("csv",))
        an = DataAnalyzer(df, schema)
        rank = an.factor_ranking()
        tables = {"schema": schema, "missing": rep.missing_table, "dup": rep.dup_table, "range": rep.range_table, "ws": rep.ws_table,
                  "iqr": rep.iqr_table, "impute": rep.impute_table, "summary": rep.summary_table,
                  "desc_num": an.describe_numeric(), "desc_cat": an.describe_categorical(), "rank": rank, "group": an.group_comparison()}
        names = {"schema": "01_bang_mo_ta_cot", "desc_num": "07a_thong_ke_mo_ta_bien_so", "desc_cat": "07b_thong_ke_mo_ta_bien_phan_loai",
                 "rank": "09_xep_hang_yeu_to_anh_huong", "group": "10_so_sanh_nhom_bien"}
        for n, tab in rep.tables().items(): self.writer.write_table(tab, TAB_DIR / n, formats=("csv",))
        for k, n in names.items(): self.writer.write_table(tables[k], TAB_DIR / n, formats=("csv",))
        self.writer.write_table(an.correlation().round(3).reset_index(), TAB_DIR / "08_ma_tran_tuong_quan", formats=("csv",))
        self.writer.write_excel_sheets({n[:28]: t for n, t in tables.items()}, TAB_DIR / "EDA_tables.xlsx")
        comments = an.build_comments(rep)
        self.writer.write_json(comments, EDA_COMMENTS_JSON)
        viz = EDAVisualizer(an, rank, rep); charts = viz.draw_all(); viz.save_index(EDA_CHARTS_JSON)
        out = None
        if make_report:
            num, cat = self.loader.split_columns(df_raw)
            out = EDAReportBuilder(df_raw.shape, df, tables, charts, comments, len(num), len(cat)).build(EDA_REPORT_DOCX)
        return {"df": df, "report": rep, "analyzer": an, "tables": tables, "charts": charts, "comments": comments, "docx": out}
