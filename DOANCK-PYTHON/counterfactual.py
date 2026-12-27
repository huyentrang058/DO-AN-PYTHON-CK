"""Lớp đối tượng sinh viên + thuật toán Tối ưu hóa phản thực có ràng buộc."""
from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np
import pandas as pd

from config import DEMOGRAPHIC, HABIT_CFG, HABITS, TARGET
from ml.exceptions import PredictionError, ProfileError


class DataSchema:
    """Miền giá trị hợp lệ của từng đặc trưng (rút ra từ dữ liệu huấn luyện)."""

    def __init__(self, num_ranges, cat_values):
        self.num_ranges = num_ranges      # {cột: (min, max)}
        self.cat_values = cat_values      # {cột: [các giá trị]}

    @classmethod
    def from_dataframe(cls, df):
        num = {c: (df[c].min(), df[c].max()) for c in df.select_dtypes("number").columns}
        cat = {c: sorted(df[c].unique()) for c in df.columns if c not in num}
        return cls(num, cat)


class StudentProfile:
    """Hồ sơ một sinh viên, tách rõ nhóm thói quen (sửa được) và nhóm hoàn cảnh (bất biến)."""

    def __init__(self, values: dict):
        self.values = dict(values)

    @property
    def habits(self):
        return {k: self.values[k] for k in HABITS}

    @property
    def demographics(self):
        return {k: self.values[k] for k in DEMOGRAPHIC}

    @property
    def others(self):
        return {k: v for k, v in self.values.items() if k not in HABITS and k not in DEMOGRAPHIC}

    def to_frame(self):
        return pd.DataFrame([self.values])

    def with_changes(self, changes: dict):
        """Trả về hồ sơ mới sau khi đổi thói quen. Cố tình đổi hoàn cảnh sẽ báo lỗi."""
        illegal = [k for k in changes if k not in HABITS]
        if illegal:
            raise ProfileError(f"Không được thay đổi các thuộc tính bất biến: {illegal}")
        new = dict(self.values)
        new.update(changes)
        return StudentProfile(new)

    def validate(self, schema: DataSchema):
        for col, (lo, hi) in schema.num_ranges.items():
            if col == TARGET:
                continue
            if col not in self.values:
                raise ProfileError(f"Thiếu thuộc tính: {col}")
            v = self.values[col]
            if not np.isfinite(v) or v < lo or v > hi:
                raise ProfileError(f"{col}={v} nằm ngoài miền dữ liệu [{lo}, {hi}]")
        for col, allowed in schema.cat_values.items():
            if col not in self.values:
                raise ProfileError(f"Thiếu thuộc tính: {col}")
            if self.values[col] not in allowed:
                raise ProfileError(f"{col}='{self.values[col]}' không hợp lệ, chỉ nhận {allowed}")
        return True


@dataclass
class Plan:
    changes: dict          # {thói quen: (giá trị cũ, giá trị mới)}
    cost: float
    new_score: float

    @property
    def n_changes(self):
        return len(self.changes)

    def describe(self):
        parts = []
        for h, (old, new) in self.changes.items():
            cfg = HABIT_CFG[h]
            verb = "Tăng" if new > old else "Giảm"
            parts.append(f"{verb} {cfg['label'].lower()} từ {old:g} lên {new:g} {cfg['unit']}" if new > old
                         else f"{verb} {cfg['label'].lower()} từ {old:g} xuống {new:g} {cfg['unit']}")
        return "; ".join(parts)


@dataclass
class CFResult:
    current_score: float
    target: float
    status: str            # achieved | ok | partial | none
    message: str
    plans: list = field(default_factory=list)


class CounterfactualOptimizer:
    """Tìm tối đa top_k phương án điều chỉnh thói quen, công sức thấp nhất, để đạt điểm mục tiêu.

    Ràng buộc: (1) chỉ đổi nhóm thói quen, hoàn cảnh nhân khẩu học giữ nguyên;
    (2) mỗi phương án đổi tối đa `max_changes` thói quen; (3) giá trị mới nằm trong giới hạn khả thi
    (HABIT_CFG và miền dữ liệu); (4) mỗi thay đổi đều cần thiết (tính tối thiểu).
    """

    def __init__(self, model, data: pd.DataFrame, max_changes: int = 2):
        self.model = model
        self.features = [c for c in data.columns if c != TARGET]
        self.max_changes = max_changes
        self.bounds = {h: (data[h].min(), data[h].max()) for h in HABITS}
        self.sigma = {h: float(data[h].std()) or 1.0 for h in HABITS}
        self.schema = DataSchema.from_dataframe(data[self.features])

    # ---------- tiện ích ----------
    def predict(self, profile: StudentProfile) -> float:
        """Dự đoán điểm cho một hồ sơ; lỗi của mô hình được chuyển thành PredictionError."""
        self.n_predictions = getattr(self, "n_predictions", 0)
        try:
            score = float(self.model.predict(profile.to_frame()[self.features])[0])
        except (KeyError, ValueError) as exc:
            raise PredictionError(f"Mô hình không dự đoán được cho hồ sơ này: {exc}") from exc
        else:
            return score
        finally:
            self.n_predictions += 1

    def candidate_values(self, habit, current):
        cfg, (lo, hi) = HABIT_CFG[habit], self.bounds[habit]
        step = cfg["step"]
        if cfg["mode"] == "up":
            top = min(hi, current + cfg["max_delta"])
            vals = np.arange(current + step, top + 1e-9, step)
        else:
            # Giờ ngủ: chỉ tăng đến mức lành mạnh tối đa; nếu đang ngủ quá nhiều thì chỉ được kéo về mức tối đa.
            # Tuyệt đối không gợi ý ngủ ít đi để tăng điểm (kể cả khi mô hình cho kết quả đó).
            if current > cfg["hi"]:
                vals = np.array([cfg["hi"]])
            else:
                vals = np.arange(max(current, cfg["lo"] - step) + step, cfg["hi"] + 1e-9, step)
        return [v.item() if hasattr(v, "item") else v for v in vals]

    def cost(self, changes: dict) -> float:
        """Công sức = tổng (trọng số × |thay đổi| / độ lệch chuẩn của thói quen đó)."""
        return sum(HABIT_CFG[h]["weight"] * abs(new - old) / self.sigma[h] for h, (old, new) in changes.items())

    # ---------- thuật toán chính ----------
    def suggest(self, profile: StudentProfile, target: float, top_k: int = 3, margin: float = 0.0) -> CFResult:
        profile.validate(self.schema)
        base = profile.values
        current = self.predict(profile)
        thr = target + margin
        if current >= thr:
            return CFResult(current, target, "achieved",
                            "Điểm dự đoán hiện tại đã đạt mục tiêu, không cần thay đổi thêm.")

        rows, meta = [], []
        for k in range(1, self.max_changes + 1):
            for combo in combinations(HABITS, k):
                cands = [self.candidate_values(h, base[h]) for h in combo]
                if any(len(c) == 0 for c in cands):
                    continue
                for vals in product(*cands):
                    r = dict(base)
                    r.update(dict(zip(combo, vals)))
                    rows.append(r)
                    meta.append((combo, vals))
        if not rows:
            return CFResult(current, target, "none", "Không còn thói quen nào có thể điều chỉnh.")

        preds = self.model.predict(pd.DataFrame(rows)[self.features])
        single = {(c[0], v[0]): p for (c, v), p in zip(meta, preds) if len(c) == 1}

        best = {}   # tốt nhất cho mỗi tổ hợp thói quen
        for (combo, vals), p in zip(meta, preds):
            if p < thr:
                continue
            if len(combo) == 2 and any(single[(h, v)] >= thr for h, v in zip(combo, vals)):
                continue   # một trong hai thay đổi là thừa
            changes = {h: (base[h], v) for h, v in zip(combo, vals)}
            plan = Plan(changes, self.cost(changes), float(p))
            if combo not in best or (plan.cost, -plan.new_score) < (best[combo].cost, -best[combo].new_score):
                best[combo] = plan

        plans = sorted(best.values(), key=lambda p: (p.cost, p.n_changes, -p.new_score))[:top_k]
        if not plans:
            return CFResult(current, target, "none",
                            f"Với tối đa {self.max_changes} thói quen và giới hạn khả thi, không có phương án nào đạt {target:g} điểm. "
                            "Hãy thử hạ điểm mục tiêu.")
        status = "ok" if len(plans) == top_k else "partial"
        msg = "" if status == "ok" else f"Chỉ tìm được {len(plans)} phương án khả thi."
        return CFResult(current, target, status, msg, plans)
