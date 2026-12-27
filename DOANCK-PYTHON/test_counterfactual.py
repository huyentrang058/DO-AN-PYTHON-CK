"""Kiểm thử tính khả thi và hợp lý của thuật toán phản thực trên các hồ sơ sinh viên mẫu."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_CLEAN, DEMOGRAPHIC, HABIT_CFG, HABITS, MODEL_PATH, RANDOM_STATE, TAB_DIR, TARGET
from counterfactual import CounterfactualOptimizer, StudentProfile
from ml import ProfileError

TAB_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA_CLEAN)
model = joblib.load(MODEL_PATH)
opt = CounterfactualOptimizer(model, df)

# Chọn 6 hồ sơ mẫu từ TẬP KIỂM TRA (không dùng để huấn luyện), trải đều theo điểm dự đoán
_, X_te, _, _ = train_test_split(df.drop(columns=TARGET), df[TARGET], test_size=0.2, random_state=RANDOM_STATE)
pred_te = model.predict(X_te)
order = np.argsort(pred_te)
picks = [order[int(q * (len(order) - 1))] for q in (0.03, 0.15, 0.3, 0.5, 0.7, 0.85)]
profiles = [StudentProfile(X_te.iloc[i].to_dict()) for i in picks]


def check_plan(profile, plan, target, res):
    """Các tiêu chí khả thi của một phương án."""
    new = profile.with_changes({h: v[1] for h, v in plan.changes.items()})
    return {
        "Hoàn cảnh giữ nguyên": new.demographics == profile.demographics and new.others == profile.others,
        "≤ 2 thói quen": plan.n_changes <= opt.max_changes,
        "Trong giới hạn khả thi": all(
            (opt.bounds[h][0] <= n <= opt.bounds[h][1]) and
            ((n - o) <= HABIT_CFG[h]["max_delta"] if HABIT_CFG[h]["mode"] == "up" and n > o else True) and
            (HABIT_CFG[h]["lo"] <= n <= HABIT_CFG[h]["hi"] if HABIT_CFG[h]["mode"] == "range" else True)
            for h, (o, n) in plan.changes.items()),
        "Đạt điểm mục tiêu": abs(opt.predict(new) - plan.new_score) < 1e-6 and plan.new_score >= target - 1e-9,
    }


rows, all_ok, immut_ok, all_plans = [], True, True, []
for i, p in enumerate(profiles, 1):
    cur = opt.predict(p)
    target = float(min(100, np.ceil(cur + 3)))
    res = opt.suggest(p, target)
    for k, plan in enumerate(res.plans, 1):
        all_plans.append(plan)
        chk = check_plan(p, plan, target, res)
        all_ok &= all(chk.values()); immut_ok &= chk["Hoàn cảnh giữ nguyên"]
        rows.append({"Hồ sơ": f"HS{i}", "Điểm dự đoán hiện tại": round(cur, 2), "Điểm mục tiêu": target,
                     "Phương án": f"PA{k}", "Nội dung thay đổi": plan.describe(),
                     "Số thói quen đổi": plan.n_changes, "Công sức": round(plan.cost, 2),
                     "Điểm sau thay đổi": round(plan.new_score, 2),
                     "Khả thi": "Đạt" if all(chk.values()) else "Không đạt"})
    if not res.plans:
        rows.append({"Hồ sơ": f"HS{i}", "Điểm dự đoán hiện tại": round(cur, 2), "Điểm mục tiêu": target,
                     "Phương án": "–", "Nội dung thay đổi": res.message, "Số thói quen đổi": 0,
                     "Công sức": 0, "Điểm sau thay đổi": round(cur, 2), "Khả thi": "–"})
plans_df = pd.DataFrame(rows)
plans_df.to_csv(TAB_DIR / "test_profiles.csv", index=False, encoding="utf-8-sig")
n_plans = len(plans_df[plans_df["Phương án"] != "–"])

# ---------- Bảng ca kiểm thử ----------
cases = []
def add(code, desc, expect, actual, ok):
    cases.append({"Mã": code, "Nội dung kiểm thử": desc, "Kết quả mong đợi": expect,
                  "Kết quả thực tế": actual, "Đánh giá": "Đạt" if ok else "Không đạt"})

n_prof = plans_df["Hồ sơ"].nunique()
add("TC1", f"Chạy thuật toán trên {n_prof} hồ sơ mẫu (điểm mục tiêu = điểm dự đoán + 3)",
    "Mỗi hồ sơ trả về phương án, không phát sinh lỗi", f"{n_plans} phương án cho {n_prof} hồ sơ", n_plans > 0)
add("TC2", "Mọi phương án đạt điểm mục tiêu theo dự đoán của mô hình",
    "Điểm sau thay đổi ≥ điểm mục tiêu", "Tất cả đạt" if (plans_df[plans_df['Phương án'] != '–']['Điểm sau thay đổi'] >= plans_df[plans_df['Phương án'] != '–']['Điểm mục tiêu'] - 1e-9).all() else "Có phương án không đạt",
    (plans_df[plans_df['Phương án'] != '–']['Điểm sau thay đổi'] >= plans_df[plans_df['Phương án'] != '–']['Điểm mục tiêu'] - 1e-9).all())
add("TC3", "Thuộc tính nhân khẩu học và các yếu tố khác không bị thay đổi", "Giữ nguyên 100%",
    "Giữ nguyên" if immut_ok else "Có thay đổi", immut_ok)
add("TC4", "Số thói quen thay đổi mỗi phương án", "≤ 2",
    f"Tối đa {int(plans_df['Số thói quen đổi'].max())}", plans_df["Số thói quen đổi"].max() <= 2)
add("TC5", "Giá trị đề xuất nằm trong giới hạn khả thi (miền dữ liệu, mức tăng tối đa, khoảng giờ ngủ 6–9)",
    "Không vượt giới hạn", "Tất cả khả thi" if all_ok else "Có vi phạm", all_ok)
tops = plans_df[plans_df["Phương án"] != "–"].groupby("Hồ sơ")["Công sức"].apply(lambda s: list(s))
sorted_ok = all(v == sorted(v) for v in tops)
add("TC6", "Các phương án xếp theo công sức tăng dần", "PA1 ≤ PA2 ≤ PA3",
    "Đúng thứ tự" if sorted_ok else "Sai thứ tự", sorted_ok)

# Đã đạt mục tiêu
p_hi = StudentProfile(X_te.iloc[order[-1]].to_dict()); cur_hi = opt.predict(p_hi)
r = opt.suggest(p_hi, cur_hi - 1)
add("TC7", "Điểm mục tiêu thấp hơn điểm hiện tại", "Trạng thái 'achieved', không có phương án",
    f"Trạng thái '{r.status}', {len(r.plans)} phương án", r.status == "achieved" and not r.plans)
# Mục tiêu không thể đạt
p_lo = profiles[0]
r = opt.suggest(p_lo, 100)
add("TC8", "Điểm mục tiêu 100 với hồ sơ điểm thấp (có thể không khả thi)", "Không lỗi; trả về thông báo hoặc ít phương án",
    f"Trạng thái '{r.status}', {len(r.plans)} phương án", r.status in ("none", "partial", "ok"))
# Đổi hoàn cảnh
try:
    profiles[0].with_changes({"Family_Income": "High"}); ok = False; act = "Không báo lỗi"
except ProfileError as e:
    ok, act = True, "Báo lỗi ProfileError"
add("TC9", "Cố tình thay đổi thu nhập gia đình qua with_changes()", "Báo lỗi ProfileError", act, ok)
# Giá trị không hợp lệ
bad = dict(profiles[0].values); bad["Family_Income"] = "Rich"
try:
    opt.suggest(StudentProfile(bad), 80); ok = False; act = "Không báo lỗi"
except ProfileError:
    ok, act = True, "Báo lỗi ProfileError"
add("TC10", "Nhập giá trị phân loại không hợp lệ (Family_Income='Rich')", "Báo lỗi ProfileError", act, ok)

# ---- 3 kịch bản của Nguyễn Phương Anh Anh trên hồ sơ mẫu (xem 03_Counterfactual_Optimization.ipynb)
ANH_ANH = dict(Hours_Studied=20, Attendance=80, Sleep_Hours=7, Tutoring_Sessions=1, Physical_Activity=3, Previous_Scores=70,
               Motivation_Level="Medium", Family_Income="Medium", Parental_Education_Level="College", Distance_from_Home="Near",
               Gender="Male", School_Type="Public", Parental_Involvement="Medium", Access_to_Resources="Medium",
               Extracurricular_Activities="No", Internet_Access="Yes", Teacher_Quality="Medium", Peer_Influence="Neutral",
               Learning_Disabilities="No")
sv = StudentProfile(ANH_ANH); cur_sv = opt.predict(sv)
r = opt.suggest(sv, np.ceil(cur_sv) + 3)
add("TC11", f"Kịch bản 1 (Anh Anh): mục tiêu khả thi ({np.ceil(cur_sv) + 3:g} điểm) trên hồ sơ mẫu", "Có phương án, mọi phương án đạt mục tiêu",
    f"Trạng thái '{r.status}', {len(r.plans)} phương án", r.status in ("ok", "partial") and all(pl.new_score >= r.target for pl in r.plans))
r = opt.suggest(sv, 100)
add("TC12", "Kịch bản 2 (Anh Anh): mục tiêu quá cao (100 điểm)", "Không lỗi, thông báo không khả thi, không có phương án",
    f"Trạng thái '{r.status}', {len(r.plans)} phương án", r.status == "none" and not r.plans)
r = opt.suggest(sv, np.floor(cur_sv) - 1)
add("TC13", "Kịch bản 3 (Anh Anh): đã đạt mục tiêu (thấp hơn điểm hiện tại)", "Trạng thái 'achieved', không có phương án",
    f"Trạng thái '{r.status}', {len(r.plans)} phương án", r.status == "achieved" and not r.plans)
# ---- thói quen đề xuất phải thực tế: không vượt mức tăng tối đa
add("TC14", "Mức tăng mỗi thói quen không vượt giới hạn thực tế (+10 giờ học, +20% chuyên cần, +4 buổi phụ đạo, +3 giờ vận động)",
    "Không phương án nào vượt", "Tất cả trong giới hạn" if all_ok else "Có vi phạm", all_ok)

sleep_ok = all(not (h == "Sleep_Hours" and n < o and o <= HABIT_CFG[h]["hi"]) for pl in all_plans for h, (o, n) in pl.changes.items())
add("TC15", "Không phương án nào khuyên giảm giờ ngủ (kể cả khi mô hình cho điểm cao hơn)", "Giờ ngủ chỉ tăng hoặc kéo về tối đa 9 giờ",
    "Không có phương án nào giảm giờ ngủ" if sleep_ok else "Có phương án khuyên ngủ ít đi", sleep_ok)

pd.DataFrame(cases).to_csv(TAB_DIR / "test_cases.csv", index=False, encoding="utf-8-sig")
print(plans_df.to_string(index=False))
print()
print(pd.DataFrame(cases)[["Mã", "Kết quả thực tế", "Đánh giá"]].to_string(index=False))
