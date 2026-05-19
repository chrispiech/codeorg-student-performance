"""
School Context Performance Analysis
=====================================

Research Questions:
  RQ1 (Time-of-Day): Do students who engage with Code.org CSD3 curriculum
       during school hours (classroom context) perform differently from
       students working after school (homework context)?

  RQ2 (Seasonality): Does student performance and engagement differ between
       the school year (Sep–May) and summer break (Jun–Aug)?

Hypotheses:
  RQ1 — Time-of-Day Context
    H1a: First-attempt success rate differs between classroom and homework.
    H1b: Number of attempts differs between classroom and homework.
    H1c: Learning lift (pass@k gain above random) differs between contexts.
    H1d: Time spent per level differs between contexts.

  RQ2 — Seasonality
    H2a: First-attempt success rate differs between school year and summer.
    H2b: Volume of activity (records per student) differs by season.
    H2c: Time spent per level differs by season.

Context Definitions
-------------------
Time-of-Day (UTC-based, US school population):
  "Classroom" : Weekday (Mon–Fri), 12:00–20:59 UTC
                (≈ 7 am–3 pm EST / 4 am–noon PST — canonical US school day)
  "Homework"  : All other times (weekday evenings/mornings, weekends)

Seasonality:
  "School Year": Months 9–12 and 1–5 (Sep–Dec, Jan–May)
  "Summer"     : Months 6–8 (Jun–Aug)

Statistical Tests
-----------------
  Success rate differences : Two-proportion z-test + Cohen's h
  Attempts / time spent    : Mann–Whitney U (rank-biserial r for effect size)
  Learning lift (MC)       : Paired t-test across levels (Cohen's d)
  All p-values two-sided; Bonferroni-corrected α* = 0.05 / 7 = 0.0071

Output: school_hours_results.json
"""

import json
import math
import collections
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import stats

# ── paths ────────────────────────────────────────────────────────────────────
DATA_DIR = Path("/Users/piech/Documents/Data/code.org/bigger_data_dump/csd3_2023_downloads")
OUT_PATH  = Path("/Users/piech/Documents/Data/code.org/src/school_hours_results.json")

# ── constants ────────────────────────────────────────────────────────────────
SUCCESS_RESULTS = {100, 101}
SCHOOL_HOURS    = set(range(12, 21))   # 12–20 UTC inclusive
SUMMER_MONTHS   = {6, 7, 8}
MAX_K           = 8
ALPHA           = 0.05
N_HYPOTHESES    = 7
ALPHA_BONF      = ALPHA / N_HYPOTHESES  # ≈ 0.0071

# ── helpers ──────────────────────────────────────────────────────────────────

def time_of_day_ctx(dt: datetime) -> str:
    if dt.weekday() < 5 and dt.hour in SCHOOL_HOURS:
        return "classroom"
    return "homework"

def season_ctx(dt: datetime) -> str:
    return "summer" if dt.month in SUMMER_MONTHS else "school_year"

def cohen_h(p1: float, p2: float) -> float:
    return 2 * math.asin(math.sqrt(max(0.0, min(1.0, p1)))) - \
           2 * math.asin(math.sqrt(max(0.0, min(1.0, p2))))

def two_prop_z(n1, k1, n2, k2):
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)

def pass_at_k_vec(attempts_arr, success_arr, max_k):
    n = len(attempts_arr)
    if n == 0:
        return [0.0] * max_k
    return [float(((success_arr) & (attempts_arr <= k)).sum() / n)
            for k in range(1, max_k + 1)]

def random_baseline(p1: float, max_k: int):
    return [float(1 - (1 - p1) ** k) for k in range(1, max_k + 1)]

def descriptives(arr):
    if len(arr) == 0:
        return {"mean": 0, "median": 0, "p25": 0, "p75": 0, "std": 0}
    return {
        "mean":   float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p25":    float(np.percentile(arr, 25)),
        "p75":    float(np.percentile(arr, 75)),
        "std":    float(np.std(arr, ddof=1)),
    }

def mwu_test(a, b, rng, sample=50_000):
    sa = rng.choice(a, size=min(sample, len(a)), replace=False)
    sb = rng.choice(b, size=min(sample, len(b)), replace=False)
    u, p = stats.mannwhitneyu(sa, sb, alternative="two-sided")
    r = float(1 - 2 * u / (len(sa) * len(sb)))
    return float(u), float(p), r

# ── load data ────────────────────────────────────────────────────────────────
print("Loading data …")

# Storage: keyed by (tod_ctx, season_ctx)
# Main containers
tod_groups    = {"classroom": [], "homework": []}
season_groups = {"school_year": [], "summer": []}
mc_tod        = {"classroom": [], "homework": []}
mc_season     = {"school_year": [], "summer": []}

hour_counts = collections.Counter()   # (weekday, hour) → count
hour_only   = collections.Counter()   # hour → count
dow_counts  = collections.Counter()   # weekday → count
month_counts = collections.Counter()  # month → count

# For monthly activity series
monthly_series = defaultdict(lambda: {"n": 0, "successes": 0, "attempts": 0, "time": 0})

n_loaded = 0
for fname in sorted(DATA_DIR.glob("file_*.jsonl")):
    with open(fname) as fh:
        for line in fh:
            r = json.loads(line)
            try:
                dt = datetime.strptime(r["created_at"], "%Y-%m-%d %H:%M:%S")
            except (ValueError, TypeError):
                continue

            tod  = time_of_day_ctx(dt)
            seas = season_ctx(dt)

            hour_counts[(dt.weekday(), dt.hour)] += 1
            hour_only[dt.hour] += 1
            dow_counts[dt.weekday()] += 1
            month_counts[dt.month] += 1

            rec = {
                "level_id":   r["activity_level_id"],
                "level_name": r["activity_level_name"],
                "level_type": r["activity_level_type"],
                "attempts":   int(r["attempts"]),
                "success":    int(r["best_result"]) in SUCCESS_RESULTS,
                "time_spent": int(r["time_spent"] or 0),
                "hashed_uid": r["hashed_user_id"],
                "hour":       dt.hour,
                "weekday":    dt.weekday(),
                "month":      dt.month,
            }

            tod_groups[tod].append(rec)
            season_groups[seas].append(rec)
            if r["activity_level_type"] == "Multi":
                mc_tod[tod].append(rec)
                mc_season[seas].append(rec)

            ym_key = f"{dt.year}-{dt.month:02d}"
            monthly_series[ym_key]["n"] += 1
            monthly_series[ym_key]["successes"] += int(rec["success"])
            monthly_series[ym_key]["attempts"]  += rec["attempts"]
            monthly_series[ym_key]["time"]      += rec["time_spent"]

            n_loaded += 1
    print(f"  {fname.name}: {n_loaded:,} (CL={len(tod_groups['classroom']):,}  "
          f"HW={len(tod_groups['homework']):,}  "
          f"SY={len(season_groups['school_year']):,}  "
          f"SU={len(season_groups['summer']):,})")

print(f"\nTotal: {n_loaded:,}")


# ── aggregate stats for a group of records ───────────────────────────────────
def group_stats(recs, mc_recs):
    atts = np.array([r["attempts"]   for r in recs])
    succ = np.array([r["success"]    for r in recs], dtype=bool)
    time = np.array([r["time_spent"] for r in recs])
    time_trim = time[time <= 3600]

    mask1 = atts == 1
    p1 = float(succ[mask1].mean()) if mask1.sum() > 0 else 0.0
    p_ov = float(succ.mean())

    atts_mc = np.array([r["attempts"] for r in mc_recs])
    succ_mc = np.array([r["success"]  for r in mc_recs], dtype=bool)
    pak  = pass_at_k_vec(atts_mc, succ_mc, MAX_K)
    base = random_baseline(pak[0], MAX_K)

    att_dist = {str(k): int((atts == k).sum()) for k in range(1, 11)}
    att_dist["10+"] = int((atts > 10).sum())

    uids = set(r["hashed_uid"] for r in recs)

    return {
        "n_all":              len(recs),
        "n_mc":               len(mc_recs),
        "n_unique_students":  len(uids),
        "p1_success":         p1,
        "p_overall_success":  p_ov,
        "attempts":           descriptives(atts),
        "time_spent":         descriptives(time_trim),
        "attempts_dist":      att_dist,
        "pass_at_k":          pak,
        "random_baseline":    base,
    }


print("\nComputing group statistics …")
tod_stats    = {ctx: group_stats(tod_groups[ctx],    mc_tod[ctx])    for ctx in ("classroom","homework")}
season_stats = {ctx: group_stats(season_groups[ctx], mc_season[ctx]) for ctx in ("school_year","summer")}


# ── level-lift helper ─────────────────────────────────────────────────────────
def level_lift_data(mc_recs, min_n=50):
    ld = defaultdict(lambda: {"attempts": [], "success": [], "name": ""})
    for r in mc_recs:
        ld[r["level_id"]]["attempts"].append(r["attempts"])
        ld[r["level_id"]]["success"].append(r["success"])
        ld[r["level_id"]]["name"] = r["level_name"]
    lifts = []
    for lid, d in ld.items():
        atts = np.array(d["attempts"])
        succ = np.array(d["success"], dtype=bool)
        n = len(atts)
        if n < min_n:
            continue
        mask1 = atts == 1
        if mask1.sum() < 10:
            continue
        p1 = float(succ[mask1].mean())
        if p1 <= 0 or p1 >= 1:
            continue
        p2    = float((succ & (atts <= 2)).sum() / n)
        base2 = 1 - (1 - p1) ** 2
        lift2 = p2 / base2 if base2 > 0 else 0.0
        lifts.append({"level_id": lid, "name": d["name"],
                      "p1": p1, "p2": p2, "base2": float(base2),
                      "lift2": float(lift2), "n": n})
    return sorted(lifts, key=lambda x: -x["lift2"])


print("Computing learning lifts …")
lifts_CL  = level_lift_data(mc_tod["classroom"])
lifts_HW  = level_lift_data(mc_tod["homework"])
lifts_SY  = level_lift_data(mc_season["school_year"])
lifts_SU  = level_lift_data(mc_season["summer"])


def paired_lift_test(lifts_a, lifts_b, label_a, label_b):
    ids_a = {lv["level_id"]: lv for lv in lifts_a}
    ids_b = {lv["level_id"]: lv for lv in lifts_b}
    common = set(ids_a) & set(ids_b)
    if len(common) < 5:
        return {"n_common_levels": len(common), "t": 0, "p": 1, "d": 0,
                "significant": False, "mean_lift_a": 0, "mean_lift_b": 0}
    la = np.array([ids_a[i]["lift2"] for i in sorted(common)])
    lb = np.array([ids_b[i]["lift2"] for i in sorted(common)])
    t, p = stats.ttest_rel(la, lb)
    diffs = la - lb
    d = float(diffs.mean() / diffs.std(ddof=1)) if diffs.std(ddof=1) > 0 else 0.0
    return {
        "n_common_levels": len(common),
        "t": float(t), "p": float(p),
        "effect_size": d, "effect_size_name": "Cohen's d",
        "significant": float(p) < ALPHA_BONF,
        f"mean_lift_{label_a}": float(la.mean()),
        f"mean_lift_{label_b}": float(lb.mean()),
    }


rng = np.random.default_rng(42)

# ── RQ1 statistical tests ─────────────────────────────────────────────────────
print("Running statistical tests …")

atts_CL = np.array([r["attempts"]   for r in tod_groups["classroom"]])
atts_HW = np.array([r["attempts"]   for r in tod_groups["homework"]])
succ_CL = np.array([r["success"]    for r in tod_groups["classroom"]], dtype=bool)
succ_HW = np.array([r["success"]    for r in tod_groups["homework"]],  dtype=bool)
time_CL = np.array([r["time_spent"] for r in tod_groups["classroom"]])
time_HW = np.array([r["time_spent"] for r in tod_groups["homework"]])
time_CL = time_CL[time_CL <= 3600]
time_HW = time_HW[time_HW <= 3600]

# H1a: first-attempt success
mask1_CL = atts_CL == 1
mask1_HW = atts_HW == 1
n1C, k1C = int(mask1_CL.sum()), int(succ_CL[mask1_CL].sum())
n1H, k1H = int(mask1_HW.sum()), int(succ_HW[mask1_HW].sum())
z_h1a, p_h1a = two_prop_z(n1C, k1C, n1H, k1H)

# H1b: attempts distribution (MWU)
u_h1b, p_h1b, r_h1b = mwu_test(atts_CL, atts_HW, rng)

# H1c: learning lift (paired t)
lift_rq1 = paired_lift_test(lifts_CL, lifts_HW, "classroom", "homework")

# H1d: time spent (MWU)
u_h1d, p_h1d, r_h1d = mwu_test(time_CL, time_HW, rng)

# ── RQ2 statistical tests ─────────────────────────────────────────────────────
atts_SY = np.array([r["attempts"]   for r in season_groups["school_year"]])
atts_SU = np.array([r["attempts"]   for r in season_groups["summer"]])
succ_SY = np.array([r["success"]    for r in season_groups["school_year"]], dtype=bool)
succ_SU = np.array([r["success"]    for r in season_groups["summer"]],      dtype=bool)
time_SY = np.array([r["time_spent"] for r in season_groups["school_year"]])
time_SU = np.array([r["time_spent"] for r in season_groups["summer"]])
time_SY = time_SY[time_SY <= 3600]
time_SU = time_SU[time_SU <= 3600]

# H2a: first-attempt success
mask1_SY = atts_SY == 1
mask1_SU = atts_SU == 1
n1sy, k1sy = int(mask1_SY.sum()), int(succ_SY[mask1_SY].sum())
n1su, k1su = int(mask1_SU.sum()), int(succ_SU[mask1_SU].sum())
z_h2a, p_h2a = two_prop_z(n1sy, k1sy, n1su, k1su)

# H2b: attempts distribution (MWU)
u_h2b, p_h2b, r_h2b = mwu_test(atts_SY, atts_SU, rng)

# H2c: time spent (MWU)
u_h2c, p_h2c, r_h2c = mwu_test(time_SY, time_SU, rng)

# H2d: learning lift (paired t)
lift_rq2 = paired_lift_test(lifts_SY, lifts_SU, "school_year", "summer")

statistical_tests = {
    "bonferroni_alpha": ALPHA_BONF,
    "n_hypotheses":     N_HYPOTHESES,
    "RQ1_H1a_first_attempt_success": {
        "hypothesis": "First-attempt success rate differs: classroom vs homework",
        "test": "Two-proportion z-test",
        "z": z_h1a, "p": p_h1a,
        "effect_size": cohen_h(k1C/n1C, k1H/n1H),
        "effect_size_name": "Cohen's h",
        "significant": p_h1a < ALPHA_BONF,
        "classroom_rate": k1C/n1C,
        "homework_rate":  k1H/n1H,
        "n_classroom": n1C, "n_homework": n1H,
    },
    "RQ1_H1b_attempts": {
        "hypothesis": "Number of attempts differs: classroom vs homework",
        "test": "Mann–Whitney U (50k sample each)",
        "U": u_h1b, "p": p_h1b,
        "effect_size": r_h1b, "effect_size_name": "Rank-biserial r",
        "significant": p_h1b < ALPHA_BONF,
        "classroom_median": float(np.median(atts_CL)),
        "homework_median":  float(np.median(atts_HW)),
    },
    "RQ1_H1c_learning_lift": {
        "hypothesis": "Learning lift at k=2 differs: classroom vs homework",
        **lift_rq1,
    },
    "RQ1_H1d_time_spent": {
        "hypothesis": "Time spent per level differs: classroom vs homework",
        "test": "Mann–Whitney U (50k sample each)",
        "U": u_h1d, "p": p_h1d,
        "effect_size": r_h1d, "effect_size_name": "Rank-biserial r",
        "significant": p_h1d < ALPHA_BONF,
        "classroom_median_s": float(np.median(time_CL)),
        "homework_median_s":  float(np.median(time_HW)),
    },
    "RQ2_H2a_first_attempt_success": {
        "hypothesis": "First-attempt success rate differs: school year vs summer",
        "test": "Two-proportion z-test",
        "z": z_h2a, "p": p_h2a,
        "effect_size": cohen_h(k1sy/n1sy, k1su/n1su),
        "effect_size_name": "Cohen's h",
        "significant": p_h2a < ALPHA_BONF,
        "school_year_rate": k1sy/n1sy,
        "summer_rate":      k1su/n1su,
        "n_school_year": n1sy, "n_summer": n1su,
    },
    "RQ2_H2b_attempts": {
        "hypothesis": "Number of attempts differs: school year vs summer",
        "test": "Mann–Whitney U (50k sample each)",
        "U": u_h2b, "p": p_h2b,
        "effect_size": r_h2b, "effect_size_name": "Rank-biserial r",
        "significant": p_h2b < ALPHA_BONF,
        "school_year_median": float(np.median(atts_SY)),
        "summer_median":      float(np.median(atts_SU)),
    },
    "RQ2_H2c_time_spent": {
        "hypothesis": "Time spent per level differs: school year vs summer",
        "test": "Mann–Whitney U (50k sample each)",
        "U": u_h2c, "p": p_h2c,
        "effect_size": r_h2c, "effect_size_name": "Rank-biserial r",
        "significant": p_h2c < ALPHA_BONF,
        "school_year_median_s": float(np.median(time_SY)),
        "summer_median_s":      float(np.median(time_SU)),
    },
}

for k, v in statistical_tests.items():
    if k in ("bonferroni_alpha", "n_hypotheses"):
        continue
    sig = "*** SIGNIFICANT" if v.get("significant") else "ns"
    print(f"  {k}: p={v['p']:.2e}  {v.get('effect_size_name','?')}={v.get('effect_size', v.get('d', '?')):.4f}  {sig}")


# ── monthly/seasonal series ────────────────────────────────────────────────────
monthly_out = {}
for ym, d in sorted(monthly_series.items()):
    n = d["n"]
    monthly_out[ym] = {
        "n": n,
        "success_rate": d["successes"] / n if n > 0 else 0,
        "mean_attempts": d["attempts"] / n if n > 0 else 0,
        "mean_time": d["time"] / n if n > 0 else 0,
        "season": "summer" if int(ym.split("-")[1]) in SUMMER_MONTHS else "school_year",
    }

# Monthly success rate and volume per month-of-year (aggregated across all years)
month_of_year = defaultdict(lambda: {"n": 0, "successes": 0, "attempts": 0, "time": 0})
for ym, d in monthly_series.items():
    m = int(ym.split("-")[1])
    month_of_year[m]["n"]         += d["n"]
    month_of_year[m]["successes"] += d["successes"]
    month_of_year[m]["attempts"]  += d["attempts"]
    month_of_year[m]["time"]      += d["time"]

month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
               7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
month_of_year_out = {}
for m in range(1, 13):
    d = month_of_year.get(m, {"n":0,"successes":0,"attempts":0,"time":0})
    n = d["n"]
    month_of_year_out[month_names[m]] = {
        "n": n,
        "success_rate": d["successes"] / n if n > 0 else 0,
        "mean_attempts": d["attempts"] / n if n > 0 else 0,
        "mean_time": d["time"] / n if n > 0 else 0,
        "season": "summer" if m in SUMMER_MONTHS else "school_year",
    }

# ── hourly rates ──────────────────────────────────────────────────────────────
hourly_raw = defaultdict(lambda: {"n_classroom": 0, "s_classroom": 0,
                                   "n_homework": 0,  "s_homework": 0})
for ctx in ("classroom", "homework"):
    for r in tod_groups[ctx]:
        h = r["hour"]
        hourly_raw[h][f"n_{ctx}"] += 1
        hourly_raw[h][f"s_{ctx}"] += int(r["success"])

hourly_rates = {}
for h in range(24):
    d = hourly_raw[h]
    nc = d["n_classroom"]
    nh = d["n_homework"]
    hourly_rates[h] = {
        "n_classroom":       nc,
        "n_homework":        nh,
        "n_total":           nc + nh,
        "success_classroom": d["s_classroom"] / nc if nc > 0 else None,
        "success_homework":  d["s_homework"]  / nh if nh > 0 else None,
        "in_school_window":  h in SCHOOL_HOURS,
    }

# ── heatmap ───────────────────────────────────────────────────────────────────
heatmap = {f"{wd}-{h}": int(hour_counts.get((wd, h), 0))
           for wd in range(7) for h in range(24)}

# ── level type breakdown ───────────────────────────────────────────────────────
def type_breakdown(recs):
    bt = defaultdict(lambda: {"n": 0, "s": 0, "att": 0})
    for r in recs:
        lt = r["level_type"]
        bt[lt]["n"]   += 1
        bt[lt]["s"]   += int(r["success"])
        bt[lt]["att"] += r["attempts"]
    return {lt: {"n": d["n"],
                 "success_rate": d["s"] / d["n"] if d["n"] > 0 else 0,
                 "mean_attempts": d["att"] / d["n"] if d["n"] > 0 else 0}
            for lt, d in bt.items()}

type_stats = {
    "classroom":  type_breakdown(tod_groups["classroom"]),
    "homework":   type_breakdown(tod_groups["homework"]),
    "school_year": type_breakdown(season_groups["school_year"]),
    "summer":      type_breakdown(season_groups["summer"]),
}

# ── lift histograms ───────────────────────────────────────────────────────────
lift_hists = {
    "classroom":  [lv["lift2"] for lv in lifts_CL],
    "homework":   [lv["lift2"] for lv in lifts_HW],
    "school_year": [lv["lift2"] for lv in lifts_SY],
    "summer":      [lv["lift2"] for lv in lifts_SU],
}

# ── assemble and write ────────────────────────────────────────────────────────
output = {
    "meta": {
        "dataset":            "Code.org CSD3 2023",
        "total_records":      n_loaded,
        "school_hours_utc":   [12, 20],
        "school_hours_label": "Weekdays 12:00–20:59 UTC",
        "homework_label":     "All other times",
        "summer_months":      sorted(SUMMER_MONTHS),
        "school_year_months": [m for m in range(1, 13) if m not in SUMMER_MONTHS],
        "success_codes":      list(SUCCESS_RESULTS),
        "analysis_date":      "2026-05-19",
        "max_k":              MAX_K,
        "alpha":              ALPHA,
        "bonferroni_alpha":   ALPHA_BONF,
        "n_hypotheses":       N_HYPOTHESES,
    },
    "sample_sizes": {
        ctx: {"n_all": season_stats[ctx]["n_all"],
              "n_mc":  season_stats[ctx]["n_mc"],
              "n_unique_students": season_stats[ctx]["n_unique_students"]}
        for ctx in ("school_year", "summer")
    } | {
        ctx: {"n_all": tod_stats[ctx]["n_all"],
              "n_mc":  tod_stats[ctx]["n_mc"],
              "n_unique_students": tod_stats[ctx]["n_unique_students"]}
        for ctx in ("classroom", "homework")
    },
    "tod_stats":    tod_stats,
    "season_stats": season_stats,
    "statistical_tests": statistical_tests,
    "hour_dist":    {str(h): hour_only.get(h, 0) for h in range(24)},
    "dow_dist":     {["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][d]: dow_counts.get(d, 0) for d in range(7)},
    "heatmap":      heatmap,
    "hourly_rates": {str(h): v for h, v in hourly_rates.items()},
    "monthly_series":     monthly_out,
    "month_of_year":      month_of_year_out,
    "lift_hists":         lift_hists,
    "school_hours_set":   sorted(SCHOOL_HOURS),
    "summer_months_set":  sorted(SUMMER_MONTHS),
}

with open(OUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved → {OUT_PATH}")
print("Done.")
