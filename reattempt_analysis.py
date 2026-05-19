"""
Large Language Monkeys × Student Reattempts

For each multiple-choice level, we ask:
  "If a student makes k attempts, what is P(at least one correct)?"

We compare:
  - Empirical student curve  (observed pass@k)
  - Random-monkey baseline   (1 - (1-p1)^k, where p1 = P(correct | attempt=1))

A student curve that rises FASTER than baseline = students are learning from
feedback, not just re-guessing randomly.
"""

import json
import math
import collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

DATA_DIR = Path("/Users/piech/Documents/Data/code.org/bigger_data_dump/csd3_2023_downloads")
OUT_DIR = Path("/Users/piech/Documents/Data/code.org/src")

# ---------------------------------------------------------------------------
# 1. Load multiple-choice records
# ---------------------------------------------------------------------------
SUCCESS_RESULTS = {100, 101}   # all_pass, contained_level_result

print("Loading data …")
mc_records = []
for fname in sorted(DATA_DIR.glob("file_*.jsonl")):
    with open(fname) as f:
        for line in f:
            r = json.loads(line)
            if r["activity_level_type"] == "Multi":
                mc_records.append({
                    "level_id":   r["activity_level_id"],
                    "level_name": r["activity_level_name"],
                    "stage_name": r["stage_name"],
                    "attempts":   int(r["attempts"]),
                    "success":    int(r["best_result"]) in SUCCESS_RESULTS,
                    "hashed_uid": r["hashed_user_id"],
                })
    print(f"  {fname.name}: {len(mc_records):,} records so far")

print(f"\nTotal MC records: {len(mc_records):,}")

# ---------------------------------------------------------------------------
# 2. Aggregate pass@k empirically
#
#    pass@k = P(student succeeds WITHIN k attempts)
#           = fraction of all students where success=True AND attempts <= k
#
#    This is the student analogue of LLM pass@k:
#    "if you give a student k tries, what's P(at least one correct)?"
#
#    Students who succeed stop retrying (attempts=1 for first-try success),
#    so we MUST use cumulative framing, not "attempts >= k" framing.
#
#    Baseline (random monkey):  1 - (1 - p_attempt)^k
#    where p_attempt = per-attempt success probability, estimated from data.
#
#    We estimate p_attempt by maximum-likelihood from the observed
#    (attempts, success) distribution, assuming geometric stopping:
#      P(attempts=k, success=T) = (1-p)^(k-1) * p
#      P(attempts=k, success=F) = (1-p)^k  (gave up after k failures)
#
#    For simplicity we use the first-attempt empirical rate as p_attempt:
#      p_attempt ≈ P(success=T AND attempts=1) / P(attempts=1)
# ---------------------------------------------------------------------------

attempts_arr = np.array([r["attempts"] for r in mc_records])
success_arr  = np.array([r["success"]  for r in mc_records], dtype=bool)
N_total = len(mc_records)

MAX_K = 10
pass_at_k = []
n_cumulative = []  # cumulative students who succeeded by attempt k

for k in range(1, MAX_K + 1):
    # succeeded within k attempts: success=True AND attempts<=k
    n_succeeded = ((success_arr) & (attempts_arr <= k)).sum()
    pass_at_k.append(n_succeeded / N_total)
    n_cumulative.append(n_succeeded)

# per-attempt success probability: among students who tried exactly once,
# what fraction succeeded? This approximates p(correct | single attempt)
mask_1 = attempts_arr == 1
p_attempt = success_arr[mask_1].mean()

baseline = [1 - (1 - p_attempt) ** k for k in range(1, MAX_K + 1)]

print(f"\np_attempt (per-try success rate) = {p_attempt:.4f}")
print("\npass@k  (empirical vs random-monkey baseline)")
print(f"{'k':>4}  {'empirical':>10}  {'baseline':>10}  {'cumul_n':>10}  {'lift':>8}")
for k, (emp, bas, n) in enumerate(zip(pass_at_k, baseline, n_cumulative), start=1):
    lift = emp / bas if bas > 0 else float("nan")
    print(f"{k:>4}  {emp:>10.4f}  {bas:>10.4f}  {n:>10,}  {lift:>8.3f}")

# ---------------------------------------------------------------------------
# 3. Per-level breakdown: which questions show the most / least learning?
# ---------------------------------------------------------------------------
from collections import defaultdict

level_data = defaultdict(lambda: {"attempts": [], "success": []})
for r in mc_records:
    level_data[r["level_id"]]["attempts"].append(r["attempts"])
    level_data[r["level_id"]]["success"].append(r["success"])
    level_data[r["level_id"]]["name"] = r["level_name"]

# For each level compute lift at k=2 (most data)
level_lifts = []
for lid, d in level_data.items():
    atts = np.array(d["attempts"])
    succ = np.array(d["success"], dtype=bool)
    n1 = (atts >= 1).sum()
    if n1 < 50:   # skip small samples
        continue
    # p1_lvl: per-attempt success rate = fraction who succeed on first try
    p1_lvl = succ[atts == 1].mean() if (atts == 1).sum() > 0 else 0
    if p1_lvl <= 0 or p1_lvl >= 1:
        continue
    n2 = (atts <= 2).sum()  # students who tried at most twice
    if n2 < 10:
        continue
    # pass@2: fraction who succeeded within 2 attempts
    p2_lvl     = (succ & (atts <= 2)).sum() / n1
    baseline_2 = 1 - (1 - p1_lvl) ** 2
    lift2      = p2_lvl / baseline_2 if baseline_2 > 0 else 0
    level_lifts.append({
        "name":  d["name"],
        "p1":    p1_lvl,
        "p2":    p2_lvl,
        "base2": baseline_2,
        "lift2": lift2,
        "n1":    int(n1),
    })

level_lifts.sort(key=lambda x: -x["lift2"])
print("\nTop 10 questions where students LEARN most (lift at k=2):")
for lv in level_lifts[:10]:
    print(f"  lift={lv['lift2']:.3f}  p1={lv['p1']:.3f}  p2={lv['p2']:.3f}  n={lv['n1']}  {lv['name'][:70]}")

print("\nBottom 10 questions (students improve least / random re-guessing):")
for lv in level_lifts[-10:]:
    print(f"  lift={lv['lift2']:.3f}  p1={lv['p1']:.3f}  p2={lv['p2']:.3f}  n={lv['n1']}  {lv['name'][:70]}")

# ---------------------------------------------------------------------------
# 4. Plot
# ---------------------------------------------------------------------------
ks = list(range(1, MAX_K + 1))
ns_thousands = [n / 1000 for n in n_cumulative]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# --- Left: aggregate pass@k ---
ax = axes[0]
ax.plot(ks, pass_at_k, "o-", color="#2166ac", lw=2, ms=7, label="Students (empirical)")
ax.plot(ks, baseline,  "s--", color="#d73027", lw=2, ms=7, label=f"Random monkey (p_attempt={p_attempt:.3f})")
ax.fill_between(ks, baseline, pass_at_k, alpha=0.15, color="#2166ac", label="Learning lift")
ax2 = ax.twinx()
ax2.bar(ks, ns_thousands, color="gray", alpha=0.25, label="n (thousands)")
ax2.set_ylabel("Cumulative students who succeeded (thousands)", fontsize=9)
ax2.set_ylim(0, max(ns_thousands) * 4)
ax.set_xlabel("Attempts (k)")
ax.set_ylabel("P(at least one correct in k attempts)")
ax.set_title("Student Reattempts vs. Random Monkey Baseline\n(CSD3 Multiple-Choice Questions, 2023)")
ax.legend(loc="lower right", fontsize=9)
ax.set_xticks(ks)
ax.set_ylim(0, 1.0)
ax.grid(True, alpha=0.3)

# --- Right: lift distribution across questions ---
ax = axes[1]
lifts = [lv["lift2"] for lv in level_lifts]
ax.hist(lifts, bins=30, color="#4dac26", edgecolor="white", alpha=0.85)
ax.axvline(1.0, color="#d73027", lw=2, ls="--", label="Random baseline (lift=1)")
ax.axvline(np.median(lifts), color="#2166ac", lw=2, ls="-",
           label=f"Median lift = {np.median(lifts):.2f}")
ax.set_xlabel("Lift at k=2  (empirical p@2 / random baseline p@2)")
ax.set_ylabel("Number of questions")
ax.set_title("Learning Lift Distribution Across Questions\n(lift > 1 = students learn from first attempt)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
out_path = OUT_DIR / "reattempt_pass_at_k.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
