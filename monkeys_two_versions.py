"""
Two versions of pass@k for student data.

Version A — reattempts:  P(student succeeds on attempt k | failed k-1 times)
Version B — across students (LLM-style):  P(at least one of k students gets it right)

The contrast is the result.
"""

import json, math, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("/Users/piech/Documents/Data/code.org/bigger_data_dump/csd3_2023_downloads")
OUT      = Path("/Users/piech/Documents/Data/code.org/src")

SUCCESS = {100, 101}

# ── Load all files ──────────────────────────────────────────────────────────
print("Loading …")
mc = []
for f in sorted(DATA_DIR.glob("file_*.jsonl")):
    with open(f) as fh:
        for line in fh:
            r = json.loads(line)
            if r["activity_level_type"] == "Multi":
                mc.append({
                    "level_id": r["activity_level_id"],
                    "attempts": int(r["attempts"]),
                    "success":  int(r["best_result"]) in SUCCESS,
                })
    print(f"  {f.name}: {len(mc):,}")

attempts_arr = np.array([r["attempts"] for r in mc])
success_arr  = np.array([r["success"]  for r in mc], dtype=bool)
N = len(mc)
c = int(success_arr.sum())
print(f"\nTotal  N={N:,}  correct={c:,}  p={c/N:.4f}")

# ── Version A: conditional success per attempt ───────────────────────────────
max_k_a = 8
cond_p, cond_n = [], []
for k in range(1, max_k_a + 1):
    eligible    = (attempts_arr >= k).sum()
    succeed_now = ((attempts_arr == k) & success_arr).sum()
    cond_p.append(succeed_now / eligible if eligible > 0 else 0.0)
    cond_n.append(int(eligible))

print("\nVersion A — conditional success rate P(correct on attempt k | reached k)")
for k, (p, n) in enumerate(zip(cond_p, cond_n), 1):
    print(f"  k={k}  p={p:.4f}  n={n:,}")

# ── Version B: LLM-style pass@k ─────────────────────────────────────────────
def pass_at_k(N, c, k):
    if c == 0:
        return 0.0
    if N - c < k:
        return 1.0
    log_num = sum(math.log(N - c - i) for i in range(k))
    log_den = sum(math.log(N - i)     for i in range(k))
    return 1.0 - math.exp(log_num - log_den)

ks_b = list(range(1, 21))
pass_b = [pass_at_k(N, c, k) for k in ks_b]

# Also compute per-level pass@k curves bucketed by difficulty
level_stats = collections.defaultdict(lambda: {"N": 0, "c": 0})
for r in mc:
    level_stats[r["level_id"]]["N"] += 1
    level_stats[r["level_id"]]["c"] += int(r["success"])

# Bucket into easy / medium / hard by first-attempt pass rate
buckets = {"easy (p>0.5)": [], "medium (0.2<p≤0.5)": [], "hard (p≤0.2)": []}
for lid, d in level_stats.items():
    if d["N"] < 100:
        continue
    p = d["c"] / d["N"]
    if p > 0.5:
        buckets["easy (p>0.5)"].append(d)
    elif p > 0.2:
        buckets["medium (0.2<p≤0.5)"].append(d)
    else:
        buckets["hard (p≤0.2)"].append(d)

for label, items in buckets.items():
    print(f"  {label}: {len(items)} questions")

bucket_curves = {}
for label, items in buckets.items():
    N_tot = sum(d["N"] for d in items)
    c_tot = sum(d["c"] for d in items)
    bucket_curves[label] = [pass_at_k(N_tot, c_tot, k) for k in ks_b]

# ── Plot ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: Version A
ax = axes[0]
ks_a = list(range(1, max_k_a + 1))
bars = ax.bar(ks_a, cond_p, color=["#2166ac"] + ["#d73027"] * (max_k_a - 1),
              edgecolor="white", alpha=0.85)
ax.axhline(cond_p[0], color="#2166ac", lw=1.5, ls="--", alpha=0.5,
           label=f"First-attempt rate (p={cond_p[0]:.2f})")
ax.set_xlabel("Attempt number (k)")
ax.set_ylabel("P(correct on this attempt | reached attempt k)")
ax.set_title("Version A — Student Reattempts\nConditional success rate per attempt")
ax.set_xticks(ks_a)
ax.set_ylim(0, 0.55)
ax.legend(fontsize=9)
ax.grid(True, axis="y", alpha=0.3)

# annotate n values
for k, (p, n) in enumerate(zip(cond_p, cond_n), 1):
    ax.text(k, p + 0.01, f"n={n//1000}k", ha="center", fontsize=7, color="gray")

# Right: Version B
ax = axes[1]
colors = {"easy (p>0.5)": "#1a9850", "medium (0.2<p≤0.5)": "#fc8d59", "hard (p≤0.2)": "#d73027"}
for label, curve in bucket_curves.items():
    ax.plot(ks_b, curve, "o-", lw=2, ms=5, color=colors[label], label=label)
ax.plot(ks_b, pass_b, "s--", lw=2, ms=5, color="#4d4d4d", alpha=0.7, label="All questions combined")
ax.set_xlabel("k  (number of students sampled)")
ax.set_ylabel("P(at least one student answers correctly)")
ax.set_title("Version B — LLM-Style pass@k Across Students\nMore students → guaranteed coverage")
ax.legend(fontsize=9)
ax.set_xticks(ks_b)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

plt.suptitle("Student Monkeys: Reattempts vs. Sampling More Students\n"
             "CSD3 Multiple-Choice Questions, 2023  (N={:,})".format(N),
             fontsize=11, y=1.02)
plt.tight_layout()
out = OUT / "monkeys_two_versions.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out}")
