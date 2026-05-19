"""
Generate figures for the school context markdown report.
Reads school_hours_results.json, outputs PNGs to src/figures/.
"""
import json, math, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

DATA = json.load(open(Path(__file__).parent / "school_hours_results.json"))
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

DARK   = "#0f1117"
PANEL  = "#1e293b"
BORDER = "#334155"
TEXT   = "#e2e8f0"
MUTED  = "#94a3b8"

CL = "#3b82f6"   # classroom blue
HW = "#f97316"   # homework orange
SY = "#10b981"   # school year green
SU = "#a855f7"   # summer purple
BASE = "#ef4444" # baseline red

def style(fig, axes_list):
    fig.patch.set_facecolor(DARK)
    for ax in axes_list:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, alpha=0.5, linewidth=0.5)

def save(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"  saved {path.name}")
    return path.name

# ── Fig 1: Activity heatmap ──────────────────────────────────────────────────
def fig_heatmap():
    hm = DATA["heatmap"]
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    mat = np.array([[hm.get(f"{wd}-{h}", 0) for h in range(24)] for wd in range(7)], dtype=float)
    mat_log = np.log1p(mat)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    im = ax.imshow(mat_log, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(range(24))
    ax.set_xticklabels([str(h) for h in range(24)], fontsize=8)
    ax.set_yticks(range(7))
    ax.set_yticklabels(days, fontsize=9)
    ax.set_xlabel("Hour of Day (UTC)", color=MUTED, fontsize=10)
    ax.set_title("Activity Heatmap — Weekday × Hour (UTC), log-scaled intensity", color=TEXT, fontsize=11, pad=8)
    # Mark classroom window
    for wd in range(5):
        rect = mpatches.FancyBboxPatch((11.5, wd-0.5), 9, 1,
            boxstyle="square,pad=0", linewidth=1.5,
            edgecolor=CL, facecolor="none", zorder=3)
        ax.add_patch(rect)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cb.set_label("log(1 + records)", color=MUTED, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)
    style(fig, [ax])
    ax.set_facecolor("#0a1628")
    return save(fig, "fig1_heatmap")

# ── Fig 2: Hour dist + DOW ───────────────────────────────────────────────────
def fig_temporal():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Hour distribution
    hours = list(range(24))
    counts = [DATA["hour_dist"][str(h)] for h in hours]
    colors_h = [CL if (12 <= h <= 20) else "#475569" for h in hours]
    ax1.bar(hours, [c/1e6 for c in counts], color=colors_h, edgecolor="none", width=0.85)
    ax1.set_xlabel("Hour (UTC)", fontsize=10)
    ax1.set_ylabel("Records (millions)", fontsize=10)
    ax1.set_title("Activity by Hour of Day (UTC)", fontsize=11)
    ax1.set_xticks(range(0, 24, 3))
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color=CL, label="Classroom window (12–20 UTC)"),
                        Patch(color="#475569", label="Homework/other")], fontsize=9, facecolor=PANEL, labelcolor=TEXT)

    # DOW distribution
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    counts_d = [DATA["dow_dist"][d] for d in days]
    colors_d = [CL]*5 + ["#475569"]*2
    ax2.bar(days, [c/1e6 for c in counts_d], color=colors_d, edgecolor="none", width=0.7)
    ax2.set_xlabel("Day of Week", fontsize=10)
    ax2.set_ylabel("Records (millions)", fontsize=10)
    ax2.set_title("Activity by Day of Week", fontsize=11)

    style(fig, [ax1, ax2])
    fig.tight_layout()
    return save(fig, "fig2_temporal")

# ── Fig 3: RQ1 success rates + attempts ──────────────────────────────────────
def fig_rq1_rates():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    tod = DATA["tod_stats"]

    # First-attempt success rate
    ax = axes[0]
    labels = ["Classroom", "Homework"]
    vals = [tod["classroom"]["p1_success"]*100, tod["homework"]["p1_success"]*100]
    bars = ax.barh(labels, vals, color=[CL, HW], height=0.5)
    ax.set_xlabel("First-attempt success rate (%)", fontsize=10)
    ax.set_title("MC First-Attempt\nSuccess Rate", fontsize=11)
    ax.set_xlim(0, 55)
    for bar, v in zip(bars, vals):
        ax.text(v+0.5, bar.get_y()+bar.get_height()/2, f"{v:.1f}%",
                va="center", color=TEXT, fontsize=10, fontweight="bold")
    ax.text(0.5, -0.18, "★ Significant (p<10⁻³⁰⁰, Cohen's h=0.143)", transform=ax.transAxes,
            ha="center", color=CL, fontsize=8)

    # Overall success rate
    ax = axes[1]
    vals2 = [tod["classroom"]["p_overall_success"]*100, tod["homework"]["p_overall_success"]*100]
    bars2 = ax.barh(labels, vals2, color=[CL, HW], height=0.5)
    ax.set_xlabel("Overall success rate (%)", fontsize=10)
    ax.set_title("Overall Level\nSuccess Rate", fontsize=11)
    ax.set_xlim(0, 18)
    for bar, v in zip(bars2, vals2):
        ax.text(v+0.2, bar.get_y()+bar.get_height()/2, f"{v:.1f}%",
                va="center", color=TEXT, fontsize=10, fontweight="bold")

    # Median time
    ax = axes[2]
    vals3 = [tod["classroom"]["time_spent"]["median"], tod["homework"]["time_spent"]["median"]]
    bars3 = ax.barh(labels, vals3, color=[CL, HW], height=0.5)
    ax.set_xlabel("Median time per level (seconds)", fontsize=10)
    ax.set_title("Median Time\nPer Level", fontsize=11)
    ax.set_xlim(0, 160)
    for bar, v in zip(bars3, vals3):
        ax.text(v+1, bar.get_y()+bar.get_height()/2, f"{v:.0f}s",
                va="center", color=TEXT, fontsize=10, fontweight="bold")
    ax.text(0.5, -0.18, "★ Significant (p=1.3×10⁻⁶, r=0.018, negligible)", transform=ax.transAxes,
            ha="center", color=MUTED, fontsize=8)

    style(fig, list(axes))
    fig.suptitle("RQ1 — Classroom vs. Homework: Key Metrics", color=TEXT, fontsize=13, y=1.02)
    fig.tight_layout()
    return save(fig, "fig3_rq1_rates")

# ── Fig 4: RQ1 pass@k ────────────────────────────────────────────────────────
def fig_rq1_pak():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ks = list(range(1, 9))

    def plot_pak(ax, ctx, color, label):
        emp  = [v*100 for v in DATA["tod_stats"][ctx]["pass_at_k"]]
        base = [v*100 for v in DATA["tod_stats"][ctx]["random_baseline"]]
        ax.plot(ks, emp,  "o-", color=color, lw=2.5, ms=6, label=f"{label} (empirical)")
        ax.plot(ks, base, "s--", color=color, lw=1.5, ms=4, alpha=0.7, label=f"{label} (random baseline)")
        ax.fill_between(ks, emp, base, alpha=0.1, color=color)

    for ax, ctx, c, l in [(ax1,"classroom",CL,"Classroom"),(ax2,"homework",HW,"Homework")]:
        plot_pak(ax, ctx, c, l)
        ax.set_xlabel("k (max attempts allowed)", fontsize=10)
        ax.set_ylabel("P(success within k attempts) %", fontsize=10)
        ax.set_title(f"Pass@k — {l}", fontsize=11)
        ax.set_xticks(ks)
        ax.set_ylim(0, 100)
        ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT)

    style(fig, [ax1, ax2])
    fig.suptitle("RQ1 — MC Pass@k: Empirical vs. Random-Monkey Baseline\n"
                 "(Flat empirical curve = students don't improve after first failure)", color=TEXT, fontsize=12, y=1.03)
    fig.tight_layout()
    return save(fig, "fig4_rq1_pak")

# ── Fig 5: Hourly success rate ────────────────────────────────────────────────
def fig_hourly():
    hrs = DATA["hourly_rates"]
    hours = list(range(24))
    cl_rate = [hrs[str(h)].get("success_classroom") for h in hours]
    hw_rate = [hrs[str(h)].get("success_homework")  for h in hours]
    cl_vals = [v*100 if v is not None else None for v in cl_rate]
    hw_vals = [v*100 if v is not None else None for v in hw_rate]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axvspan(12, 20, alpha=0.08, color=CL, label="Classroom window")

    # Plot homework (all hours)
    hw_x = [h for h, v in enumerate(hw_vals) if v is not None]
    hw_y = [v for v in hw_vals if v is not None]
    ax.plot(hw_x, hw_y, "o-", color=HW, lw=2, ms=5, label="Homework/other")

    # Plot classroom (hours 12–20 only)
    cl_x = [h for h, v in enumerate(cl_vals) if v is not None]
    cl_y = [v for v in cl_vals if v is not None]
    ax.plot(cl_x, cl_y, "s-", color=CL, lw=2.5, ms=6, label="Classroom")

    ax.set_xlabel("Hour of Day (UTC)", fontsize=10)
    ax.set_ylabel("Overall Success Rate (%)", fontsize=10)
    ax.set_title("Overall Success Rate by Hour of Day (UTC)", fontsize=12)
    ax.set_xticks(range(24))
    ax.legend(fontsize=10, facecolor=PANEL, labelcolor=TEXT)

    style(fig, [ax])
    fig.tight_layout()
    return save(fig, "fig5_hourly")

# ── Fig 6: Seasonality rates ──────────────────────────────────────────────────
def fig_rq2_rates():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    ss = DATA["season_stats"]

    # First-attempt success
    ax = axes[0]
    labels = ["School Year", "Summer"]
    vals = [ss["school_year"]["p1_success"]*100, ss["summer"]["p1_success"]*100]
    bars = ax.barh(labels, vals, color=[SY, SU], height=0.5)
    ax.set_xlabel("First-attempt success rate (%)", fontsize=10)
    ax.set_title("MC First-Attempt\nSuccess Rate", fontsize=11)
    ax.set_xlim(0, 55)
    for bar, v in zip(bars, vals):
        ax.text(v+0.5, bar.get_y()+bar.get_height()/2, f"{v:.1f}%",
                va="center", color=TEXT, fontsize=10, fontweight="bold")
    ax.text(0.5, -0.18, "★ Significant (p<10⁻³⁰⁰, Cohen's h=0.091)", transform=ax.transAxes,
            ha="center", color=SY, fontsize=8)

    # Median time
    ax = axes[1]
    vals2 = [ss["school_year"]["time_spent"]["median"], ss["summer"]["time_spent"]["median"]]
    bars2 = ax.barh(labels, vals2, color=[SY, SU], height=0.5)
    ax.set_xlabel("Median time per level (seconds)", fontsize=10)
    ax.set_title("Median Time\nPer Level", fontsize=11)
    ax.set_xlim(0, 140)
    for bar, v in zip(bars2, vals2):
        ax.text(v+0.5, bar.get_y()+bar.get_height()/2, f"{v:.0f}s",
                va="center", color=TEXT, fontsize=10, fontweight="bold")
    ax.text(0.5, -0.18, "★ Significant (p=1.6×10⁻³⁷, r=−0.047)", transform=ax.transAxes,
            ha="center", color=SY, fontsize=8)

    # Mean attempts
    ax = axes[2]
    vals3 = [ss["school_year"]["attempts"]["mean"], ss["summer"]["attempts"]["mean"]]
    bars3 = ax.barh(labels, vals3, color=[SY, SU], height=0.5)
    ax.set_xlabel("Mean attempts per level", fontsize=10)
    ax.set_title("Mean Attempts\nPer Level", fontsize=11)
    ax.set_xlim(0, 10)
    for bar, v in zip(bars3, vals3):
        ax.text(v+0.05, bar.get_y()+bar.get_height()/2, f"{v:.2f}",
                va="center", color=TEXT, fontsize=10, fontweight="bold")
    ax.text(0.5, -0.18, "★ Significant (p=8.8×10⁻¹¹, r=−0.023)", transform=ax.transAxes,
            ha="center", color=SY, fontsize=8)

    style(fig, list(axes))
    fig.suptitle("RQ2 — School Year vs. Summer: Key Metrics", color=TEXT, fontsize=13, y=1.02)
    fig.tight_layout()
    return save(fig, "fig6_rq2_rates")

# ── Fig 7: Monthly time series ────────────────────────────────────────────────
def fig_monthly():
    ms = DATA["monthly_series"]
    entries = [(ym, d) for ym, d in sorted(ms.items()) if d["n"] > 1000]
    labels = [e[0] for e in entries]
    ns     = [e[1]["n"] for e in entries]
    srs    = [e[1]["success_rate"]*100 for e in entries]
    seasons = [e[1]["season"] for e in entries]
    times  = [e[1]["mean_time"] for e in entries]
    x = range(len(labels))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    # Volume bars
    bar_colors = [SU if s == "summer" else SY for s in seasons]
    ax1.bar(x, [n/1e6 for n in ns], color=bar_colors, alpha=0.8, edgecolor="none")
    ax1.set_ylabel("Records (millions)", fontsize=10)
    ax1.set_title("Monthly Activity Volume & Success Rate", fontsize=12)
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color=SY, label="School Year"),
                        Patch(color=SU, label="Summer")], fontsize=9, facecolor=PANEL, labelcolor=TEXT)

    # Success rate + time
    ax2_twin = ax2.twinx()
    ax2.plot(x, srs, "o-", color="#f59e0b", lw=2.5, ms=5, label="Success Rate %")
    ax2_twin.plot(x, times, "s--", color="#94a3b8", lw=1.5, ms=4, label="Mean Time (s)")
    ax2.set_ylabel("Success Rate (%)", fontsize=10, color="#f59e0b")
    ax2_twin.set_ylabel("Mean Time/Level (s)", fontsize=10, color=MUTED)
    ax2.set_ylim(6, 16)
    ax2_twin.set_ylim(100, 420)

    # Shade summer regions
    for i, s in enumerate(seasons):
        if s == "summer":
            ax1.axvspan(i-0.5, i+0.5, alpha=0.15, color=SU, zorder=0)
            ax2.axvspan(i-0.5, i+0.5, alpha=0.15, color=SU, zorder=0)

    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax2.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, loc="upper left")
    ax2_twin.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, loc="upper right")

    style(fig, [ax1, ax2])
    ax2_twin.tick_params(colors=MUTED, labelsize=9)
    ax2_twin.yaxis.label.set_color(MUTED)
    for spine in ax2_twin.spines.values():
        spine.set_edgecolor(BORDER)
    fig.tight_layout()
    return save(fig, "fig7_monthly")

# ── Fig 8: Month-of-year aggregated ──────────────────────────────────────────
def fig_month_of_year():
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    moy = DATA["month_of_year"]
    srs   = [moy[m]["success_rate"]*100 for m in months]
    times = [moy[m]["mean_time"] for m in months]
    seass = [moy[m]["season"] for m in months]
    x = range(12)

    fig, ax1 = plt.subplots(figsize=(12, 4.5))
    ax2 = ax1.twinx()

    for i, s in enumerate(seass):
        if s == "summer":
            ax1.axvspan(i-0.5, i+0.5, alpha=0.15, color=SU, zorder=0)

    ax1.plot(x, srs, "o-", color=SY, lw=2.5, ms=7, label="Success Rate %")
    ax2.plot(x, times, "s--", color="#f59e0b", lw=2, ms=6, label="Mean Time (s)", alpha=0.85)

    ax1.set_ylabel("Success Rate (%)", fontsize=10, color=SY)
    ax2.set_ylabel("Mean Time/Level (s)", fontsize=10, color="#f59e0b")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(months, fontsize=10)
    ax1.set_title("Month-of-Year: Success Rate & Avg. Time Spent (aggregated across years)", fontsize=12)
    ax1.set_ylim(8, 14)
    ax2.set_ylim(200, 380)

    ax1.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, loc="upper left")
    ax2.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT, loc="upper right")
    ax1.text(5.5, 8.4, "◀ Summer ▶", ha="center", color=SU, fontsize=9)

    style(fig, [ax1])
    ax2.tick_params(colors=MUTED, labelsize=9)
    ax2.yaxis.label.set_color(MUTED)
    for spine in ax2.spines.values():
        spine.set_edgecolor(BORDER)
    fig.tight_layout()
    return save(fig, "fig8_month_of_year")

# ── Fig 9: RQ2 Pass@k ────────────────────────────────────────────────────────
def fig_rq2_pak():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ks = list(range(1, 9))

    for ax, ctx, c, l in [(ax1,"school_year",SY,"School Year"),(ax2,"summer",SU,"Summer")]:
        emp  = [v*100 for v in DATA["season_stats"][ctx]["pass_at_k"]]
        base = [v*100 for v in DATA["season_stats"][ctx]["random_baseline"]]
        ax.plot(ks, emp,  "o-", color=c, lw=2.5, ms=6, label=f"{l} (empirical)")
        ax.plot(ks, base, "s--", color=c, lw=1.5, ms=4, alpha=0.7, label=f"{l} (random baseline)")
        ax.fill_between(ks, emp, base, alpha=0.1, color=c)
        ax.set_xlabel("k (max attempts allowed)", fontsize=10)
        ax.set_ylabel("P(success within k attempts) %", fontsize=10)
        ax.set_title(f"Pass@k — {l}", fontsize=11)
        ax.set_xticks(ks)
        ax.set_ylim(0, 100)
        ax.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT)

    style(fig, [ax1, ax2])
    fig.suptitle("RQ2 — MC Pass@k: School Year vs. Summer\n"
                 "(Note: summer pass@1 is lower partly due to more multi-attempt records)", color=TEXT, fontsize=12, y=1.03)
    fig.tight_layout()
    return save(fig, "fig9_rq2_pak")

# ── Run all ───────────────────────────────────────────────────────────────────
figs = {}
print("Generating figures …")
figs["heatmap"]     = fig_heatmap()
figs["temporal"]    = fig_temporal()
figs["rq1_rates"]   = fig_rq1_rates()
figs["rq1_pak"]     = fig_rq1_pak()
figs["hourly"]      = fig_hourly()
figs["rq2_rates"]   = fig_rq2_rates()
figs["monthly"]     = fig_monthly()
figs["month_of_year"] = fig_month_of_year()
figs["rq2_pak"]     = fig_rq2_pak()
print("\nAll figures saved to", FIG_DIR)
