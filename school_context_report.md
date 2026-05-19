# School Context & Student Performance
## Code.org CSD3 · 2023–2025 Dataset · Temporal Context Analysis

**Analysis date:** 2026-05-19  
**Total records:** 32,759,915  
**Dataset:** Code.org Computer Science Discoveries Unit 3 (CSD3)

---

## Table of Contents

1. [Methodology](#1-methodology)
2. [Temporal Structure of the Dataset](#2-temporal-structure-of-the-dataset)
3. [RQ1 — Time-of-Day Context: Classroom vs. Homework](#3-rq1--time-of-day-context-classroom-vs-homework)
4. [RQ2 — Seasonality: School Year vs. Summer](#4-rq2--seasonality-school-year-vs-summer)
5. [Statistical Test Summary](#5-statistical-test-summary)
6. [Discussion & Limitations](#6-discussion--limitations)

---

## 1. Methodology

### Research Questions

| | Question |
|---|---|
| **RQ1** | Do students engaging with CSD3 during school hours (classroom context) perform differently from students working after school (homework context)? |
| **RQ2** | Does student performance and engagement differ between the school year (Sep–May) and summer break (Jun–Aug)? |

### Context Definitions

**Time-of-Day (RQ1)** — based on UTC timestamps:

| Context | Definition | Rationale |
|---|---|---|
| **Classroom** | Weekday (Mon–Fri), hours 12–20 UTC | ≈ 7 am–3 pm EST / 4 am–noon PST — US school day |
| **Homework** | All other times | Weekday evenings, early mornings, all weekend |

**Seasonality (RQ2)**:

| Season | Months | Definition |
|---|---|---|
| **School Year** | Sep–Dec, Jan–May (months 1–5, 9–12) | US academic calendar |
| **Summer** | Jun–Aug (months 6–8) | US summer break |

### Sample Sizes

| Group | Records | MC Records | Unique Students |
|---|---|---|---|
| **Classroom** | 28,522,305 (87.1%) | 1,397,633 | 268,237 |
| **Homework** | 4,237,610 (12.9%) | 226,097 | 118,579 |
| **School Year** | 31,923,736 (97.4%) | 1,568,854 | 277,331 |
| **Summer** | 836,179 (2.6%) | 54,876 | 31,943 |

> A single student may appear in multiple groups (e.g., classroom on Tuesday and homework on Sunday).

### Success Definition

A level interaction is **successful** if `best_result ∈ {100, 101}` (codes for `all_pass` and `contained_level_result`). For multiple-choice (MC) levels, we also compute **pass@k**: the fraction of MC records where the student succeeded within k attempts.

### Statistical Framework

Seven hypotheses were tested (4 for RQ1, 3 for RQ2). A **Bonferroni correction** gives α* = 0.05 / 7 ≈ **0.0071**.

| Test type | Used for | Effect size metric |
|---|---|---|
| Two-proportion z-test | Success rate differences | Cohen's h |
| Mann–Whitney U (50k samples) | Attempts & time distributions | Rank-biserial r |
| Paired t-test across levels | Learning lift | Cohen's d |

---

## 2. Temporal Structure of the Dataset

![Activity heatmap](figures/fig1_heatmap.png)

![Temporal distributions](figures/fig2_temporal.png)

**Key observations:**
- **87.1%** of all records fall in the classroom window (weekdays 12–20 UTC). The data is overwhelmingly school-day driven.
- Weekend activity is minimal: Saturday (220,877) + Sunday (219,210) = just **1.3%** of records.
- The UTC peak at 13–18h on weekdays matches the Eastern Time school day (8 am–1 pm), confirming the classroom signal.
- Summer contributes only **2.6%** of total records, concentrated in August (likely pre-course preparation) and June.

---

## 3. RQ1 — Time-of-Day Context: Classroom vs. Homework

![RQ1 key metrics](figures/fig3_rq1_rates.png)

![Hourly success rate](figures/fig5_hourly.png)

### 3.1 First-Attempt Success Rate (H1a)

Classroom students answered MC questions correctly on their first try **38.9%** of the time, vs. **32.0%** for homework students — a **6.9 percentage point** advantage.

| Metric | Classroom | Homework | Δ |
|---|---|---|---|
| First-attempt success (MC) | **38.9%** | 32.0% | +6.9 pp |
| Overall level success (all types) | **10.7%** | 9.0% | +1.7 pp |
| Median time per level | **104 s** | 106 s | −2 s |
| Median attempts per level | 3 | 3 | 0 |
| Mean attempts | 7.67 | 8.36 | −0.69 |

> **Interpretation:** Classroom students come better prepared — they succeed more on first try — but do not work harder or longer afterward. The reattempt behavior is identical.

### 3.2 Attempts Distribution (H1b)

Both groups have the same median (3 attempts) and same interquartile range (1–8). The Mann–Whitney U test finds no significant difference (p = 0.39). Students do not make fewer or more total attempts in the classroom — they just start stronger.

### 3.3 Learning Lift at k=2 (H1c)

![RQ1 Pass@k](figures/fig4_rq1_pak.png)

The **learning lift** at k=2 is the ratio of empirical pass@2 to the random-monkey baseline (what you'd expect if students re-guessed randomly). A lift > 1 means students learned from their first attempt; lift < 1 means they did not.

- Classroom mean lift: **0.179**
- Homework mean lift: **0.185**
- Difference not significant: p = 0.15, Cohen's d = −0.33 (across 21 common MC levels)

**Crucially:** The empirical pass@k curves are nearly **flat above k=1** for both groups — the random baseline rises steeply while empirical success barely moves. Students who fail on attempt 1 almost never succeed on attempt 2. This is consistent with the "re-guessing is not learning" finding from prior MC reattempt research.

### 3.4 Time Spent (H1d)

The 2-second difference in median time (104s vs 106s) is statistically significant (p = 1.3×10⁻⁶) but the rank-biserial r = 0.018 is **negligible**. Classroom students are marginally faster, possibly due to teacher guidance reducing exploration time.

---

## 4. RQ2 — Seasonality: School Year vs. Summer

![RQ2 key metrics](figures/fig6_rq2_rates.png)

![Monthly time series](figures/fig7_monthly.png)

![Month-of-year](figures/fig8_month_of_year.png)

### 4.1 First-Attempt Success Rate (H2a)

School year students succeed on MC first attempts **38.1%** of the time vs. **33.7%** in summer — a **4.4 pp** gap (z = 42.5, p < 10⁻³⁰⁰, Cohen's h = 0.091).

| Metric | School Year | Summer | Δ |
|---|---|---|---|
| First-attempt success (MC) | **38.1%** | 33.7% | +4.4 pp |
| Overall level success | **10.5%** | 9.5% | +1.0 pp |
| Median time per level | **105 s** | 90 s | +15 s |
| Mean time per level | **231.8 s** | 208.7 s | +23.1 s |
| MC records on first attempt | **~83%** | ~45% | — |

### 4.2 The Summer MC Anomaly

The most striking finding is in **pass@k**:

![RQ2 Pass@k](figures/fig9_rq2_pak.png)

- School year pass@1 (fraction of all MC records that are first-attempt successes): **31.5%**
- Summer pass@1: **15.0%**

This **2× gap** is not explained by per-try ability alone (the conditional first-attempt rate is only 4.4 pp lower in summer). The key difference: in school year, ~83% of MC interactions are first-attempt records; in summer, only ~45% are. **Summer students retry MC questions far more often**, making the pool of MC records much richer in multi-attempt interactions.

**What this means:** Summer users behave more exploratorily — they try, fail, and try again. During the school year, most students attempt an MC question once and move on (whether they passed or failed).

### 4.3 Time Per Level (H2c)

Summer students spend significantly less time per level (median 90s vs 105s, p = 1.6×10⁻³⁷, r = −0.047). Combined with the more multi-attempt behavior, this suggests summer learners are engaging in shorter, more rapid-fire sessions rather than sustained focused work.

### 4.4 Monthly Pattern

Success rates are remarkably **stable across the school year** (~10–11%), with a modest dip in summer. August shows the lowest summer success rate (9.2%), consistent with self-directed pre-course learners encountering material cold. July shows an anomalous **11.8%** success rate — likely a small, self-selected population of motivated summer learners.

---

## 5. Statistical Test Summary

| Hypothesis | Question | Test | Statistic | p-value | Effect Size | Significant? |
|---|---|---|---|---|---|---|
| **H1a** | First-attempt success: classroom vs. homework | Two-proportion z-test | z = 140.97 | < 10⁻³⁰⁰ | Cohen's h = 0.143 (small) | ★ Yes |
| **H1b** | Attempts distribution: classroom vs. homework | Mann–Whitney U | U = 1.25×10⁹ | p = 0.3899 | r = 0.003 (negligible) | No |
| **H1c** | Learning lift@2: classroom vs. homework | Paired t-test (21 levels) | t = −1.511 | p = 0.1463 | Cohen's d = −0.330 | No |
| **H1d** | Time per level: classroom vs. homework | Mann–Whitney U | U = 1.23×10⁹ | p = 1.3×10⁻⁶ | r = 0.018 (negligible) | ★ Yes |
| **H2a** | First-attempt success: school year vs. summer | Two-proportion z-test | z = 42.55 | < 10⁻³⁰⁰ | Cohen's h = 0.091 (small) | ★ Yes |
| **H2b** | Attempts: school year vs. summer | Mann–Whitney U | U = 1.28×10⁹ | p = 8.8×10⁻¹¹ | r = −0.023 (small) | ★ Yes |
| **H2c** | Time per level: school year vs. summer | Mann–Whitney U | U = 1.31×10⁹ | p = 1.6×10⁻³⁷ | r = −0.047 (small) | ★ Yes |

> **Bonferroni-corrected threshold:** α* = 0.05 / 7 = **0.0071**
>
> 5 of 7 hypotheses are significant. The non-significant results (H1b, H1c) are the most actionable: *classroom and homework students do not differ in how hard they try or how much they learn from failure*.

---

## 6. Discussion & Limitations

### What differs between classroom and homework?

Classroom students succeed on MC first attempts **6.9 pp more often** — a small but consistent effect at this scale. Yet the number of attempts is statistically indistinguishable and learning lift does not differ. This pattern is consistent with **teacher-mediated instruction providing better pre-attempt scaffolding**: students in class come more prepared, not more persistent or more capable of correcting errors mid-attempt.

The time difference (2 s median) is significant only because of the massive sample size. It is practically meaningless.

### What changes in summer?

Summer represents a qualitatively different engagement mode:
- **Less time per session** (90s vs 105s median) — shorter, more rapid interactions
- **More reattempts on MC questions** (~45% first-attempt records vs ~83%) — more exploratory
- **Lower first-attempt success** (33.7% vs 38.1%) — possibly reflecting self-directed learners without instructional support

The summer users are likely a **self-selected, more motivated population** (voluntarily engaging without class requirements), which may suppress how large the performance gap would otherwise be.

### The pass@k finding

Across all groups, the empirical pass@k curve is nearly flat above k=1. Students who fail on their first MC attempt almost never improve on subsequent attempts — the random-monkey baseline (which assumes independent re-guessing) rises far faster than the observed data. This reinforces the value of getting MC questions right the first time via proper preparation.

### Limitations

1. **Timezone confound:** All timestamps are UTC. West Coast (PST) students in the 12–15 UTC window are counted as "classroom" but may be working at 4–7 am. The classroom window is calibrated for Eastern Time.
2. **Ecological design:** The classroom/homework split is inferred from timestamps, not experimental. Unmeasured confounders (teacher quality, prior knowledge, device access) likely explain part of the effect.
3. **Non-independence:** A single student can appear in multiple groups on different days.
4. **Summer selection bias:** Summer users may be disproportionately motivated self-learners. The lower success rate may understate the true summer deficit for a representative population.
5. **Level-type composition:** Different level types (Applab, Multi, etc.) may be emphasized at different times of year, confounding seasonal comparisons.

---

*Analysis: Code.org CSD3 2023–2025 · 32,759,915 records · Generated 2026-05-19*
