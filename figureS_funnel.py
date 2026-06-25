#!/usr/bin/env python3
"""=====================================================================
 SUPPLEMENTAL FIGURE S3 — funnel plots for the principal outcomes
   -> "Figure S3 - Funnel plots.png"  (three panels)
       (a) total 24h fluid input     (k=6)   — k<10, visual only
       (b) 24h cumulative fluid balance (k=8)— k<10, visual only
       (c) short-term mortality      (k=10)  — Egger test reportable
                                              (Skhirtladze & ALBICS excluded: 90-day only, no 28/30d)
=====================================================================

Mortality (k=10 >= 10) supports a formal small-study asymmetry test (Egger's
regression, annotated in the panel title). The two fluid outcomes have k < 10,
the Cochrane threshold below which Egger/Begg are underpowered — so those panels
are for VISUAL inspection only, with an explicit caveat. Centre line = pooled
estimate (DerSimonian-Laird); pseudo-95% CI funnel drawn around it. Study numbers
are transcribed identically to figure2_fluid.py / figure3_outcomes.py.

Run:  python3 figureS_funnel.py
"""
import os, sys
OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OUT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io_workbook import dl_pool


def med(m, q1, q3, n):
    return (float(m), (float(q3) - float(q1)) / 1.35, int(n))


# ---- (a) short-term mortality (10 trials; Skhirtladze & ALBICS excluded — 90-day only) ----
MORT = [
    ("SAFE 2004",            726, 3473, 729, 3460),
    ("ALBIOS 2014",          285,  895, 288,  900),
    ("Park/RASP 2019",        96,  180,  83,  180),
    ("Kakaei 2017",            1,   10,   3,   10),
    ("Cooper/ALBUR 2006",      3,   19,   1,   23),
    ("Rackow 1983",            6,    9,   6,    8),
    ("HAS-FLAIR II 2024",      2,  233,   3,  230),
    ("Sakr/ARISS 2026",       66,  213,  80,  210),
    ("ICARUS-ED 2025",        10,   50,   6,   51),
    ("ABRUPT2 2026",           7,   48,  15,   51),
]
# ---- (b) total fluid input (6 trials) ----
FLUID_INPUT = [
    ("Rackow 1983",          (4702.6,1359,9),         (10287.2,5866,8)),
    ("ALBIOS 2014",          med(4300,3100,5600,841), med(4250,3100,5767,844)),
    ("Park/RASP 2019",       med(2965,2360,3608,180), med(2850,2260,3337,180)),
    ("ICARUS-ED 2025",       med(3650,2750,4900,50),  med(4750,4000,5500,51)),
    ("ABRUPT2 2026",         (14624,6741,48),         (18823,7993,51)),
    ("Sakr/ARISS 2026",      med(3796,2764,5317,222), med(4314,3046,6677,218)),
]
# ---- (c) 24h cumulative fluid balance (8 trials) ----
FLUID_BALANCE = [
    ("Rackow 1983",          (2500.7,1704,9),               (8566.5,6300,8)),
    ("SAFE 2004",            (1543.6,1619.7,3363),          (1990.5,2061.7,3382)),
    ("ALBIOS 2014",          (1229,(2379-168)/1.35,840),    (1504,(3073-201)/1.35,844)),
    ("Skhirtladze 2014",     (6228,2456,76),                (8336,2810,79)),
    ("Park/RASP 2019",       (1510,(2100-1120)/1.35,180),   (1500,(1979-987)/1.35,180)),
    ("Pesonen/ALBICS 2022",  (4001,1357,693),               (5278,1605,693)),
    ("Cusack 2025",          (2033,1670,50),                (2626,2485,50)),
    ("Sakr/ARISS 2026",      (1365,(2877-220)/1.35,222),    (1666,(4198-453)/1.35,218)),
]


def rr_stats(a, n1, c, n2):
    a2, c2, n1b, n2b = a, c, n1, n2
    if a == 0 or c == 0 or a == n1 or c == n2:
        a2, c2 = a + 0.5, c + 0.5
        n1b, n2b = n1 + 1, n2 + 1
    return np.log((a2 / n1b) / (c2 / n2b)), 1 / a2 - 1 / n1b + 1 / c2 - 1 / n2b


def md_stats(rows):
    ys, vs, labels = [], [], []
    for lab, (m1, s1, n1), (m2, s2, n2) in rows:
        ys.append(m1 - m2); vs.append(s1 * s1 / n1 + s2 * s2 / n2); labels.append(lab)
    return np.array(ys), np.array(vs), labels


def egger_regression(ys, vs):
    """Egger's test: regress standard-normal deviate on precision; intercept test."""
    ses = np.sqrt(vs); snd = ys / ses; prec = 1.0 / ses
    n = len(ys); X = np.column_stack([np.ones(n), prec])
    beta, *_ = np.linalg.lstsq(X, snd, rcond=None)
    resid = snd - X @ beta
    sigma2 = (resid @ resid) / (n - 2)
    se_int = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[0, 0])
    t = beta[0] / se_int
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    return beta[0], se_int, t, p


def _panel(ax, ys, vs, labels, kind, panel_title, egger=None):
    pe = dl_pool(ys, vs)[0]
    ses = np.sqrt(vs)
    se_grid = np.linspace(0.01, max(ses) * 1.15, 100)
    ax.fill_betweenx(se_grid, pe - 1.96 * se_grid, pe + 1.96 * se_grid,
                     color="#a0c8e8", alpha=0.18, label="95% pseudo-CI (centred on pool)")
    ax.plot(pe - 1.96 * se_grid, se_grid, "-", color="#888", lw=1)
    ax.plot(pe + 1.96 * se_grid, se_grid, "-", color="#888", lw=1)
    pe_lab = (f"Pooled log-RR = {pe:.3f}" if kind == "rr" else f"Pooled MD = {pe:.0f} mL")
    ax.axvline(pe, color="#888", ls="--", lw=1, label=pe_lab)
    ax.axvline(0, color="#cc4444", ls=":", lw=1,
               label=("Null (RR = 1)" if kind == "rr" else "Null (MD = 0)"))
    for lab, y, se in zip(labels, ys, ses):
        ax.plot(y, se, "o", color="#2b6cb0", ms=7.5, zorder=3)
        ax.annotate(lab, (y, se), xytext=(5, -3), textcoords="offset points",
                    fontsize=7.0, color="#1a1a1a")
    ax.invert_yaxis()
    ax.set_xlabel("log Risk Ratio (albumin / control)" if kind == "rr"
                  else "Mean difference (albumin − control), mL", fontsize=9.3)
    ax.set_ylabel("Standard error", fontsize=9.3)
    k = len(ys)
    title = f"{panel_title} (RCTs, k={k})"
    if egger is not None:
        title += f"\nEgger intercept {egger[0]:+.2f} (SE {egger[1]:.2f}), p = {egger[3]:.3f}"
    ax.set_title(title, fontsize=10.0, fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")
    print(f"  {panel_title}: pooled {'logRR' if kind=='rr' else 'MD'}={pe:.3f} k={k}"
          + (f" Egger p={egger[3]:.3f}" if egger else ""))


def main():
    # mortality
    ym, vm = [], []
    for lab, a, n1, c, n2 in MORT:
        y, v = rr_stats(a, n1, c, n2); ym.append(y); vm.append(v)
    ym = np.array(ym); vm = np.array(vm)
    egg = egger_regression(ym, vm)
    yi, vi, li = md_stats(FLUID_INPUT)
    yb, vb, lb = md_stats(FLUID_BALANCE)

    fig, axes = plt.subplots(1, 3, figsize=(20.0, 6.6))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.17, wspace=0.20)
    _panel(axes[0], yi, vi, li, "md", "(a) Total 24h fluid input")
    _panel(axes[1], yb, vb, lb, "md", "(b) 24h cumulative fluid balance")
    _panel(axes[2], ym, vm, [m[0] for m in MORT], "rr", "(c) Short-term mortality", egger=egg)
    fig.suptitle("Figure S3. Funnel plots for the principal outcomes — albumin vs crystalloid",
                 fontsize=12, fontweight="bold", x=0.055, ha="left")
    fig.text(0.5, 0.035,
             "Egger's test is reported for mortality (k=10). The two fluid outcomes have k < 10 — formal "
             "tests for funnel asymmetry (Egger, Begg) are underpowered per the Cochrane Handbook; visual inspection only.",
             ha="center", fontsize=8, color="#aa3333", style="italic")
    fname = "Figure S3 - Funnel plots.png"
    plt.savefig(os.path.join(OUT, fname), dpi=145, bbox_inches="tight")
    plt.close()
    print(f"  wrote {fname}")


if __name__ == "__main__":
    main()
