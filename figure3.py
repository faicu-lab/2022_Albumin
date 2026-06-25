#!/usr/bin/env python3
"""=====================================================================
 FIGURE 3 (combined, RevMan style) — Clinical outcomes (RCTs)
   ONE figure, two stacked panels:
     (a) Short-term mortality   (b) Renal replacement therapy
   -> "Figure 3 - Clinical outcomes (RCT).png"
=====================================================================

RevMan-style column layout (matches the requested example):
  Study | Albumin Events/Total | Control Events/Total | Weight | RR[95%CI] | Year
  + forest panel + Total(95%CI) diamond + Total-events + heterogeneity + Z-test.

Run:  python3 figure3_revman.py
"""
import os, sys, math, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OUT)
from io_workbook import pooled_ci

STUDY_C = "#2b6cb0"   # study marker (blue)
DIA_C = "#c0392b"     # pooled diamond (red)
CTRL_C = "#555555"
TXT = "#000000"

# ---------------- data (label, alb events, alb N, control events, control N) ----------------
MORTALITY = [
   ("Rackow 1983 (mixed shock, 5%, in-hosp)",      6, 9,   6, 8),
   ("SAFE 2004 (mixed ICU, 4%, 28d)",            726, 3473, 729, 3460),
   ("Cooper 2006 (burns, 5%, 28d)",                3, 19,  1, 23),
   ("ALBIOS 2014 (sepsis, 20%, 28d)",            285, 895, 288, 900),
   ("Kakaei 2017 (severe sepsis, 20%, 28d)",       1, 10,  3, 10),
   ("Park/RASP 2019 (cancer sepsis, 4%, 28d)",    96, 180, 83, 180),
   ("HAS-FLAIR II 2024 (cardiac sx, 20%, 30d)",    2, 233, 3, 230),
   ("ICARUS-ED 2025 ICU-subgrp (sepsis, 20%, 30d)",10, 50, 6, 51),
   ("ABRUPT2 2026 (severe burns, 5%, 28d)",        7, 48, 15, 51),
   ("Sakr/ARISS 2026 (septic shock, 20%, 28d)",   66, 213, 80, 210),
]
RRT = [
   ("SAFE 2004 sepsis-subgrp (4%)",        113, 603, 112, 615),
   ("Skhirtladze 2014 (cardiac sx, 5%)",     2, 76,   0, 79),
   ("ALBIOS 2014 (sepsis, 20%)*",          222, 903, 194, 907),
   ("Park/RASP 2019 (cancer sepsis, 4%)*",  16, 180,  12, 180),
   ("HAS-FLAIR II 2024 substudy (20%)",      3, 224,   3, 228),
   ("ICARUS-ED 2025 ICU-subgrp (20%)",       6, 50,    4, 51),
]


def _betacf(a, b, x):
    FPMIN = 1e-300; qab = a + b; qap = a + 1.0; qam = a - 1.0; c = 1.0; d = 1.0 - qab * x / qap
    if abs(d) < FPMIN: d = FPMIN
    d = 1.0 / d; h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2)); d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)); d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1.0) < 1e-12: break
    return h


def _betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lb)
    return bt * _betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _pval(z, k, method):
    """Two-sided p-value for the pooled effect: t_(k-1) under HKSJ, else standard normal."""
    if method == "HKSJ" and k > 2:
        df = k - 1
        return _betai(df / 2.0, 0.5, df / (df + z * z))
    return math.erfc(abs(z) / math.sqrt(2.0))


def _chi2_sf(x, df):
    if x <= 0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    if df == 2:
        return math.exp(-x / 2.0)
    if df == 3:
        return math.erfc(math.sqrt(x / 2.0)) + math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)
    sf = _chi2_sf(x, df - 2)
    return sf + (x / 2.0) ** ((df - 2) / 2.0) * math.exp(-x / 2.0) / math.gamma(df / 2.0)


def _year(lab):
    m = re.search(r"(?:19|20)\d{2}", lab)
    return m.group(0) if m else ""


def _prep(studies):
    """Return (rows, pooled). Continuity 0.5 only for single-zero cells; both-zero = non-estimable."""
    rows, ys, vs = [], [], []
    for lab, a, n1, c, n2 in studies:
        r = dict(lab=lab, a=a, n1=n1, c=c, n2=n2, est=None)
        if a == 0 and c == 0:
            ys.append(None); vs.append(None)
        else:
            a2, c2, n1b, n2b = (a + 0.5, c + 0.5, n1 + 1, n2 + 1) if (a == 0 or c == 0) else (a, c, n1, n2)
            y = math.log((a2 / n1b) / (c2 / n2b)); v = 1/a2 - 1/n1b + 1/c2 - 1/n2b
            r["y"] = y; r["v"] = v
            ys.append(y); vs.append(v)
        rows.append(r)

    eys = np.array([y for y in ys if y is not None])
    evs = np.array([v for v in vs if v is not None])
    ci = pooled_ci(eys, evs)
    wr = 1.0 / (evs + ci["tau2"]); wsum = wr.sum()
    j = 0
    for r in rows:
        if r.get("y") is None:
            r["w"] = None
            continue
        se = math.sqrt(r["v"])
        r["w"] = wr[j] / wsum
        r["est"] = math.exp(r["y"]); r["lo"] = math.exp(r["y"] - 1.96*se); r["hi"] = math.exp(r["y"] + 1.96*se)
        j += 1

    Z = ci["pe"] / ci["se"]; df = ci["k"] - 1
    pooled = dict(rr=math.exp(ci["pe"]), lo=math.exp(ci["lo"]), hi=math.exp(ci["hi"]),
                  I2=ci["I2"], tau2=ci["tau2"], Q=ci["Q"], df=df, pQ=_chi2_sf(ci["Q"], df),
                  Z=Z, p=_pval(Z, ci["k"], ci["method"]), method=ci["method"], k=ci["k"],
                  a=sum(r["a"] for r in rows), n1=sum(r["n1"] for r in rows),
                  c=sum(r["c"] for r in rows), n2=sum(r["n2"] for r in rows))
    return rows, pooled


# column x-positions in yaxis-transform fraction (0..1 spans the plot area)
COL = dict(study=-1.22, ae=-0.55, at=-0.445, ce=-0.305, ct=-0.20, w=-0.065, rr=1.03, yr=1.50)


def _draw_panel(ax, tag, studies, title, xlim, arm=("Albumin", "Crystalloids")):
    rows, P = _prep(studies)
    n = len(rows)
    xmin, xmax = xlim
    yt = ax.get_yaxis_transform()
    ax.set_xscale("log"); ax.set_xlim(xmin, xmax)

    def col(x, y, s, ha="right", bold=False, color=TXT, size=8.4):
        ax.text(x, y, s, transform=yt, va="center", ha=ha, color=color,
                family="monospace", fontsize=size, fontweight=("bold" if bold else "normal"))

    # ---- header row ----
    yh = n + 1.15
    ax.text(COL["study"], yh, "Study or subgroup", transform=yt, va="center", ha="left",
            fontsize=8.6, fontweight="bold")
    for key, txt in [("ae", "Events"), ("at", "Total"), ("ce", "Events"), ("ct", "Total"),
                     ("w", "Weight"), ("yr", "Year")]:
        col(COL[key], yh, txt, bold=True)
    ax.text(COL["rr"], yh, "Risk ratio [95% CI]", transform=yt, va="center", ha="left",
            fontsize=8.6, fontweight="bold")
    # arm super-headers
    ax.text((COL["ae"] + COL["at"]) / 2, n + 1.78, arm[0], transform=yt, ha="center",
            fontsize=8.8, fontweight="bold", color=STUDY_C)
    ax.text((COL["ce"] + COL["ct"]) / 2, n + 1.78, arm[1], transform=yt, ha="center",
            fontsize=8.8, fontweight="bold", color=CTRL_C)
    ax.plot([COL["ae"] - 0.045, COL["at"] + 0.03], [n + 1.52, n + 1.52], transform=yt,
            color=STUDY_C, lw=0.8, clip_on=False)
    ax.plot([COL["ce"] - 0.045, COL["ct"] + 0.03], [n + 1.52, n + 1.52], transform=yt,
            color=CTRL_C, lw=0.8, clip_on=False)

    tailL, tailR = xmin * 1.6, xmax / 1.6
    # ---- study rows ----
    for r, y in zip(rows, range(n, 0, -1)):
        ax.text(COL["study"], y, r["lab"], transform=yt, va="center", ha="left", fontsize=7.9)
        col(COL["ae"], y, str(r["a"])); col(COL["at"], y, str(r["n1"]))
        col(COL["ce"], y, str(r["c"])); col(COL["ct"], y, str(r["n2"]))
        col(COL["yr"], y, _year(r["lab"]))
        if r["est"] is None:
            col(COL["w"], y, "—"); col(COL["rr"], y, "Not estimable", ha="left")
            continue
        col(COL["w"], y, f"{r['w']*100:.1f}%")
        col(COL["rr"], y, f"{r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]", ha="left")
        lo, hi, est, wt = r["lo"], r["hi"], r["est"], r["w"]
        clo, chi = max(lo, xmin), min(hi, xmax)
        if chi > clo:
            ax.plot([clo, chi], [y, y], '-', color="#333", lw=1.3, zorder=2, clip_on=True)
        for cond, tip, tail in [(lo < xmin, xmin, tailL), (hi > xmax, xmax, tailR)]:
            if cond:
                ax.annotate("", xy=(tip, y), xytext=(tail, y),
                            arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
        if xmin <= est <= xmax:
            ax.plot(est, y, 's', color=STUDY_C, ms=4 + 20 * wt, zorder=3)

    # ---- pooled diamond row (y=0) ----
    yd = 0.0
    ax.text(COL["study"], yd, "Total (95% CI)", transform=yt, va="center", ha="left",
            fontsize=8.5, fontweight="bold", color=DIA_C)
    col(COL["at"], yd, str(P["n1"]), bold=True, color=DIA_C)
    col(COL["ct"], yd, str(P["n2"]), bold=True, color=DIA_C)
    col(COL["w"], yd, "100.0%", bold=True, color=DIA_C)
    col(COL["rr"], yd, f"{P['rr']:.2f} [{P['lo']:.2f}, {P['hi']:.2f}]", ha="left", bold=True, color=DIA_C)
    dlo, dhi = max(P["lo"], xmin), min(P["hi"], xmax)
    ax.add_patch(plt.Polygon([[dlo, yd], [P["rr"], yd + 0.34], [dhi, yd], [P["rr"], yd - 0.34]],
                 closed=True, color=DIA_C, zorder=4, clip_on=True))
    # total events
    yte = -0.95
    ax.text(COL["study"], yte, "Total events", transform=yt, va="center", ha="left", fontsize=8.0)
    col(COL["ae"], yte, str(P["a"])); col(COL["ce"], yte, str(P["c"]))
    # heterogeneity + overall-effect footers
    tau = f"Tau² = {P['tau2']:.3f}" if P['tau2'] else "Tau² = 0.00"
    het = (f"Heterogeneity: {tau}; Chi² = {P['Q']:.2f}, df = {P['df']} "
           f"(P = {P['pQ']:.2f}); I² = {P['I2']:.0f}%")
    eff = f"Test for overall effect: Z = {abs(P['Z']):.2f} (P = {P['p']:.2f})   · CI method: {P['method']}"
    ax.text(COL["study"], -1.85, het, transform=yt, va="center", ha="left", fontsize=7.6, color="#444")
    ax.text(COL["study"], -2.6, eff, transform=yt, va="center", ha="left", fontsize=7.6, color="#444")

    # ---- axis cosmetics ----
    ax.axvline(1.0, color="#888", ls="--", lw=1, zorder=1)
    ax.set_ylim(-3.2, n + 2.3); ax.set_yticks([])
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 10])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10"], fontsize=8)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"({tag})  {title}", fontsize=10.5, fontweight="bold", loc="left")
    # favours labels under the plot, symmetric about the null line (RR=1).
    # transform=yt => x is in AXES fraction (0..1); compute the null's fraction.
    null_frac = (math.log10(1.0) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin))
    ax.text(null_frac - 0.20, -3.05, "← favours albumin", transform=yt, ha="center",
            fontsize=7.8, style="italic", color=STUDY_C)
    ax.text(null_frac + 0.20, -3.05, "favours control →", transform=yt, ha="center",
            fontsize=7.8, style="italic", color=CTRL_C)
    return P


def main():
    fig = plt.figure(figsize=(15.2, 13.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[len(MORTALITY) + 6, len(RRT) + 6], hspace=0.30)
    axa = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1])
    fig.subplots_adjust(left=0.43, right=0.71, top=0.94, bottom=0.04)

    Pa = _draw_panel(axa, "a", MORTALITY, "Short-term mortality — albumin vs crystalloid (RCTs)", (0.06, 6))
    Pb = _draw_panel(axb, "b", RRT, "Renal replacement therapy — albumin vs crystalloid (RCTs)", (0.1, 10))
    out = os.path.join(OUT, "Figure 3 - Clinical outcomes (RCT).png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"wrote {out}")
    print(f"  (a) mortality RR {Pa['rr']:.2f} [{Pa['lo']:.2f},{Pa['hi']:.2f}] {Pa['method']} I2={Pa['I2']:.0f}% k={Pa['k']}")
    print(f"  (b) RRT       RR {Pb['rr']:.2f} [{Pb['lo']:.2f},{Pb['hi']:.2f}] {Pb['method']} I2={Pb['I2']:.0f}% k={Pb['k']}")


if __name__ == "__main__":
    main()
