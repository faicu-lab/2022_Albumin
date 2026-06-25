#!/usr/bin/env python3
"""=====================================================================
 FIGURE 2 (combined, RevMan style) — Fluid outcomes (RCTs)
   ONE figure, two stacked panels:
     (a) Fluid input at 24h / resuscitation (subgrouped by measure type)
     (b) 24h cumulative fluid balance (single pool)
   -> "Figure 2 - Fluid outcomes (RCT).png"
=====================================================================

Panel (a) keeps the two measure-type subgroups (total fluid input vs
study/resuscitation-fluid volume) — one diamond each, NOT pooled across,
exactly as figure2_fluid.py. median[IQR] -> mean=median, SD=(Q3-Q1)/1.35.
Pooling = io_workbook.pooled_ci (Cochrane conditional HKSJ).

Run:  python3 figure2_revman.py
"""
import os, sys, math, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OUT)
from io_workbook import pooled_ci

STUDY_C = "#2b6cb0"; DIA_C = "#c0392b"; CTRL_C = "#555555"; TXT = "#000000"


def med(m, q1, q3, n):
    return (float(m), (q3 - q1) / 1.35, int(n))


# ---------------- data ----------------
# panel (a): {subgroup: [(label, (m,sd,n) albumin, (m,sd,n) control)]}
FLUID_INPUT = {
 "Total fluid input (all fluids)": [
   ("Rackow 1983 (mixed shock, 5%)",            (4702.6, 1359, 9),       (10287.2, 5866, 8)),
   ("ALBIOS 2014 (sepsis, 20%)",                med(4300,3100,5600,841), med(4250,3100,5767,844)),
   ("Park/RASP 2019 (cancer sepsis, 4%)",       med(2965,2360,3608,180), med(2850,2260,3337,180)),
   ("ICARUS-ED 2025 ICU-subgrp (sepsis, 20%)",  med(3650,2750,4900,50),  med(4750,4000,5500,51)),
   ("ABRUPT2 2026 (severe burns, 5%)",          (14624, 6741, 48),       (18823, 7993, 51)),
   ("Sakr/ARISS 2026 (sepsis, 20%)",            med(3796,2764,5317,222), med(4314,3046,6677,218)),
 ],
 "Study / resuscitation-fluid volume only": [
   ("SAFE 2004 (mixed ICU, 4%)",                (1183.9, 973.6, 3410),   (1565.3, 1536.1, 3418)),
   ("Skhirtladze 2014 (cardiac sx, 5%)",        med(3250,2750,3750,76),  med(3500,3000,4000,79)),
   ("Pesonen/ALBICS 2022 (cardiac sx, 4%)",     med(2150,1598,2700,693), med(3298,2669,3500,693)),
 ],
}
# panel (b): single pool [(label, (m,sd,n) alb, (m,sd,n) ctrl)]
FLUID_BALANCE = [
   ("Rackow 1983 (mixed shock, 5%)",       (2500.7, 1704, 9),               (8566.5, 6300, 8)),
   ("SAFE 2004 (mixed ICU, 4%)",           (1543.6, 1619.7, 3363),          (1990.5, 2061.7, 3382)),
   ("ALBIOS 2014 (sepsis, 20%)",           (1229, (2379-168)/1.35, 840),    (1504, (3073-201)/1.35, 844)),
   ("Skhirtladze 2014 (cardiac sx, 5%)",   (6228, 2456, 76),                (8336, 2810, 79)),
   ("Park/RASP 2019 (cancer sepsis, 4%)",  (1510, (2100-1120)/1.35, 180),   (1500, (1979-987)/1.35, 180)),
   ("Pesonen/ALBICS 2022 (cardiac sx, 4%)",(4001, 1357, 693),               (5278, 1605, 693)),
   ("Cusack 2025 (septic shock, 20%)",     (2033, 1670, 50),                (2626, 2485, 50)),
   ("Sakr/ARISS 2026 (sepsis, 20%)",       (1365, (2877-220)/1.35, 222),    (1666, (4198-453)/1.35, 218)),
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
    rows, ys, vs = [], [], []
    for lab, (m1, s1, n1), (m2, s2, n2) in studies:
        md = m1 - m2; v = s1*s1/n1 + s2*s2/n2
        rows.append(dict(lab=lab, m1=m1, s1=s1, n1=n1, m2=m2, s2=s2, n2=n2, md=md, v=v))
        ys.append(md); vs.append(v)
    ci = pooled_ci(np.array(ys), np.array(vs))
    wr = 1.0 / (np.array(vs) + ci["tau2"]); wsum = wr.sum()
    for r, w in zip(rows, wr):
        se = math.sqrt(r["v"]); r["w"] = w / wsum
        r["lo"] = r["md"] - 1.96*se; r["hi"] = r["md"] + 1.96*se
    Z = ci["pe"] / ci["se"]; df = ci["k"] - 1
    pooled = dict(md=ci["pe"], lo=ci["lo"], hi=ci["hi"], I2=ci["I2"], tau2=ci["tau2"],
                  Q=ci["Q"], df=df, pQ=_chi2_sf(ci["Q"], df), Z=Z, p=_pval(Z, ci["k"], ci["method"]),
                  method=ci["method"], k=ci["k"],
                  n1=sum(r["n1"] for r in rows), n2=sum(r["n2"] for r in rows))
    return rows, pooled


# column x-positions (axes fraction via yaxis transform)
COL = dict(study=-1.78, amsd=-1.02, at=-0.82, cmsd=-0.50, ct=-0.30, w=-0.06, md=1.03, yr=1.42)


def _draw_panel(ax, tag, blocks, title, xlim, single, arm=("Albumin", "Crystalloids"), note=None):
    """blocks: list of (subgroup_label_or_None, studies). single=True -> 'Total', else 'Subtotal'."""
    xmin, xmax = xlim
    yt = ax.get_yaxis_transform()
    ax.set_xlim(xmin, xmax)

    # build layout entries -> count rows for y placement
    layout = []
    pools = []
    for sub, studies in blocks:
        rows, P = _prep(studies); pools.append(P)
        if sub is not None:
            layout.append(("subhead", sub))
        for r in rows:
            layout.append(("study", r))
        layout.append(("diamond", sub, P))
        layout.append(("foot", P))
        layout.append(("gap",))
    n = len(layout)

    def col(x, y, s, ha="right", bold=False, color=TXT, size=7.7):
        ax.text(x, y, s, transform=yt, va="center", ha=ha, color=color,
                family="monospace", fontsize=size, fontweight=("bold" if bold else "normal"))

    # header
    yh = n + 1.1
    ax.text(COL["study"], yh, "Study or subgroup", transform=yt, va="center", ha="left",
            fontsize=8.4, fontweight="bold")
    for key, txt in [("amsd", "Mean (SD)"), ("at", "Total"), ("cmsd", "Mean (SD)"),
                     ("ct", "Total"), ("w", "Weight"), ("yr", "Year")]:
        col(COL[key], yh, txt, bold=True, size=8.0)
    ax.text(COL["md"], yh, "MD [95% CI]", transform=yt, va="center", ha="left",
            fontsize=8.4, fontweight="bold")
    ax.text((COL["amsd"] + COL["at"]) / 2, n + 1.7, arm[0], transform=yt, ha="center",
            fontsize=8.6, fontweight="bold", color=STUDY_C)
    ax.text((COL["cmsd"] + COL["ct"]) / 2, n + 1.7, arm[1], transform=yt, ha="center",
            fontsize=8.6, fontweight="bold", color=CTRL_C)
    ax.plot([COL["amsd"] - 0.16, COL["at"] + 0.03], [n + 1.45, n + 1.45], transform=yt,
            color=STUDY_C, lw=0.8, clip_on=False)
    ax.plot([COL["cmsd"] - 0.16, COL["ct"] + 0.03], [n + 1.45, n + 1.45], transform=yt,
            color=CTRL_C, lw=0.8, clip_on=False)

    span = xmax - xmin
    for i, item in enumerate(layout):
        y = n - i; t = item[0]
        if t == "subhead":
            ax.text(COL["study"], y, item[1], transform=yt, va="center", ha="left",
                    fontsize=8.2, fontweight="bold", color="#1a1a1a")
        elif t == "study":
            r = item[1]
            ax.text(COL["study"], y, r["lab"], transform=yt, va="center", ha="left", fontsize=7.4)
            col(COL["amsd"], y, f"{r['m1']:.0f} ({r['s1']:.0f})")
            col(COL["at"], y, str(r["n1"]))
            col(COL["cmsd"], y, f"{r['m2']:.0f} ({r['s2']:.0f})")
            col(COL["ct"], y, str(r["n2"]))
            col(COL["w"], y, f"{r['w']*100:.1f}%")
            col(COL["md"], y, f"{r['md']:+.0f} [{r['lo']:.0f}, {r['hi']:.0f}]", ha="left")
            col(COL["yr"], y, _year(r["lab"]))
            lo, hi, md, wt = r["lo"], r["hi"], r["md"], r["w"]
            clo, chi = max(lo, xmin), min(hi, xmax)
            if chi > clo:
                ax.plot([clo, chi], [y, y], '-', color="#333", lw=1.3, zorder=2, clip_on=True)
            for cond, tip in [(lo < xmin, xmin), (hi > xmax, xmax)]:
                if cond:
                    tail = tip + (span*0.05 if tip == xmin else -span*0.05)
                    ax.annotate("", xy=(tip, y), xytext=(tail, y),
                                arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
            if xmin <= md <= xmax:
                ax.plot(md, y, 's', color=STUDY_C, ms=4 + 18*wt, zorder=3)
        elif t == "diamond":
            sub, P = item[1], item[2]
            lab = "Total (95% CI)" if single else f"Subtotal (95% CI)"
            ax.text(COL["study"], y, lab, transform=yt, va="center", ha="left",
                    fontsize=8.1, fontweight="bold", color=DIA_C)
            col(COL["at"], y, str(P["n1"]), bold=True, color=DIA_C)
            col(COL["ct"], y, str(P["n2"]), bold=True, color=DIA_C)
            col(COL["w"], y, "100.0%", bold=True, color=DIA_C)
            col(COL["md"], y, f"{P['md']:+.0f} [{P['lo']:.0f}, {P['hi']:.0f}]", ha="left",
                bold=True, color=DIA_C)
            dlo, dhi = max(P["lo"], xmin), min(P["hi"], xmax)
            ax.add_patch(plt.Polygon([[dlo, y], [P["md"], y+0.34], [dhi, y], [P["md"], y-0.34]],
                         closed=True, color=DIA_C, zorder=4, clip_on=True))
        elif t == "foot":
            P = item[1]
            tau = f"Tau² = {P['tau2']:.0f}" if P['tau2'] else "Tau² = 0"
            het = (f"Heterogeneity: {tau}; Chi² = {P['Q']:.2f}, df = {P['df']} "
                   f"(P = {P['pQ']:.2f}); I² = {P['I2']:.0f}%   ·   "
                   f"Z = {abs(P['Z']):.2f} (P = {P['p']:.2f}), {P['method']}")
            ax.text(COL["study"], y, het, transform=yt, va="center", ha="left",
                    fontsize=7.2, color="#555")

    ax.axvline(0, color="#888", ls="--", lw=1, zorder=1)
    ax.set_ylim(-1.7 if note else -1.0, n + 2.0); ax.set_yticks([])
    if note:
        ax.text(COL["study"], -1.5, note, transform=yt, va="center", ha="left",
                fontsize=7.0, style="italic", color="#666")
    ax.set_xlabel("Mean difference in fluid (albumin − control), mL", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"({tag})  {title}", fontsize=10.5, fontweight="bold", loc="left")
    null_frac = (0 - xmin) / (xmax - xmin)
    ax.text(null_frac - 0.20, -0.75, "← albumin uses less", transform=yt, ha="center",
            fontsize=7.8, style="italic", color=STUDY_C)
    ax.text(null_frac + 0.20, -0.75, "control uses less →", transform=yt, ha="center",
            fontsize=7.8, style="italic", color=CTRL_C)
    return pools


def main():
    a_blocks = [(k, v) for k, v in FLUID_INPUT.items()]
    b_blocks = [(None, FLUID_BALANCE)]
    # row counts for height ratios
    a_rows = sum(len(v) for v in FLUID_INPUT.values()) + 2*4   # +subhead/diamond/foot/gap per subgroup
    b_rows = len(FLUID_BALANCE) + 4
    fig = plt.figure(figsize=(17.6, 0.40 * (a_rows + b_rows) + 4))
    gs = gridspec.GridSpec(2, 1, height_ratios=[a_rows + 4.5, b_rows + 4.5], hspace=0.26)
    axa = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1])
    fig.subplots_adjust(left=0.50, right=0.73, top=0.94, bottom=0.05)

    Pa = _draw_panel(axa, "a", a_blocks, "Fluid input at 24h / resuscitation (by measure type)",
                     (-3200, 1600), single=False)
    Pb = _draw_panel(axb, "b", b_blocks, "24h cumulative fluid balance",
                     (-3200, 1600), single=True)
    out = os.path.join(OUT, "Figure 2 - Fluid outcomes (RCT).png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"wrote {out}")
    for lab, P in zip(["total-input", "resus-vol"], Pa):
        print(f"  (a) [{lab}] MD {P['md']:+.0f} [{P['lo']:.0f},{P['hi']:.0f}] {P['method']} I2={P['I2']:.0f}% k={P['k']}")
    print(f"  (b) balance MD {Pb[0]['md']:+.0f} [{Pb[0]['lo']:.0f},{Pb[0]['hi']:.0f}] {Pb[0]['method']} I2={Pb[0]['I2']:.0f}% k={Pb[0]['k']}")


if __name__ == "__main__":
    main()
