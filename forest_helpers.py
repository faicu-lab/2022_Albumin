#!/usr/bin/env python3
"""Shared forest-plot drawing helpers for the albumin SR figures.

Plotting only — NO study data lives here. The data, and which Figure each
produces, are defined explicitly in the figure scripts:
    figure2_fluid.py     -> Figure 2a (fluid input) + Figure 2b (fluid balance)
    figure3_outcomes.py  -> Figure 3a (mortality)    + Figure 3b (RRT)

Pooling uses io_workbook.pooled_ci() (Cochrane conditional HKSJ: HKSJ when
tau^2>0 & k>2, normal interval otherwise). Per-study CIs are the usual
inverse-variance 95% intervals.
"""
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io_workbook import pooled_ci

STUDY_C = "#2b6cb0"   # study marker (blue)
DIA_C = "#c0392b"     # pooled diamond (red)


def _chi2_sf(x, df):
    """Upper-tail chi-square probability. Closed forms for df 1-3 (all we need)
    plus a 2-step recurrence for higher even/odd df. No scipy dependency."""
    if x <= 0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    if df == 2:
        return math.exp(-x / 2.0)
    if df == 3:
        return math.erfc(math.sqrt(x / 2.0)) + math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)
    # recurrence: sf(x; k) = sf(x; k-2) + (x/2)^((k-2)/2) e^(-x/2) / Gamma(k/2)
    sf = _chi2_sf(x, df - 2)
    return sf + (x / 2.0) ** ((df - 2) / 2.0) * math.exp(-x / 2.0) / math.gamma(df / 2.0)


def single_diamond_forest(studies, kind, title, fname, xlabel, ref, xlim, OUT, note=None):
    """One forest, one pooled diamond. Pooling = Cochrane conditional HKSJ.

    studies (kind='rr'): list of (label, a, n1, c, n2)   [a/n1 albumin, c/n2 control]
    studies (kind='md'): list of (label, m1, s1, n1, m2, s2, n2)  [arm 1 = albumin]
    Returns the pooled_ci() dict.
    """
    ys, vs, raw = [], [], []
    for st in studies:
        if kind == "rr":
            lab, a, n1, c, n2 = st
            a2, c2, n1b, n2b = (a + 0.5, c + 0.5, n1 + 1, n2 + 1) if (a == 0 or c == 0) else (a, c, n1, n2)
            y = np.log((a2 / n1b) / (c2 / n2b)); v = 1 / a2 - 1 / n1b + 1 / c2 - 1 / n2b
            extra = f"{a}/{n1} vs {c}/{n2}"
        else:
            lab, m1, s1, n1, m2, s2, n2 = st
            y = m1 - m2; v = s1 ** 2 / n1 + s2 ** 2 / n2
            extra = f"{m1:.0f} vs {m2:.0f}"
        ys.append(y); vs.append(v); raw.append((lab, extra))
    ys = np.array(ys); vs = np.array(vs)
    ci = pooled_ci(ys, vs)
    w = 1.0 / (vs + ci["tau2"]); w = w / w.sum()

    rows = []
    for i, (lab, extra) in enumerate(raw):
        se_i = np.sqrt(vs[i])
        if kind == "rr":
            est, lo, hi = np.exp(ys[i]), np.exp(ys[i] - 1.96 * se_i), np.exp(ys[i] + 1.96 * se_i)
            txt = f"{extra}  RR {est:.2f} [{lo:.2f}-{hi:.2f}]  {w[i]*100:.0f}%"
        else:
            est, lo, hi = ys[i], ys[i] - 1.96 * se_i, ys[i] + 1.96 * se_i
            txt = f"{extra}  MD {est:+.0f} [{lo:.0f},{hi:.0f}]  {w[i]*100:.0f}%"
        rows.append((lab, est, lo, hi, txt, w[i]))

    if kind == "rr":
        dpe, dlo, dhi = np.exp(ci["pe"]), np.exp(ci["lo"]), np.exp(ci["hi"])
    else:
        dpe, dlo, dhi = ci["pe"], ci["lo"], ci["hi"]

    n = len(rows); xmin, xmax = xlim
    fig, ax = plt.subplots(figsize=(12.8, 0.62 * (n + 1) + 2.6))
    fig.subplots_adjust(left=0.30, right=0.71, top=0.85, bottom=0.16)
    if kind == "rr":
        ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    yt = ax.get_yaxis_transform()
    tailL = (xmin * 1.6 if kind == "rr" else xmin + (xmax - xmin) * 0.045)
    tailR = (xmax / 1.6 if kind == "rr" else xmax - (xmax - xmin) * 0.045)
    for y, (lab, est, lo, hi, extra, wt) in zip(range(n, 0, -1), rows):
        clo, chi = max(lo, xmin), min(hi, xmax)
        if chi > clo:
            ax.plot([clo, chi], [y, y], '-', color="#333", lw=1.3, zorder=2, clip_on=True)
        for cond, tip, tail in [(lo < xmin, xmin, tailL), (hi > xmax, xmax, tailR)]:
            if cond:
                ax.annotate("", xy=(tip, y), xytext=(tail, y),
                            arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
        mk = est if xmin <= est <= xmax else (xmin if est < xmin else xmax)
        ax.plot(mk, y, 's', color=STUDY_C, ms=4 + 18 * wt, zorder=3, clip_on=(xmin <= est <= xmax))
        ax.text(-0.02, y, lab, transform=yt, va="center", ha="right", fontsize=8.6, color="#000")
        ax.text(1.02, y, extra, transform=yt, va="center", ha="left", fontsize=8.0,
                family="monospace", color="#000")
    yd = -0.5
    ax.add_patch(plt.Polygon([[max(dlo, xmin), yd], [dpe, yd + 0.28], [min(dhi, xmax), yd], [dpe, yd - 0.28]],
                 closed=True, color=DIA_C, zorder=4, clip_on=True))
    ax.text(-0.02, yd, f"Random-effects pooled (k={n}, {ci['method']})", transform=yt,
            va="center", ha="right", fontsize=8.6, fontweight="bold", color=DIA_C)
    ptxt = (f"{dpe:.2f} [{dlo:.2f}-{dhi:.2f}]  I²={ci['I2']:.0f}%" if kind == "rr"
            else f"{dpe:.0f} [{dlo:.0f}, {dhi:.0f}]  I²={ci['I2']:.0f}%")
    ax.text(1.02, yd, ptxt, transform=yt, va="center", ha="left", fontsize=8.0,
            family="monospace", fontweight="bold", color=DIA_C)
    ax.axvline(ref, color="#888", ls="--", lw=1, zorder=1)
    ax.set_ylim(-1.3, n + 0.9); ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=9)
    if kind == "rr":
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
        ax.text(ref * 0.75, n + 0.55, "favours albumin", ha="right", fontsize=8, style="italic", color=STUDY_C)
        ax.text(ref * 1.33, n + 0.55, "favours control", ha="left", fontsize=8, style="italic", color=DIA_C)
    else:
        ax.text(ref - (xmax - xmin) * 0.015, n + 0.55, "favours albumin (less +ve)", ha="right",
                fontsize=8, style="italic", color=STUDY_C)
        ax.text(ref + (xmax - xmin) * 0.015, n + 0.55, "favours control", ha="left",
                fontsize=8, style="italic", color=DIA_C)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    if note:
        ax.text(0.5, -0.13, note, transform=ax.transAxes, ha="center", fontsize=7.6, color="#555")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    plt.savefig(os.path.join(OUT, fname), dpi=140, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}: pooled {dpe:.2f} [{dlo:.2f},{dhi:.2f}] {ci['method']} I2={ci['I2']:.0f}% k={n}")
    return ci


def subgroup_md_forest(subgroups, title, fname, xlabel, xlim, OUT, note=None):
    """Mean-difference forest with one pooled diamond PER subgroup (not pooled across).
    subgroups: dict {subgroup_label: [(label, (m1,s1,n1) albumin, (m2,s2,n2) control), ...]}.
    """
    STUD, DIA = STUDY_C, DIA_C
    layout = []
    for sub, studies in subgroups.items():
        layout.append(("hdr", sub))
        ys, vs, tmp = [], [], []
        for name, (m1, s1, n1), (m2, s2, n2) in studies:
            md = m1 - m2; v = s1 * s1 / n1 + s2 * s2 / n2
            ys.append(md); vs.append(v); tmp.append((name, m1, m2, md, v))
        ci = pooled_ci(ys, vs); wr = 1 / (np.array(vs) + ci["tau2"]); wr = wr / wr.sum()
        for (name, m1, m2, md, v), ww in zip(tmp, wr):
            se = np.sqrt(v)
            layout.append(("study", name, m1, m2, md, md - 1.96 * se, md + 1.96 * se, ww))
        layout.append(("diamond", ci["pe"], ci["lo"], ci["hi"], ci["I2"], f"Subtotal ({ci['method']})", DIA))
        print(f"  [{sub[:24]}] MD {ci['pe']:+.0f} [{ci['lo']:.0f},{ci['hi']:.0f}] {ci['method']} I2={ci['I2']:.0f}% k={len(ys)}")
        layout.append(("gap",))

    n = len(layout); XMIN, XMAX = xlim
    fig, ax = plt.subplots(figsize=(13.5, 0.52 * n + 1.8))
    fig.subplots_adjust(left=0.30, right=0.72, top=0.86, bottom=0.17)
    ytr = ax.get_yaxis_transform()
    for i, item in enumerate(layout):
        yy = n - i; t = item[0]
        if t == "hdr":
            ax.text(-0.295, yy, item[1], transform=ytr, va="center", ha="left",
                    fontsize=9.5, fontweight="bold", color="#1a1a1a")
        elif t == "study":
            _, name, m1, m2, md, lo, hi, ww = item
            clo, chi = max(lo, XMIN), min(hi, XMAX)
            if chi > clo:
                ax.plot([clo, chi], [yy, yy], '-', color="#333", lw=1.3, clip_on=True, zorder=2)
            if lo < XMIN:
                ax.annotate("", xy=(XMIN, yy), xytext=(XMIN + (XMAX - XMIN) * 0.045, yy),
                            arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
            if hi > XMAX:
                ax.annotate("", xy=(XMAX, yy), xytext=(XMAX - (XMAX - XMIN) * 0.045, yy),
                            arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
            inb = XMIN <= md <= XMAX
            ax.plot(md if inb else (XMIN if md < XMIN else XMAX), yy, 's', color=STUD,
                    ms=5 + 15 * ww, clip_on=inb, zorder=3, alpha=1 if inb else 0.55)
            ax.text(-0.285, yy, name, transform=ytr, va="center", ha="left", fontsize=8.6, color="#000")
            ax.text(1.015, yy, f"{m1:.0f} vs {m2:.0f}   MD {md:+.0f} [{lo:.0f}, {hi:.0f}]  {ww*100:.0f}%",
                    transform=ytr, va="center", ha="left", fontsize=8.2, family="monospace", color="#000")
        elif t == "diamond":
            _, pe, lo, hi, I2, dlab, dcol = item
            ax.add_patch(plt.Polygon([[lo, yy], [pe, yy + 0.32], [hi, yy], [pe, yy - 0.32]],
                         closed=True, color=dcol, zorder=4, clip_on=True))
            ax.text(-0.285, yy, f"{dlab}, I²={I2:.0f}%", transform=ytr, va="center", ha="left",
                    fontsize=8.4, fontweight="bold", color=dcol)
            ax.text(1.015, yy, f"MD {pe:+.0f} [{lo:.0f}, {hi:.0f}]", transform=ytr, va="center",
                    ha="left", fontsize=8.2, family="monospace", fontweight="bold", color=dcol)
    ax.axvline(0, color="#888", ls="--", lw=1, zorder=1)
    ax.set_xlim(XMIN, XMAX); ax.set_ylim(0.3, n + 0.6); ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.text(XMIN * 0.56, n + 0.3, "← albumin uses less", ha="right", fontsize=8.5, style="italic", color=STUD)
    ax.text(XMAX * 0.19, n + 0.3, "control uses less →", ha="left", fontsize=8.5, style="italic", color=DIA)
    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
    if note:
        ax.text(0.5, -0.14, note, transform=ax.transAxes, ha="center", fontsize=7.0, color="#666")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    plt.savefig(os.path.join(OUT, fname), dpi=145, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")


def subgroup_scheme_forest(schemes, title, fname, xlabel, xlim, OUT, note=None):
    """Exploratory mean-difference subgroup forest with MULTIPLE stratification
    schemes stacked in one figure (e.g. by clinical population, then by albumin
    concentration). Each study may appear once per scheme.

    schemes: list of (scheme_label, levels), where levels is a list of
        (level_label, [(study_label, (m1,s1,n1) albumin, (m2,s2,n2) control), ...]).

    Each level with k>=2 gets a pooled subtotal diamond (Cochrane conditional
    HKSJ via pooled_ci); single-study levels are shown but explicitly NOT pooled.
    A between-subgroup heterogeneity test (Q_between ~ chi-square, df = #levels-1,
    fixed-effect across the random-effects subgroup estimates) is computed per
    scheme and printed/returned. Returns {scheme_label: {Qb, df, p, levels:[...]}}.
    """
    STUD, DIA = STUDY_C, DIA_C
    layout = []
    results = {}
    for scheme_label, levels in schemes:
        layout.append(("scheme", scheme_label))
        grp = []  # (pe, var) per level for the between test
        for level_label, studies in levels:
            ys, vs, tmp = [], [], []
            for name, (m1, s1, n1), (m2, s2, n2) in studies:
                md = m1 - m2; v = s1 * s1 / n1 + s2 * s2 / n2
                ys.append(md); vs.append(v); tmp.append((name, m1, m2, md, v))
            ci = pooled_ci(ys, vs)
            k = len(ys)
            wr = 1 / (np.array(vs) + ci["tau2"]); wr = wr / wr.sum()
            layout.append(("hdr", level_label, k))
            for (name, m1, m2, md, v), ww in zip(tmp, wr):
                se = np.sqrt(v)
                layout.append(("study", name, m1, m2, md, md - 1.96 * se, md + 1.96 * se, ww))
            grp.append((ci["pe"], ci["se"] ** 2))
            if k >= 2:
                layout.append(("diamond", ci["pe"], ci["lo"], ci["hi"], ci["I2"],
                               f"Subtotal (k={k}, {ci['method']})", DIA))
                print(f"  [{scheme_label[:18]} | {level_label[:26]}] MD {ci['pe']:+.0f} "
                      f"[{ci['lo']:.0f},{ci['hi']:.0f}] {ci['method']} I2={ci['I2']:.0f}% k={k}")
            else:
                layout.append(("single", f"single trial — not pooled"))
            layout.append(("gap",))
        # between-subgroup test
        pes = np.array([g[0] for g in grp]); gv = np.array([g[1] for g in grp])
        wg = 1 / gv; mbar = (wg * pes).sum() / wg.sum()
        Qb = float((wg * (pes - mbar) ** 2).sum()); dfb = len(grp) - 1
        p = _chi2_sf(Qb, dfb) if dfb >= 1 else float("nan")
        results[scheme_label] = {"Qb": Qb, "df": dfb, "p": p,
                                 "levels": [(lv[0], g[0]) for lv, g in zip(levels, grp)]}
        layout.append(("test", f"Test for subgroup differences: Q={Qb:.2f}, df={dfb}, p={p:.2f}"))
        layout.append(("gap",))
        print(f"  >> {scheme_label}: Q_between={Qb:.2f} df={dfb} p={p:.3f}")

    n = len(layout); XMIN, XMAX = xlim
    fig, ax = plt.subplots(figsize=(13.8, 0.50 * n + 1.8))
    fig.subplots_adjust(left=0.32, right=0.72, top=0.90, bottom=0.10)
    ytr = ax.get_yaxis_transform()
    for i, item in enumerate(layout):
        yy = n - i; t = item[0]
        if t == "scheme":
            ax.text(-0.315, yy, item[1], transform=ytr, va="center", ha="left",
                    fontsize=10.5, fontweight="bold", color="#1a1a1a")
            ax.plot([-0.315, 1.30], [yy + 0.55, yy + 0.55], transform=ytr, color="#999",
                    lw=0.8, clip_on=False)
        elif t == "hdr":
            ax.text(-0.300, yy, f"  {item[1]}  (k={item[2]})", transform=ytr, va="center",
                    ha="left", fontsize=9.0, fontweight="bold", color="#444")
        elif t == "study":
            _, name, m1, m2, md, lo, hi, ww = item
            clo, chi = max(lo, XMIN), min(hi, XMAX)
            if chi > clo:
                ax.plot([clo, chi], [yy, yy], '-', color="#333", lw=1.3, clip_on=True, zorder=2)
            if lo < XMIN:
                ax.annotate("", xy=(XMIN, yy), xytext=(XMIN + (XMAX - XMIN) * 0.045, yy),
                            arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
            if hi > XMAX:
                ax.annotate("", xy=(XMAX, yy), xytext=(XMAX - (XMAX - XMIN) * 0.045, yy),
                            arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2), zorder=2)
            inb = XMIN <= md <= XMAX
            ax.plot(md if inb else (XMIN if md < XMIN else XMAX), yy, 's', color=STUD,
                    ms=5 + 15 * ww, clip_on=inb, zorder=3, alpha=1 if inb else 0.55)
            ax.text(-0.285, yy, name, transform=ytr, va="center", ha="left", fontsize=8.4, color="#000")
            ax.text(1.015, yy, f"{m1:.0f} vs {m2:.0f}   MD {md:+.0f} [{lo:.0f}, {hi:.0f}]  {ww*100:.0f}%",
                    transform=ytr, va="center", ha="left", fontsize=8.0, family="monospace", color="#000")
        elif t == "diamond":
            _, pe, lo, hi, I2, dlab, dcol = item
            clo, chi = max(lo, XMIN), min(hi, XMAX)
            ax.add_patch(plt.Polygon([[clo, yy], [pe, yy + 0.32], [chi, yy], [pe, yy - 0.32]],
                         closed=True, color=dcol, zorder=4, clip_on=True))
            ax.text(-0.285, yy, f"{dlab}, I²={I2:.0f}%", transform=ytr, va="center", ha="left",
                    fontsize=8.2, fontweight="bold", color=dcol)
            ax.text(1.015, yy, f"MD {pe:+.0f} [{lo:.0f}, {hi:.0f}]", transform=ytr, va="center",
                    ha="left", fontsize=8.0, family="monospace", fontweight="bold", color=dcol)
        elif t == "single":
            ax.text(-0.285, yy, item[1], transform=ytr, va="center", ha="left",
                    fontsize=7.8, style="italic", color="#888")
        elif t == "test":
            ax.text(-0.300, yy, item[1], transform=ytr, va="center", ha="left",
                    fontsize=8.2, style="italic", color="#555")
    ax.axvline(0, color="#888", ls="--", lw=1, zorder=1)
    ax.set_xlim(XMIN, XMAX); ax.set_ylim(0.3, n + 1.0); ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.text(XMIN * 0.56, n + 0.7, "← albumin uses less", ha="right", fontsize=8.5, style="italic", color=STUD)
    ax.text(XMAX * 0.19, n + 0.7, "control uses less →", ha="left", fontsize=8.5, style="italic", color=DIA)
    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
    if note:
        ax.text(0.5, -0.085, note, transform=ax.transAxes, ha="center", fontsize=7.0, color="#666")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    plt.savefig(os.path.join(OUT, fname), dpi=145, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")
    return results
