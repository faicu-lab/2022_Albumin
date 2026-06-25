"""F10, F11, F12 — Risk-of-bias figures.

F10  rob_traffic_RCT.png    — Cochrane RoB 2.0 traffic-light grid
                              (rows = studies, cols = D1-D5 + Overall)
F11  rob_traffic_NRSI.png   — ROBINS-I traffic-light grid
                              (rows = studies, cols = D1-D7 + Overall)

Colour scheme (Cochrane convention):
    Low / Low risk        — green   (#7BC97B)
    Some concerns / Moderate — yellow (#FFD24D)
    High / Serious        — red     (#E26464)
    Critical              — dark red (#8B1A1A)
    No information        — grey    (#BBBBBB)
"""
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator

from io_workbook import load_rob_rct, load_rob_nrsi, FIGURES, is_rct, load_studies, SECONDARY_OF

# Colour map — Cochrane standard
COLOURS = {
    "low":           "#7BC97B",  # green
    "some_concerns": "#FFD24D",  # amber
    "high":          "#E26464",  # red
    "serious":       "#C0392B",  # darker red for ROBINS-I "serious"
    "critical":      "#8B1A1A",  # very dark red
    "no_info":       "#BBBBBB",  # grey
}
SYMBOLS = {
    "low":           "+",
    "some_concerns": "!",
    "high":          "−",
    "serious":       "−",
    "critical":      "×",
    "no_info":       "?",
}

# Order for stacked-bar
RoB_ORDER_RCT = ["low", "some_concerns", "high", "no_info"]
RoB_ORDER_NRSI = ["low", "some_concerns", "serious", "critical", "no_info"]


def classify(text):
    """Map a free-text RoB judgement to a colour-class key."""
    if text is None:
        return "no_info"
    t = str(text).strip().lower()
    if not t:
        return "no_info"
    # match the FIRST whole word in lowercase
    first = t.split()[0].rstrip(",.:;—-")
    if first.startswith("critical"):
        return "critical"
    if first.startswith("serious"):
        return "serious"
    if first.startswith("high"):
        return "high"
    if first.startswith("some") or first.startswith("moder"):
        return "some_concerns"
    if first.startswith("low"):
        return "low"
    if first.startswith("no"):
        return "no_info"
    return "no_info"


def draw_traffic_grid(rows, columns, classes, outpath, title, footnote="",
                      legend_kinds=("low", "some_concerns", "high", "no_info")):
    """Draw a traffic-light RoB grid (robvis-style).

    Everything is laid out in data coordinates and the figure size is matched to
    the data extent with equal aspect, so circles are round and there is no
    wasted whitespace. `legend_kinds` selects which judgement classes to show.
    """
    import textwrap
    n_rows, n_cols = len(rows), len(columns)

    label_w, head_h, title_h, legend_h = 6.6, 1.7, 1.0, 3.4
    x_min, x_max = -label_w, n_cols + 0.3
    y_min, y_max = -legend_h, n_rows + head_h + title_h
    scale = 0.46
    fig_w, fig_h = (x_max - x_min) * scale, (y_max - y_min) * scale
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.988, bottom=0.012)
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal"); ax.axis("off")

    # zebra striping for row legibility
    for ri in range(n_rows):
        if ri % 2 == 0:
            yc = n_rows - ri - 0.5
            ax.add_patch(Rectangle((x_min, yc - 0.5), x_max - x_min, 1.0,
                                   facecolor="#f5f5f5", edgecolor="none", zorder=0))

    r = 0.34
    for ri in range(n_rows):
        yc = n_rows - ri - 0.5
        for ci in range(n_cols):
            cls = classes[ri][ci]
            ax.add_patch(Circle((ci + 0.5, yc), r, facecolor=COLOURS.get(cls, "#FFFFFF"),
                                edgecolor="#333", linewidth=1.0, zorder=2))
            ax.text(ci + 0.5, yc, SYMBOLS.get(cls, ""), ha="center", va="center",
                    fontsize=11, fontweight="bold", color="#1a1a1a", zorder=3)
        ax.text(-0.35, yc, rows[ri], ha="right", va="center", fontsize=9.3)

    # column headers + separators between the domain block and the overall block
    for ci, lab in enumerate(columns):
        ax.text(ci + 0.5, n_rows + 0.28, lab, ha="center", va="bottom",
                fontsize=9.3, fontweight="bold", linespacing=0.95)

    # title
    ax.text(x_min + 0.2, y_max - 0.35, title, ha="left", va="top",
            fontsize=12.5, fontweight="bold")

    # legend (only the classes that actually appear)
    all_items = {
        "low":           ("Low", COLOURS["low"], SYMBOLS["low"]),
        "some_concerns": ("Some concerns / Moderate", COLOURS["some_concerns"], SYMBOLS["some_concerns"]),
        "high":          ("High", COLOURS["high"], SYMBOLS["high"]),
        "serious":       ("Serious (ROBINS-I)", COLOURS["serious"], SYMBOLS["serious"]),
        "critical":      ("Critical (ROBINS-I)", COLOURS["critical"], SYMBOLS["critical"]),
        "no_info":       ("No information / NA", COLOURS["no_info"], SYMBOLS["no_info"]),
    }
    items = [all_items[k] for k in legend_kinds if k in all_items]
    per_row = 3
    col_w = (x_max - x_min) / per_row
    ly0 = -0.95
    for i, (label, col, sym) in enumerate(items):
        cx = x_min + 0.35 + (i % per_row) * col_w
        cy = ly0 - (i // per_row) * 0.85
        ax.add_patch(Circle((cx, cy), 0.22, facecolor=col, edgecolor="#333", lw=0.8, zorder=2))
        ax.text(cx, cy, sym, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(cx + 0.42, cy, label, ha="left", va="center", fontsize=8.6)

    if footnote:
        wrapped = textwrap.fill(footnote, width=max(60, int(fig_w * 13)))
        n_legend_rows = (len(items) + per_row - 1) // per_row
        ax.text(x_min + 0.2, ly0 - n_legend_rows * 0.85 - 0.05, wrapped,
                ha="left", va="top", fontsize=7.9, color="#555",
                style="italic", linespacing=1.15)

    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Wrote {os.path.basename(outpath)}")


def draw_stacked_summary(domain_labels, class_counts, outpath, title, order, footnote=""):
    """Stacked horizontal bars: one bar per domain, segments by RoB class."""
    n = len(domain_labels)
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * n + 2.0))
    fig.subplots_adjust(left=0.32, right=0.97, top=0.85, bottom=0.18)

    # Normalise to %
    pct = []
    totals = []
    for d in domain_labels:
        counts = class_counts[d]
        total = sum(counts.values())
        totals.append(total)
        pct.append({c: 100 * counts.get(c, 0) / total if total else 0 for c in order})

    y = list(range(n))[::-1]  # top-down
    left = [0] * n
    for cls in order:
        widths = [p[cls] for p in pct]
        ax.barh(y, widths, left=left, color=COLOURS[cls],
                edgecolor="#444", linewidth=0.6,
                label={"low": "Low", "some_concerns": "Some concerns / Moderate",
                       "high": "High", "serious": "Serious", "critical": "Critical",
                       "no_info": "No information"}[cls])
        # numeric labels on segments >5%
        for yi, w, l in zip(y, widths, left):
            if w >= 6:
                ax.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center",
                        fontsize=8, color="#1a1a1a")
        left = [l + w for l, w in zip(left, widths)]

    ax.set_yticks(y)
    ax.set_yticklabels(domain_labels, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Studies (%)", fontsize=9.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=3, fontsize=8, frameon=False)
    if footnote:
        ax.text(0.5, -0.25, footnote, transform=ax.transAxes, ha="center",
                fontsize=7.6, color="#666", style="italic")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Wrote {os.path.basename(outpath)}")


def main():
    studies = load_studies()

    # -------- F10/F12a — RCT --------
    rob_rct = load_rob_rct()
    rct_domains = ["D1 Randomisation", "D2 Deviations from intervention",
                   "D3 Missing outcome data", "D4 Measurement of outcome",
                   "D5 Selection of reported result", "Overall RoB", "Fluid_RoB_clean"]
    rct_domain_labels = ["D1", "D2", "D3", "D4", "D5", "Overall\nstudy", "Overall\nfluid"]

    # Filter to RCTs only. Exclude ALB036 (HAS-FLAIR II renal substudy — same cohort as ALB028,
    # which carries the trial-level RoB; not a separate row in Figure S4).
    rct_ids = []
    for sid, row in rob_rct.items():
        if sid == "ALB036":
            continue
        s = studies.get(sid, {})
        if is_rct(s.get("Design", "")) and any(row.get(d) for d in rct_domains[:-1]):
            rct_ids.append(sid)
    # Sort by year (ascending)
    def _year_of(sid):
        try:
            return int(studies.get(sid, {}).get("Year") or 9999)
        except (TypeError, ValueError):
            return 9999
    rct_ids.sort(key=_year_of)

    rct_rows_labels = []
    rct_classes = []
    for sid in rct_ids:
        row = rob_rct[sid]
        s = studies.get(sid, {})
        author = (s.get("Author (first et al.)") or "").rstrip(".")
        # Trim author to family name only
        m = re.match(r"^([^,\s]+)", author)
        short_author = m.group(1) if m else author
        year = s.get("Year") or ""
        # Add secondary-analysis tag (per linked study)
        SECONDARY_TAG = {"ALB036": " (renal substudy)", "ALB052": " (sepsis subgroup)"}
        tag = SECONDARY_TAG.get(sid, " (secondary)" if sid in SECONDARY_OF else "")
        # No ALB-ID prefix; just author + year
        rct_rows_labels.append(f"{short_author} {year}{tag}")
        rct_classes.append([classify(row.get(d)) for d in rct_domains])

    n_main = sum(1 for sid in rct_ids if sid not in SECONDARY_OF)
    if rct_ids:
        draw_traffic_grid(
            rct_rows_labels, rct_domain_labels, rct_classes,
            os.path.join(FIGURES, "Figure S4 - Risk of bias (RoB 2, RCTs).png"),
            f"Figure S4. Risk of bias (RoB 2) — randomised trials (n={n_main}; + 1 linked secondary analysis)",
            footnote="Cochrane RoB 2.0 (2019). D1 randomisation · D2 deviations from intended intervention · D3 missing outcome data · "
                     "D4 measurement of outcome · D5 selection of reported result. 'Overall study' applies to mortality/RRT and other outcomes; "
                     "'Overall fluid' is the outcome-specific judgement for the 24h fluid endpoints (open-label fluid titration + comparator "
                     "contamination), which is worse than the study-level overall for HAS-FLAIR II and Cusack. The SAFE severe-sepsis subgroup "
                     "(Finfer 2011), which supplies SAFE's RRT data, is shown for its specific outcome and is not counted as a separate trial.",
            legend_kinds=("low", "some_concerns", "high", "no_info"),
        )

        # F12a stacked bar
        class_counts = {d: {c: 0 for c in RoB_ORDER_RCT} for d in rct_domain_labels}
        for ri, sid in enumerate(rct_ids):
            for ci, d in enumerate(rct_domain_labels):
                cls = rct_classes[ri][ci]
                # normalise serious -> high for RCT bar (treat as worst)
                if cls in ("serious", "critical"):
                    cls = "high"
                class_counts[d][cls] = class_counts[d].get(cls, 0) + 1
        draw_stacked_summary(
            rct_domain_labels, class_counts,
            os.path.join(FIGURES, "rob_summary_RCT.png"),
            f"RoB 2.0 summary — randomised trials (n={n_main})",
            RoB_ORDER_RCT,
            footnote="Distribution of judgements per domain. Critical/Serious treated as High for RCT bars."
        )
    else:
        print("  RCT RoB grid: skipped (no populated RCT rows)")

    # -------- F11/F12b — NRSI --------
    rob_nrsi = load_rob_nrsi()
    nrsi_domains = ["D1 Confounding", "D2 Selection of pts",
                    "D3 Classification of interventions", "D4 Deviations",
                    "D5 Missing data", "D6 Measurement of outcomes",
                    "D7 Selection of reported result", "Overall RoB"]
    nrsi_domain_labels = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "Overall"]

    # Include only live NRSI studies with at least one populated domain
    live_nrsi_ids = [sid for sid, s in studies.items()
                     if not is_rct(s.get("Design", "")) and sid in rob_nrsi]
    nrsi_ids = []
    for sid in live_nrsi_ids:
        row = rob_nrsi[sid]
        if any(row.get(d) for d in nrsi_domains[:-1]):
            nrsi_ids.append(sid)
    # Sort by year (ascending)
    nrsi_ids.sort(key=_year_of)

    nrsi_rows_labels = []
    nrsi_classes = []
    for sid in nrsi_ids:
        row = rob_nrsi[sid]
        s = studies.get(sid, {})
        author = (s.get("Author (first et al.)") or "").rstrip(".")
        m = re.match(r"^([^,\s]+)", author)
        short_author = m.group(1) if m else author
        year = s.get("Year") or ""
        # No ALB-ID prefix; just author + year
        nrsi_rows_labels.append(f"{short_author} {year}")
        nrsi_classes.append([classify(row.get(d)) for d in nrsi_domains])

    if nrsi_ids:
        draw_traffic_grid(
            nrsi_rows_labels, nrsi_domain_labels, nrsi_classes,
            os.path.join(FIGURES, "Figure S5 - Risk of bias (ROBINS-I, NRSI).png"),
            f"Figure S5. Risk of bias (ROBINS-I) — non-randomised studies (n={len(nrsi_ids)})",
            footnote="ROBINS-I (2016). D1 confounding · D2 selection of participants · D3 classification of intervention · "
                     "D4 deviations from intended intervention · D5 missing data · D6 measurement of outcome · D7 selection of reported result. "
                     "Includes 2 quasi-randomised trials and 1 sequential before-after study.",
            legend_kinds=("low", "some_concerns", "serious", "critical", "no_info"),
        )

        # F12b stacked bar
        class_counts = {d: {c: 0 for c in RoB_ORDER_NRSI} for d in nrsi_domain_labels}
        for ri, sid in enumerate(nrsi_ids):
            for ci, d in enumerate(nrsi_domain_labels):
                cls = nrsi_classes[ri][ci]
                class_counts[d][cls] = class_counts[d].get(cls, 0) + 1
        draw_stacked_summary(
            nrsi_domain_labels, class_counts,
            os.path.join(FIGURES, "rob_summary_NRSI.png"),
            f"ROBINS-I summary — non-randomised studies (n={len(nrsi_ids)})",
            RoB_ORDER_NRSI,
            footnote="Distribution of judgements per domain."
        )
    else:
        print("  NRSI ROBINS-I grid: skipped (no populated NRSI rows)")


if __name__ == "__main__":
    main()
