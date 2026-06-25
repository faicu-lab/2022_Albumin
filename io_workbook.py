"""Foundational data loader for the albumin SR/MA analysis scripts.

Provides:
    load_studies()           — Study_status as dict of dicts keyed by ALB ID
    load_characteristics()   — Characteristics sheet keyed by ALB ID
    load_rob_rct()           — RoB_RCT keyed by ALB ID
    load_rob_nrsi()          — RoB_NRSI keyed by ALB ID
    load_outcome(sheet_name) — generic outcome-sheet loader (cells as raw values)
    iqr_to_msd(med, q1, q3, n) — median[IQR] -> (mean, SD, n) via Cochrane defaults
    sem_to_sd(sem, n)        — SEM -> SD = SEM * sqrt(n)
    dl_pool(ys, vs)          — DerSimonian-Laird random-effects pool
    fe_pool(ys, vs)          — Fixed-effect pool (inverse-variance)
    population_lookup(pop_text) -> one of {sepsis, cardiac_sx, burns, mixed_other}
    concentration_lookup(text) -> one of {iso_oncotic_4_5, hyperoncotic_20_25, mixed}
    is_rct(design)           — True if design contains "RCT" (excludes quasi-RCT-only)
    IMPURITY_CLUSTER         — frozenset of impure RCT IDs

Single source of truth: ../Albumin_resus_extraction_Final.xlsx
"""
import os, re
from functools import lru_cache
import openpyxl

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(ROOT, "..", "Albumin_resus_extraction_Final.xlsx"))
FIGURES = os.path.join(ROOT, "figures")
os.makedirs(FIGURES, exist_ok=True)

IMPURITY_CLUSTER = frozenset({"ALB017", "ALB028", "ALB033", "ALB049"})


@lru_cache(maxsize=1)
def _wb():
    return openpyxl.load_workbook(DATA, data_only=True)


def _row_dict(ws, headers, row_idx):
    return {h: ws.cell(row_idx, i + 1).value for i, h in enumerate(headers)}


def _sheet_rows(sheet_name, header_row=2, key_col=1):
    """Yield (sid, dict_of_cols) for each ALB-prefixed row. Headers from header_row."""
    ws = _wb()[sheet_name]
    headers = [ws.cell(header_row, c).value for c in range(1, ws.max_column + 1)]
    for r in range(header_row + 1, ws.max_row + 1):
        sid = ws.cell(r, key_col).value
        if isinstance(sid, str) and sid.startswith("ALB"):
            yield sid, _row_dict(ws, headers, r)


def load_studies():
    """Study_status sheet -> {ALB_ID: {col_name: value, ...}}."""
    return dict(_sheet_rows("Study_status"))


def load_characteristics():
    return dict(_sheet_rows("Characteristics"))


def load_rob_rct():
    return dict(_sheet_rows("RoB_RCT"))


def load_rob_nrsi():
    return dict(_sheet_rows("RoB_NRSI"))


def load_outcome(sheet_name, header_row=2):
    """Return raw cell-array rows for an outcome sheet, keyed by ALB ID.

    For Fluid_Input and Fluid_Balance use header_row=3 (those sheets have
    a two-row header structure with super-headers in row 2 and column
    names in row 3)."""
    if sheet_name in {"Fluid_Input", "Fluid_Balance"}:
        header_row = 3
    return dict(_sheet_rows(sheet_name, header_row=header_row))


# ---------- statistical helpers ----------
import numpy as np


def iqr_to_msd(med, q1, q3, n):
    """Cochrane Q3-Q1 / 1.35 approximation. Returns (mean, sd, n)."""
    return float(med), float(q3 - q1) / 1.35, int(n)


def sem_to_sd(sem, n):
    return float(sem) * (float(n) ** 0.5)


def dl_pool(ys, vs):
    """DerSimonian-Laird random-effects pool.
    Returns (pooled, var_pooled, I2_pct, tau2, Q, k)."""
    ys = np.asarray(ys, float)
    vs = np.asarray(vs, float)
    w = 1.0 / vs
    ybar = (w * ys).sum() / w.sum()
    Q = (w * (ys - ybar) ** 2).sum()
    k = len(ys)
    C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    wr = 1.0 / (vs + tau2)
    pe = (wr * ys).sum() / wr.sum()
    var = 1.0 / wr.sum()
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    return float(pe), float(var), float(I2), float(tau2), float(Q), int(k)


def fe_pool(ys, vs):
    """Fixed-effect inverse-variance pool. Returns (pooled, var, I2, Q, k)."""
    ys = np.asarray(ys, float)
    vs = np.asarray(vs, float)
    w = 1.0 / vs
    pe = (w * ys).sum() / w.sum()
    var = 1.0 / w.sum()
    Q = (w * (ys - pe) ** 2).sum()
    k = len(ys)
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    return float(pe), float(var), float(I2), float(Q), int(k)


# t_0.975 critical values by degrees of freedom (1..30); ~1.96 asymptotically.
_T975 = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,
         10:2.228,11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,16:2.120,17:2.110,
         18:2.101,19:2.093,20:2.086,21:2.080,22:2.074,23:2.069,24:2.064,25:2.060,
         26:2.056,27:2.052,28:2.048,29:2.045,30:2.042}


def _t975(df):
    return 1.96 if df <= 0 else _T975.get(df, 1.96)


def pooled_ci(ys, vs):
    """Cochrane conditional Hartung-Knapp-Sidik-Jonkman pooled estimate + 95% CI.

    Per Cochrane Handbook 10.10.4.4 / RevMan 2025: apply HKSJ (t_{k-1}, refined
    variance, with the 'se' ad-hoc floor so the CI is never narrower than the
    classic interval) WHEN tau^2 > 0 AND k > 2; otherwise the standard normal
    interval. DerSimonian-Laird tau^2. Works in whatever scale ys is given (pass
    log-RR for ratios, exponentiate pe/lo/hi afterwards).

    Returns dict: pe, lo, hi, se, crit, tau2, I2, Q, k, method.
    """
    ys = np.asarray(ys, float)
    vs = np.asarray(vs, float)
    k = len(ys)
    w = 1.0 / vs
    ybar = (w * ys).sum() / w.sum()
    Q = (w * (ys - ybar) ** 2).sum()
    C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    wr = 1.0 / (vs + tau2)
    pe = (wr * ys).sum() / wr.sum()
    se_classic = (1.0 / wr.sum()) ** 0.5
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    if tau2 > 0 and k > 2:
        se_hk = ((wr * (ys - pe) ** 2).sum() / ((k - 1) * wr.sum())) ** 0.5
        se = max(se_hk, se_classic)          # 'se' ad-hoc floor
        crit = _t975(k - 1)
        method = "HKSJ"
    else:
        se = se_classic
        crit = 1.96
        method = "normal"
    return {"pe": float(pe), "lo": float(pe - crit * se), "hi": float(pe + crit * se),
            "se": float(se), "crit": float(crit), "tau2": float(tau2),
            "I2": float(I2), "Q": float(Q), "k": int(k), "method": method}


# ---------- categorical lookups ----------
_POP_PATTERNS = [
    ("sepsis", re.compile(r"sepsis|septic", re.I)),
    ("cardiac_sx", re.compile(r"cardiac\s*sx|cardiac\s*surg|cardiopulmonary|CABG|CPB|valve", re.I)),
    ("burns", re.compile(r"burn", re.I)),
    ("pancreatitis", re.compile(r"pancrea", re.I)),
]


def population_lookup(text):
    """Map a Characteristics.Population string to a canonical bucket."""
    if not text:
        return "unknown"
    t = str(text)
    for label, pat in _POP_PATTERNS:
        if pat.search(t):
            return label
    return "mixed_other"


def concentration_lookup(intervention_text):
    """Map Intervention-fluid description to {iso_oncotic_4_5, hyperoncotic_20_25, mixed, unknown}."""
    if not intervention_text:
        return "unknown"
    t = str(intervention_text)
    has_iso = re.search(r"\b(4%|4 %|5%|5 %|4-5%|iso-oncotic|iso oncotic)\b", t, re.I)
    has_hyp = re.search(r"\b(20%|20 %|25%|25 %|20-25%|hyperoncotic|hyper oncotic)\b", t, re.I)
    if has_iso and has_hyp:
        return "mixed"
    if has_iso:
        return "iso_oncotic_4_5"
    if has_hyp:
        return "hyperoncotic_20_25"
    return "unknown"


# Linked secondary analyses — do not double-count (each appears once, for its own outcome).
#   ALB036 = renal substudy of HAS-FLAIR II (ALB028, same cohort)
#   ALB052 = severe-sepsis subgroup of SAFE (ALB005, Fin10) — supplies patient-level RRT only
SECONDARY_OF = {"ALB036": "ALB028", "ALB052": "ALB005"}


def is_rct(design_text):
    """True if Design column indicates a randomised trial (excludes quasi-RCT and non-randomised pilots)."""
    if not design_text:
        return False
    t = str(design_text).lower()
    if "quasi" in t:
        return False
    if "non-randomi" in t or "non randomi" in t or "before-after" in t or "sequential-period" in t or "sequential period" in t:
        return False
    return "rct" in t or "randomi" in t


def rob_bucket(overall_text):
    """Map RoB Overall free text to {low, some_concerns, high, serious, unknown}."""
    if not overall_text:
        return "unknown"
    t = str(overall_text).lower()
    if "serious" in t:
        return "serious"
    if "high" in t:
        return "high"
    if "some" in t or "moderate" in t:
        return "some_concerns"
    if "low" in t:
        return "low"
    return "unknown"


def comparator_purity(sid):
    """Clean vs impure RCT comparator (lookup by hardcoded IMPURITY_CLUSTER)."""
    return "impure" if sid in IMPURITY_CLUSTER else "clean"


if __name__ == "__main__":
    # quick smoke test
    studies = load_studies()
    print(f"Loaded {len(studies)} studies from Study_status")
    rct_ids = [sid for sid, d in studies.items() if is_rct(d.get("Design", ""))]
    print(f"RCTs: {len(rct_ids)} -> {rct_ids}")
    nrsi_ids = [sid for sid, d in studies.items() if not is_rct(d.get("Design", ""))]
    print(f"NRSI/quasi: {len(nrsi_ids)} -> {nrsi_ids}")
