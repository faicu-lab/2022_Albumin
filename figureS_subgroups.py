#!/usr/bin/env python3
"""=====================================================================
 SUPPLEMENTAL FIGURES S1 & S2 — exploratory subgroup analyses of the
 two fluid outcomes (RCTs, albumin vs crystalloid)
   Figure S1 -> "Figure S1 - Fluid input subgroups.png"
   Figure S2 -> "Figure S2 - Fluid balance subgroups.png"
=====================================================================

Each figure re-pools the same trials as the main Figure 2 forest under TWO
pre-specified stratification schemes stacked in one panel:
   (1) clinical population  — sepsis/general ICU vs cardiac surgery vs burns
   (2) albumin concentration — iso-oncotic (4-5%) vs hyperoncotic (20%)
A study appears once per scheme. Pooling = Cochrane conditional HKSJ
(io_workbook.pooled_ci). A between-subgroup heterogeneity test (Q_between,
chi-square) is reported per scheme.

SCOPE / CAVEATS (mirrored in the figure note):
  * Figure S1 is restricted to the TOTAL fluid-input measure (8 trials) so that
    measure type is held constant — the study/replacement-fluid trials (SAFE,
    Skhirtladze, Pesonen, Cusack) measure a different quantity and are not mixed
    in (see Figure 2a).
  * EXPLORATORY only: with 1-5 trials per cell the subgroup-difference tests are
    severely underpowered, and in this dataset population and concentration are
    collinear (most 20% trials are sepsis) — the two schemes cannot be
    disentangled. Single-trial cells are shown but not pooled.

Run:  python3 figureS_subgroups.py
"""
import os, sys
OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OUT)
from forest_helpers import subgroup_scheme_forest


def med(m, q1, q3, n):           # median[IQR] -> (mean, SD, n)
    return (m, (q3 - q1) / 1.35, n)


def schemes_from(studies, pop_order, conc_order):
    """Build the (population, concentration) two-scheme structure.
    studies: list of dicts {label, pop, conc, alb, ctrl} in display order."""
    def grouped(key, order):
        out = []
        for lvl in order:
            rows = [(s["label"], s["alb"], s["ctrl"]) for s in studies if s[key] == lvl[0]]
            if rows:
                out.append((lvl[1], rows))
        return out
    return [
        ("Clinical population", grouped("pop", pop_order)),
        ("Albumin concentration", grouped("conc", conc_order)),
    ]


POP_ORDER = [("sepsis", "Sepsis / septic shock"),
             ("cardiac", "Cardiac surgery"),
             ("burns", "Severe burns"),
             ("mixed", "Mixed shock / general ICU")]
CONC_ORDER = [("hyper", "Hyperoncotic (20%)"),
              ("iso", "Iso-oncotic (4-5%)")]

XLIM = (-3200, 1600)

# ---------------- FIGURE S1 — fluid input (TOTAL measure only, 8 trials) ------
INPUT = [
  dict(label="Rackow 1983 (mixed shock)",        pop="mixed",   conc="iso",   alb=(4702.6,1359,9),       ctrl=(10287.2,5866,8)),
  dict(label="ALBIOS 2014 (sepsis)",             pop="sepsis",  conc="hyper", alb=med(4300,3100,5600,841), ctrl=med(4250,3100,5767,844)),
  dict(label="Park/RASP 2019 (cancer sepsis)",   pop="sepsis",  conc="iso",   alb=med(2965,2360,3608,180), ctrl=med(2850,2260,3337,180)),
  dict(label="ICARUS-ED 2025 ICU-subgrp",        pop="sepsis",  conc="hyper", alb=med(3650,2750,4900,50),  ctrl=med(4750,4000,5500,51)),
  dict(label="ABRUPT2 2026 (severe burns)",      pop="burns",   conc="iso",   alb=(14624,6741,48),       ctrl=(18823,7993,51)),
  dict(label="Sakr/ARISS 2026 (sepsis)",         pop="sepsis",  conc="hyper", alb=med(3796,2764,5317,222), ctrl=med(4314,3046,6677,218)),
]
subgroup_scheme_forest(
    schemes_from(INPUT, POP_ORDER, CONC_ORDER),
    "Figure S1. Total fluid input at 24h — exploratory subgroup analyses (albumin vs crystalloid)",
    "Figure S1 - Fluid input subgroups.png",
    "Mean difference in fluid input (albumin - control), mL", XLIM, OUT,
    note="EXPLORATORY · total-fluid-input trials only (measure type held constant) · "
         "median[IQR]→mean, SD=(Q3-Q1)/1.35 · Kakaei (additive design, per-day mean) excluded; "
         "single-trial cells shown but NOT pooled · population and concentration are collinear in this dataset · "
         "pooling = conditional HKSJ; subgroup-difference tests are underpowered (k=1-5 per cell)")

# ---------------- FIGURE S2 — 24h cumulative fluid balance (7 trials) ---------
BALANCE = [
  dict(label="Rackow 1983 (mixed shock)",        pop="mixed",   conc="iso",   alb=(2500.7,1704,9),                ctrl=(8566.5,6300,8)),
  dict(label="SAFE 2004 (mixed ICU)",            pop="mixed",   conc="iso",   alb=(1543.6,1619.7,3363),           ctrl=(1990.5,2061.7,3382)),
  dict(label="ALBIOS 2014 (sepsis)",             pop="sepsis",  conc="hyper", alb=(1229,(2379-168)/1.35,840),     ctrl=(1504,(3073-201)/1.35,844)),
  dict(label="Skhirtladze 2014 (cardiac sx)",    pop="cardiac", conc="iso",   alb=(6228,2456,76),                 ctrl=(8336,2810,79)),
  dict(label="Park/RASP 2019 (cancer sepsis)",   pop="sepsis",  conc="iso",   alb=(1510,(2100-1120)/1.35,180),    ctrl=(1500,(1979-987)/1.35,180)),
  dict(label="Pesonen/ALBICS 2022 (cardiac sx)", pop="cardiac", conc="iso",   alb=(4001,1357,693),                ctrl=(5278,1605,693)),
  dict(label="Cusack 2025 (septic shock)",       pop="sepsis",  conc="hyper", alb=(2033,1670,50),                 ctrl=(2626,2485,50)),
  dict(label="Sakr/ARISS 2026 (sepsis)",         pop="sepsis",  conc="hyper", alb=(1365,(2877-220)/1.35,222),     ctrl=(1666,(4198-453)/1.35,218)),
]
subgroup_scheme_forest(
    schemes_from(BALANCE, POP_ORDER, CONC_ORDER),
    "Figure S2. 24h cumulative fluid balance — exploratory subgroup analyses (albumin vs crystalloid)",
    "Figure S2 - Fluid balance subgroups.png",
    "Mean difference in net balance (albumin - control), mL", XLIM, OUT,
    note="EXPLORATORY · early (≈day-1) net balance · median[IQR]→mean, SD=(Q3-Q1)/1.35 · "
         "windows span ~9-30h, a heterogeneity source · single-trial cells shown but NOT pooled · "
         "population and concentration are collinear · pooling = conditional HKSJ; subgroup tests underpowered (k=1-5 per cell)")
