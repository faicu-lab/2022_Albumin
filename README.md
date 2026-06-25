# Albumin for fluid resuscitation — meta-analysis code

Analysis and figure-generation code for the systematic review and meta-analysis
**"Impact of fluid resuscitation with human albumin on total fluid input in
critically ill patients"** (Inselspital Bern).
PROSPERO: [CRD42022378085](https://www.crd.york.ac.uk/prospero/display_record.php?ID=CRD42022378085).

## Scripts

| File | Output |
|------|--------|
| `pooled_estimates.R` | Pooled estimates + 95% prediction intervals for every outcome → `pooled_estimates.csv` |
| `figure2.py` | Figure 2 — 24 h fluid input & fluid balance forests |
| `figure3.py` | Figure 3 — short-term mortality & renal-replacement-therapy forests |
| `figureS_subgroups.py` | Figures S1–S2 — fluid-outcome subgroup forests |
| `figureS_funnel.py` | Figure S3 — funnel plots (Egger's test for mortality) |
| `build_rob_figures.py` | Figures S4–S5 — risk-of-bias grids (RoB 2 / ROBINS-I) |

## Methods

Random-effects (DerSimonian–Laird τ²) with **Cochrane conditional
Hartung–Knapp–Sidik–Jonkman** confidence intervals (normal interval when τ²=0 or
k≤2) and 95% prediction intervals. Medians with IQR are converted to
mean = median, SD = IQR/1.35.

## Requirements

- **R** with the [`meta`](https://cran.r-project.org/package=meta) package — run `Rscript pooled_estimates.R`
- **Python 3** with `numpy`, `matplotlib`, `openpyxl` — run e.g. `python3 figure2.py`

`pooled_estimates.R` and the five figure scripts are self-contained (study data
are embedded). `build_rob_figures.py` additionally reads the risk-of-bias
judgements from the extraction workbook (`Albumin_resus_extraction_Final.xlsx`,
sheets `RoB_RCT` / `RoB_NRSI`), which is not distributed here.
