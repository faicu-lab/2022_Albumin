# Authoritative pooled estimates for the albumin SR — Cochrane conditional HKSJ.
# CI method (RevMan 2025 / Handbook 10.10.4.4): Hartung-Knapp-Sidik-Jonkman when
# tau^2 > 0 AND k > 2; otherwise the standard normal interval. t_{k-1} for HKSJ.
# Random-effects DerSimonian-Laird tau^2 throughout. 95% prediction interval +
# I^2 reported alongside (unchanged by the CI method).
# Writes pooled_estimates.csv
# and cross-checks the Python pooled_ci() helper in io_workbook.py.

suppressMessages(library(meta)); options(warn = -1)
iqr <- function(m, q1, q3) (q3 - q1) / 1.35
ROWS <- list()

emit <- function(m, key) {
  hk <- m$tau2 > 0 && m$k > 2
  mm <- if (hk) update(m, method.random.ci = "HK", adhoc.hakn.ci = "se") else m
  back <- if (m$sm == "RR") exp else identity
  lo <- if (hk) mm$lower.random else m$lower.random
  hi <- if (hk) mm$upper.random else m$upper.random
  pv <- if (hk) mm$pval.random else m$pval.random
  ROWS[[length(ROWS) + 1]] <<- data.frame(
    outcome_key = key, sm = m$sm, k = m$k,
    ci_method = if (hk) "HKSJ" else "normal",
    pooled = back(m$TE.random), ci_lo = back(lo), ci_hi = back(hi),
    pval = pv, tau2 = m$tau2, I2_pct = round(m$I2 * 100, 1),
    pi_lo = back(m$lower.predict), pi_hi = back(m$upper.predict),
    stringsAsFactors = FALSE)
  cat(sprintf("%-46s k=%2d %-6s %8.3f [%8.3f, %8.3f] p=%.3f I2=%2.0f%%\n",
      key, m$k, if (hk) "HKSJ" else "normal",
      back(m$TE.random), back(lo), back(hi), pv, m$I2 * 100))
}
mdmeta <- function(d) metagen(TE = d$TE,
  seTE = sqrt(d$s1^2/d$n1 + d$s2^2/d$n2), sm = "MD",
  common = FALSE, random = TRUE, method.tau = "DL", prediction = TRUE)
binmeta <- function(ee, ne, ec, nc) metabin(ee, ne, ec, nc, sm = "RR",
  method = "Inverse", common = FALSE, random = TRUE, method.tau = "DL",
  prediction = TRUE)

## fluid input — TOTAL (primary)
## Kakaei excluded (additive design, per-day mean); HAS-FLAIR II excluded (~8.8h partial-day window).
## Order: ALBIOS, Park, Rackow, Sakr, ICARUS-ED, ABRUPT2 (k=6)
fit <- data.frame(
  m1=c(4300,2965,4702.6,3796,3650,14624),
  s1=c(iqr(4300,3100,5600),iqr(2965,2360,3608),1359,iqr(3796,2764,5317),iqr(3650,2750,4900),6741),
  n1=c(841,180,9,222,50,48),
  m2=c(4250,2850,10287.2,4314,4750,18823),
  s2=c(iqr(4250,3100,5767),iqr(2850,2260,3337),5866,iqr(4314,3046,6677),iqr(4750,4000,5500),7993),
  n2=c(844,180,8,218,51,51))
fit$TE <- fit$m1 - fit$m2
emit(mdmeta(fit), "24h fluid input — total_input subgroup (PRIMARY)")

## fluid input — TOTAL, comparator-purity sensitivity: drop impure-comparator trials
## (controls also received albumin) present in this pool: ABRUPT2 (ALB049), Sakr (ALB033) -> k=4
fit_ci <- data.frame(
  m1=c(4300,2965,4702.6,3650),
  s1=c(iqr(4300,3100,5600),iqr(2965,2360,3608),1359,iqr(3650,2750,4900)),
  n1=c(841,180,9,50),
  m2=c(4250,2850,10287.2,4750),
  s2=c(iqr(4250,3100,5767),iqr(2850,2260,3337),5866,iqr(4750,4000,5500)),
  n2=c(844,180,8,51))
fit_ci$TE <- fit_ci$m1 - fit_ci$m2
emit(mdmeta(fit_ci), "24h fluid input — total (SENSITIVITY excl. impure comparators: ABRUPT2, Sakr)")

## fluid input — STUDY / replacement fluid
fis <- data.frame(
  m1=c(1183.9,2150,3250), s1=c(973.6,iqr(2150,1598,2700),iqr(3250,2750,3750)), n1=c(3410,693,76),
  m2=c(1565.3,3298,3500), s2=c(1536.1,iqr(3298,2669,3500),iqr(3500,3000,4000)), n2=c(3418,693,79))
fis$TE <- fis$m1 - fis$m2
emit(mdmeta(fis), "24h fluid input — study/replacement_fluid subgroup")

## 24h fluid balance
## HAS-FLAIR II excluded (~8.8h partial-day window); Skhirtladze & ALBICS added (perioperative-total balance).
## Order: SAFE, ALBIOS, Park, Cusack, Rackow, Sakr, Skhirtladze, ALBICS (k=8)
bal <- data.frame(
  m1=c(1543.6,1229,1510,2033,2500.7,1365,6228,4001),
  s1=c(1619.7,iqr(1229,168,2379),iqr(1510,1120,2100),1670,1704,iqr(1365,220,2877),2456,1357),
  n1=c(3363,840,180,50,9,222,76,693),
  m2=c(1990.5,1504,1500,2626,8566.5,1666,8336,5278),
  s2=c(2061.7,iqr(1504,201,3073),iqr(1500,987,1979),2485,6300,iqr(1666,453,4198),2810,1605),
  n2=c(3382,844,180,50,8,218,79,693))
bal$TE <- bal$m1 - bal$m2
emit(mdmeta(bal), "24h cumulative fluid balance")

## fluid balance — comparator-purity sensitivity: drop impure-comparator trials
## present in this pool: Sakr (ALB033) -> k=7 (HAS-FLAIR II already excluded on window grounds; ABRUPT2 not in balance pool)
bal_ci <- data.frame(
  m1=c(1543.6,1229,1510,2033,2500.7,6228,4001),
  s1=c(1619.7,iqr(1229,168,2379),iqr(1510,1120,2100),1670,1704,2456,1357),
  n1=c(3363,840,180,50,9,76,693),
  m2=c(1990.5,1504,1500,2626,8566.5,8336,5278),
  s2=c(2061.7,iqr(1504,201,3073),iqr(1500,987,1979),2485,6300,2810,1605),
  n2=c(3382,844,180,50,8,79,693))
bal_ci$TE <- bal_ci$m1 - bal_ci$m2
emit(mdmeta(bal_ci), "24h cumulative fluid balance (SENSITIVITY excl. impure comparator: Sakr)")

## mortality
## Skhirtladze & ALBICS excluded — they report 90-day mortality only (no 28/30d or in-hospital timepoint) -> k=10
emit(binmeta(c(726,285,96,1,3,6,2,66,10,7), c(3473,895,180,10,19,9,233,213,50,48),
             c(729,288,83,3,1,6,3,80,6,15), c(3460,900,180,10,23,8,230,210,51,51)),
     "Short-term mortality (28-30d incl. in-hosp)")

## mortality — comparator-purity sensitivity: drop the 20%-albumin trials with impure comparators
## (controls also received albumin): HAS-FLAIR II (ALB028), Sakr (ALB033) -> k=8
emit(binmeta(c(726,285,96,1,3,6,10,7), c(3473,895,180,10,19,9,50,48),
             c(729,288,83,3,1,6,6,15), c(3460,900,180,10,23,8,51,51)),
     "Short-term mortality (SENSITIVITY excl. impure-comparator 20% trials: HAS-FLAIR II, Sakr)")

## RRT  (tau2=0 -> normal interval per conditional rule)
emit(binmeta(c(113,2,222,16,3,6), c(603,76,903,180,224,50),
             c(112,0,194,12,3,4), c(615,79,907,180,228,51)),
     "Renal replacement therapy")

## LENGTH OF STAY (days). median[IQR]->mean, SD=IQR/1.35; SAFE & HAS-FLAIR II entered as mean±SD/converted.
## m1 = albumin, m2 = control. Two subgroups (cardiac surgery vs critical illness) — NOT pooled across.
## ICU LOS — critical illness (ALBIOS, Park, Sakr, ICARUS-ED, Shu, SAFE; SAFE mean±SD, n=trial arms)
icu <- data.frame(
  m1=c(9,5,13,2.1,10,6.5),
  s1=c(iqr(9,4,18),iqr(5,3,10),iqr(13,7,22),iqr(2.1,1.0,4.0),iqr(10,6,15),6.6),
  n1=c(903,180,213,50,30,3473),
  m2=c(9,6,12,1.8,11,6.2),
  s2=c(iqr(9,4,17),iqr(6,3,11),iqr(12,7,29),iqr(1.8,1.1,4.2),iqr(11,6,18),6.2),
  n2=c(907,180,210,51,30,3460))
icu$TE <- icu$m1 - icu$m2
emit(mdmeta(icu), "ICU length of stay — critical-illness subgroup (days)")

## ICU LOS — cardiac surgery (HAS-FLAIR II h/24->d; Skhirtladze median[25/75]) -> k=2
icc <- data.frame(
  m1=c(42.5/24, 1), s1=c(iqr(42.5/24,24.1/24,69.7/24), iqr(1,1,16)), n1=c(233,76),
  m2=c(44.1/24, 1), s2=c(iqr(44.1/24,24.1/24,71.2/24), iqr(1,1,16)), n2=c(230,79))
icc$TE <- icc$m1 - icc$m2
emit(mdmeta(icc), "ICU length of stay — cardiac-surgery subgroup (days)")

## Hospital LOS — critical illness (+SAFE mean±SD)
hos <- data.frame(
  m1=c(20,9,24,9.1,16,15.3),
  s1=c(iqr(20,10,36),iqr(9,4,16),iqr(24,15,42),iqr(9.1,6.4,13.8),iqr(16,11,28),9.6),
  n1=c(903,180,213,50,30,3473),
  m2=c(20,10,27,9.5,18,15.6),
  s2=c(iqr(20,9,38),iqr(10,6,23),iqr(27,14,45),iqr(9.5,4.5,17.2),iqr(18,13,27),9.6),
  n2=c(907,180,210,51,30,3460))
hos$TE <- hos$m1 - hos$m2
emit(mdmeta(hos), "Hospital length of stay — critical-illness subgroup (days)")

## Hospital LOS — cardiac surgery (HAS-FLAIR II h/24->d; Skhirtladze median[25/75]) -> k=2
hoc <- data.frame(
  m1=c(164.6/24, 14), s1=c(iqr(164.6/24,136.4/24,213.9/24), iqr(14,7,66)), n1=c(233,76),
  m2=c(162.8/24, 13), s2=c(iqr(162.8/24,121.8/24,202.7/24), iqr(13,6,164)), n2=c(230,79))
hoc$TE <- hoc$m1 - hoc$m2
emit(mdmeta(hoc), "Hospital length of stay — cardiac-surgery subgroup (days)")

write.csv(do.call(rbind, ROWS), "pooled_estimates.csv", row.names = FALSE)
cat("\nwrote pooled_estimates.csv\n")
