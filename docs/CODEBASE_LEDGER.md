# Codebase ledger

## 2026-12-30, America/New_York

The original benchmark reduced a binary-fraction grid. It timed scoring only and supplied no evidence about observed defaults. The original CLI required hand-prepared numeric matrices. The original optimizer treated every logit as a generic dense BFGS problem and returned no rank or sampling uncertainty. This revision retains the original scalar APIs, model conventions and independent likelihood checks.

| Location | Responsibility and checks |
|---|---|
| [Data manifest](../data/MANIFEST.md) | Staged FDIC and Federal Reserve extracts, dimensions, coverage and SHA-256. The verifier checks identifiers, dates and hashes. |
| `crates/creditlgd-core/src/input.rs` | CSV and JSON projections, scaling, intercepts and complete-case counts. Bad numeric fields fail explicitly. |
| `fit.rs`, `inference.rs` | Shared validation, penalized BFGS, scaled Newton logit, SVD rank reduction, diagnostics, HC0–HC3, CRV1–CRV3, Bartlett HAC and IID bootstrap. Cluster adjustments diagonalize rank-sized matrices. |
| `reject.rs` | SplitMix64 parcel quotas, odds-adjusted augmentation, cutoff expansion and binary selection likelihood with analytic derivatives. |
| `vintage.rs` | Projected binomial APC, zero calendar drift, observed-level scoring and calendar overrides. |
| `risk.rs` | Cure and severity estimation, compensated recovery discounting, strict and capped CCF, grouped Vasicek calibration, PIT/TTC conversion, Frye–Jacobs and portfolio reduction. |
| `stress.rs` | Static equity-gap scan, scoped parallel scan and reusable sorted gap curve. Zero loans contribute a fixed gap. The index includes signed rates, ties and tail buckets. |
| `crates/creditlgd-cli/src/main.rs` | Scalar operations and fit dispatch for numeric stdin or named files. |
| `crates/creditlgd-core/tests/` | Twelve tests including real missing quarters, aliased inference, leverage failures, seeded bootstrap, calibration recovery, workout cancellation, APC projections and historical bank thresholds. |
| `benchmarks/kernel.rs`, `reference.c`, `reference.R`, `check.py` | Shared little-endian input, local engine timers, NumPy implementations, direct sums and independent statistical checks. |
| `scripts/verify.sh` | Local workflow and tracked-file guards, formatting, Clippy, locked release builds, tests and parity. |

## Reproduction and interpretation

The [receipt](../benchmarks/results.json) records a single Apple M4 measurement session. The benchmark crosses 4,267 fixed balance sheets with 167 historical aggregate rates. It checks all 167 scenario gaps and their checksum for every measured batch. Only the scan processes all 712,589 pairs explicitly. Repeated curve queries reuse a book-specific index. A change in the book or capital floor invalidates it.

The 1e−10 absolute tolerance applies to the empirical regression coefficients, HAC covariance, independent weighted covariance checks and stress results. The charge-off model uses contemporary delinquency as a descriptive predictor. The covariance test additionally cycles analytic weights from one through three and groups adjacent observations in fours to exercise corrections. These test weights and groups have no empirical interpretation. SciPy finite-difference fits for the other likelihoods use 3e−6 absolute and 1e−6 relative coefficient tolerances. The clinical and household data are outside this banking analysis.

Run `./scripts/verify.sh` for a fresh local receipt under `target/`. Use `./scripts/verify.sh --record` to refresh the committed JSON and both README tables together. Performance comparisons depend on host load. There is no hosted workflow and no SAS runtime comparison.
