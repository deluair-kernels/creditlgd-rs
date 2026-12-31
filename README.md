# creditlgd-rs

Rust library and CLI for reject inference, vintage decomposition, loss given default (LGD), and revolving exposure at default (EAD). The repository includes two public banking extracts, a reproducible fractional-logit analysis, and a four-engine loss stress test.

## Empirical findings

The [data manifest](data/MANIFEST.md) identifies the September 2026 FDIC Call Reports and Federal Reserve quarterly loan performance series. The annualized total net charge-off rate peaked in 2010 Q1. Applying that rate to the September 2026 book puts the aggregate equity gap at about $206 billion, compared with $55 billion using the latest rate.

<!-- empirical -->
| Quantity | Value |
|---|---:|
| Banks at September 2026, including zero net loans | 4,267 (95 zero) |
| Total net loans, USD billions | 13,971.234 |
| Quarters, 1985 Q1 through 2026 Q3 | 167 |
| Mean annualized net charge-off rate | 0.8555% |
| Peak rate and quarter | 3.02% in 2010 Q1 |
| 2026 Q3 rate | 0.54% |
| Equity gap at zero loss, USD billions | 37.655 |
| Gap at peak rate, USD billions | 206.075 |
| Gap at latest rate, USD billions | 54.504 |
| Logit intercept (HAC SE) | -5.781559 (0.092850) |
| Logit slope per delinquency percentage point (HAC SE) | 0.289943 (0.023085) |
<!-- /empirical -->

For each bank the gap in billions of dollars is `max(rate × net loans − (equity − 0.08 × assets), 0)`. The 8% book-equity floor is an illustrative assumption. A positive gap can exist before any charge-offs. Assets stay fixed and every bank receives the same one-year rate. This scenario omits income, provisions, portfolio mix and management actions. It does not reconstruct historical balance sheets or measure a regulatory capital requirement.

The regression uses one observation per quarter. Its response is the annualized charge-off rate as a fraction and its predictor is contemporaneous delinquency in percentage points. A positive slope describes association. The table reports Bartlett HAC standard errors with four quarterly lags. The public files contain no application decisions, vintage cells, loan-level cures or default balances, so they cannot validate those models.

## Run locally

Use current stable Rust with rustfmt and Clippy. Verification also uses Clang, Python 3.11+ with NumPy, pandas, SciPy and statsmodels, and base R when Rscript is available. The script uses `/tmp/sota-venv/bin/python` if present and falls back to `python3`. Set `PYTHON` to an interpreter path to override it.

```sh
cargo build --release --locked
target/release/creditlgd --help
target/release/creditlgd infer hac:4 --file data/fed_chgdel_quarterly.csv chg_total/100 1 1 del_total
target/release/creditlgd infer hc3 --file data/fed_chgdel_quarterly.csv chg_cc/100 1 1 del_cc
target/release/creditlgd frye 0.03 0.45 0.16 0.08
./scripts/verify.sh
```

Fit commands accept numeric, whitespace-delimited stdin or a trailing `--file PATH FIELD...`. Use a headered CSV or a `.json` array of objects. Specify columns in input order. A literal `1` inserts a constant and `field/divisor` rescales a column. In the examples the first constant is the weight and the second is the intercept. File imports count and omit rows with missing selected fields, including blanks, dots, NA, N/A, NaN, null or absent JSON keys. Quote NaN in JSON. Malformed numbers, infinities and unknown columns fail. The credit card command omits 24 incomplete quarters. Review missingness before relying on complete-case results.

```sh
printf '%s\n' '[{"drawn":40,"limit":80,"balance":60},{"drawn":20,"limit":60,"balance":30}]' > target/lines.json
target/release/creditlgd ccf 0 --file target/lines.json drawn limit balance 1
```

The CLI prints diagnostics. Library designs are row-major with explicit intercepts. For example, the same data can be used for a strict CCF fit and a balance prediction.

```rust
use creditlgd_core::{ead, fit_ccf, Result};

fn exposure() -> Result<f64> {
    let lines = [[40., 80., 60.], [20., 60., 30.]];
    let fit = fit_ccf(&lines, &[1., 1.], 0.)?;
    ead(10., 50., fit.predict(&[1.])?)
}
```

### Fit commands

X and Z stand for feature columns. Outcomes are −1 for rejected, 0 for good and 1 for bad.

| Arguments | Input columns |
|---|---|
| `logit RIDGE` | target, weight, X |
| `infer METHOD` | target, weight, cluster ID for CRV methods only, X |
| `hard RIDGE RATE CUTOFF` or `cutoff RIDGE CUTOFF` | outcome, predicted PD, X |
| `fuzzy RIDGE RATE MULTIPLIER` | outcome, predicted PD, X |
| `parcel RIDGE RATE SEED M0 [CUT1 M1 ...]` | outcome, predicted PD, X |
| `selection RIDGE Z_WIDTH` | outcome, Z for acceptance, X for default |
| `apc RIDGE` | age, origination period, defaults, accounts at risk |
| `fractional RIDGE` or `beta RIDGE` | cure flag (1 for cured), loss fraction, X |
| `ccf RIDGE` or `capped-ccf RIDGE` | drawn, limit, balance at default, X |
| `calibrate` | standardized favorable factor, observed default fraction, exposure count |

### Estimation and inference

Logit uses damped Newton iterations. At zero ridge the solver scales columns by their maximum absolute value, then takes the SVD of the square-root weighted design. Singular values at or below `largest × max(n, p) × machine epsilon` are dropped. Aliased coefficients follow the minimum-norm convention on scaled columns. Interpret estimable combinations. Positive ridge penalizes original coefficients, including the intercept. Other likelihoods use inverse BFGS. The common penalty is `RIDGE × ||b||² / 2` on the summed objective, including transformed correlation and log precision when present.

`infer` fits unpenalized binary or fractional logit with positive analytic weights. It reports the covariance matrix in row order, standard errors, rank, retained condition number, maximum leverage, weighted Brier score, gradient and objective. Choose a method based on the sampling design.

* `info` returns inverse information. `hc0` through `hc3` use the score sandwich with raw, degrees-of-freedom, or leverage adjustments.
* `crv1`, `crv2` and `crv3` require nonnegative integer cluster IDs. CRV1 uses G/(G−1) × (n−1)/(n−rank). CRV2 and CRV3 adjust standardized working residuals by the inverse square root or inverse of the cluster residual-maker block. CRV3 includes (G−1)/G. These are linearized GLM corrections. Singular adjustments fail.
* `hac:4` uses four Bartlett lags without a degrees-of-freedom multiplier. Rows must already be in time order and equally spaced after omissions.
* `boot:999:42` uses 999 IID pairs refits with seed 42. Rank changes and failed refits stop the bootstrap. Use an appropriate dependent-data method for serial or grouped samples.

## Model conventions

- **Reject inference.** `RATE` is population rejection probability. Each sampled reject gets weight `(accepted / rejected) × RATE / (1 − RATE)`. Hard inference assigns bad at or above the cutoff. Fuzzy inference uses a fractional target capped at one, equivalent to two complementary weighted rows. Parceling rounds the expected bad count in each band using its accepted bad rate times the band multiplier, capped at one. Seeded sampling assigns labels without replacement. Cut points belong to the upper band. The separate `cutoff_weights` API expands accepted classes only.
- **Binary Heckman selection.** With selection index a, outcome index b and sign s equal to +1 for bad or −1 for good, accepted likelihood is Φ₂(a, sb, sρ). Rejected likelihood is Φ(−a). Joint estimation uses angular Gauss–Legendre quadrature, analytic scores and ρ = tanh(η). Rejected PD is Φ₂(−a, b, −ρ) / Φ(−a). Supply a defensible exclusion variable in Z.
- **Vintage APC.** Binomial log odds equal intercept + age + period + cohort effects. Period equals cohort plus age in the same integer time unit. Each effect sums to zero over observed levels. Period has zero linear slope, allocating drift to maturity and origination quality. Positive ridge is required. Period measures shared calendar variation under this convention, without causal attribution.
- **Workout and severity.** `workout` returns 1 − Σ net recovery / (1 + annual effective rate)ᵗ / EAD, with t in years and costs negative. Raw losses remain unclipped. For regression supply losses in [0, 1] and zero loss for cures. LGD equals (1 − cure probability) times uncured mean loss. Choose fractional logit or an inflated Beta model with mean (1 − p₀)[p₁ + (1 − p₁)μ], where p₁ is conditional on positive loss. Both masses and μ have logit links. Interior shapes are μκ and (1 − μ)κ with fitted constant precision κ.
- **Downturn linkage.** With Q = Φ⁻¹, long-run PD p, long-run LGD L and conditional PD d, [Frye–Jacobs](https://www.chicagofed.org/~/media/others/people/research-resources/frye-jon/frye-lgd-as-a-function-of-the-default-rate-091013-pdf.pdf) gives Φ(Q(d) − [Q(p) − Q(pL)] / √(1 − ρ)) / d. Supply a long-run baseline to avoid stressing the same risk twice.
- **Revolving lines.** Realized LEQ = (default balance − drawn) / (limit − drawn). Fractional logit weights each CCF by undrawn availability. Fully drawn lines and out-of-range ratios require separate treatment before fitting. Predicted EAD = drawn + CCF × (limit − drawn).
- **Vasicek.** For supplied asset correlation ρ and systematic factor z, point-in-time PD is Φ((Q(TTC) − √ρ z) / √(1 − ρ)). The inverse is Φ(√(1 − ρ) Q(PIT) + √ρ z). Positive factors represent favorable conditions.

`cutoff` fits on class-expanded accepts. `Vintage::predict` accepts an optional replacement period effect on the log-odds scale and rejects unknown age and cohort levels. `capped-ccf` explicitly excludes fully drawn lines, caps realized LEQ to [0,1] and reports the affected counts. `calibrate` fits a binomial probit with intercept a and favorable factor slope b. It returns correlation b²/(1+b²) and TTC PD Φ(a/√(1+b²)). Supply an externally standardized factor. A positive slope or separated sample is rejected.

## Same-host benchmark

The [measurement receipt](benchmarks/results.json) includes versions, hashes, all nine samples, reference outputs and errors. Each replay applies 167 rates to 4,267 banks, covering **712,589 bank-scenario pairs**. A call returns all 167 aggregate gaps. Tables are generated from the receipt.

<!-- timings -->
| Kernel | Engine | Median ms | Rust speedup | Checksum | Absolute checksum error | Worst scenario error |
|---|---|---:|---:|---:|---:|---:|
| Scan | Rust | 0.173154100 | 1.00× | 11640.051204380898 | 0 | 1.42e-13 |
| Scan | Clang | 0.198100000 | 1.14× | 11640.051204380898 | 0 | 1.42e-13 |
| Scan | NumPy | 0.501779200 | 2.90× | 11640.051204380898 | 0 | 2.84e-14 |
| Scan | R | 2.400000000 | 13.86× | 11640.051204380899 | 1.82e-12 | 3.13e-13 |
| Indexed | Rust | 0.000121662 | 1.00× | 11640.051204380889 | 9.09e-12 | 8.53e-14 |
| Indexed | Clang | 0.000140600 | 1.16× | 11640.051204380889 | 9.09e-12 | 8.53e-14 |
| Indexed | NumPy | 0.002788242 | 22.92× | 11640.05120438089 | 7.28e-12 | 8.53e-14 |
| Indexed | R | 0.007700000 | 63.29× | 11640.05120438089 | 7.28e-12 | 8.53e-14 |

Median Rust index build took 0.150583 ms.
<!-- /timings -->

The single-threaded scan visits every pair. Rust uses eight accumulation lanes and shares loan and equity-buffer loads between pairs of scenarios. Clang uses eight lanes and a scalar remainder. NumPy broadcasts into reusable storage and R uses vectorized arithmetic per rate. The library also supports scoped parallel scans for large jobs.

For repeated queries on a fixed book, the index sorts banks by buffer divided by loans and stores cumulative loans and buffers. Each query locates the crossing point and evaluates one linear expression. Zero-loan banks contribute a constant. The native engines cache prefixes in 65,536 buckets with binary search for collisions. NumPy uses searchsorted and R uses findInterval. Rebuild after changing the book or floor. The native directory costs about 2 MiB. The indexed kernel measures a warm query batch and excludes construction.

On the recorded Apple M4 run, Rust used release optimization, fat LTO, one codegen unit and native CPU targeting. Clang used `-O3 -mcpu=native -ffp-contract=off`. Each engine warms up three times, then measures nine in-process batches of 10 scans or 10,000 indexed calls and divides by the batch count. Startup, file reads, data preparation and printing are outside the timers. Speedup divides each median by Rust's median for that kernel. Errors compare each scenario and the sum of all gaps in USD billions against a direct Python math.fsum reduction. The absolute tolerance is 1e−10. This checksum adds mutually exclusive scenarios and has no portfolio interpretation.

`./scripts/verify.sh` writes fresh measurements to `target/results.json` and checks published tables. `./scripts/verify.sh --record` replaces the tracked receipt and tables. All checks run locally.

## Limits

Timings cover the stress calculation only. Full scans can fall short of 10× versus NumPy and native rankings can vary between runs. The 1e−10 gate covers stress outputs and the independent empirical inference comparisons. Nonlinear optimizer checks use separate tolerances. Inference is available for individual logit fits, without joint uncertainty propagation through the two-stage LGD, selection or APC models. Dense solvers need quadratic parameter storage. Extreme Gaussian tails, near separation, weak exclusion restrictions and sparse vintage coverage require review. The checks do not establish regulatory approval, predictive accuracy or equivalence to a specific SAS release.
