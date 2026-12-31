# creditlgd-rs

Rust estimators for reject inference, vintage default rates, loss given default (LGD) and revolving exposure at default (EAD). The core uses double precision and one runtime dependency, `libm`. The CLI reads whitespace-delimited numeric rows from standard input.

## Run

Use a current stable Rust toolchain with rustfmt and Clippy. Local verification also requires Clang and uv with Python 3.11 or later.

```sh
cargo build --release
target/release/creditlgd --help
target/release/creditlgd frye 0.03 0.45 0.16 0.08
scripts/verify.sh
```

The arithmetic example maps a 3% long-run probability of default (PD), 45% long-run LGD, 0.16 asset correlation and 8% conditional PD to a conditional LGD of 0.48380663761712783.

Depend on `creditlgd-core` by path or Git. Supply row-major features, including an explicit column of ones if fitting an intercept. Use fractions for probabilities and rates.

```rust
use creditlgd_core::{ead, fit_ccf, Result};

fn exposure(training: &[[f64; 3]], design: &[f64], features: &[f64],
            drawn: f64, limit: f64, ridge: f64) -> Result<f64> {
    let model = fit_ccf(training, design, ridge)?;
    ead(drawn, limit, model.predict(features)?)
}
```

### Fit commands

Run `target/release/creditlgd apc 0.1 < cells.txt` for a vintage fit. Omit headers. Each line must have the same width. X and Z denote feature columns. Outcome codes are −1 for rejected, 0 for good and 1 for bad.

| Arguments | Input columns |
|---|---|
| `logit RIDGE` | target, weight, X |
| `hard RIDGE RATE CUTOFF` | outcome, predicted PD, X |
| `fuzzy RIDGE RATE MULTIPLIER` | outcome, predicted PD, X |
| `parcel RIDGE RATE SEED M0 [CUT1 M1 ...]` | outcome, predicted PD, X |
| `selection RIDGE Z_WIDTH` | outcome, Z for acceptance, X for default |
| `apc RIDGE` | age, origination period, defaults, accounts at risk |
| `fractional RIDGE` or `beta RIDGE` | cure flag (1 for cured), loss fraction, X |
| `ccf RIDGE` | drawn, limit, balance at default, X |

Fits report coefficients, penalized objective, iteration count and maximum absolute gradient. The CLI prints Rust diagnostic structures. Use the library for typed output. The optimizer minimizes summed negative log likelihood plus `RIDGE × ||b||² / 2` by inverse BFGS. The penalty includes intercepts, log precision and transformed correlation where present. Scale features and choose the penalty for the weight units.

## Model conventions

- **Reject inference.** `RATE` is population rejection probability. Each sampled reject gets weight `(accepted / rejected) × RATE / (1 − RATE)`. Hard inference assigns bad at or above the cutoff. Fuzzy inference uses a fractional target capped at one, equivalent to two complementary weighted rows. Parceling rounds the expected bad count in each band using its accepted bad rate times the band multiplier, capped at one. Seeded sampling assigns labels without replacement. Cut points belong to the upper band. The separate `cutoff_weights` API expands accepted classes only.
- **Binary Heckman selection.** With selection index a, outcome index b and sign s equal to +1 for bad or −1 for good, accepted likelihood is Φ₂(a, sb, sρ). Rejected likelihood is Φ(−a). Joint estimation uses angular Gauss–Legendre quadrature, analytic scores and ρ = tanh(η). Rejected PD is Φ₂(−a, b, −ρ) / Φ(−a). Supply a defensible exclusion variable in Z.
- **Vintage APC.** Binomial log odds equal intercept + age + period + cohort effects. Period equals cohort plus age in the same integer time unit. Each effect sums to zero over observed levels. Period has zero linear slope, allocating drift to maturity and origination quality. Positive ridge is required. Period measures shared calendar variation under this convention, without causal attribution.
- **Workout and severity.** `workout` returns 1 − Σ net recovery / (1 + annual effective rate)ᵗ / EAD, with t in years and costs negative. Raw losses remain unclipped. For regression supply losses in [0, 1] and zero loss for cures. LGD equals (1 − cure probability) times uncured mean loss. Choose fractional logit or an inflated Beta model with mean (1 − p₀)[p₁ + (1 − p₁)μ], where p₁ is conditional on positive loss. Both masses and μ have logit links. Interior shapes are μκ and (1 − μ)κ with fitted constant precision κ.
- **Downturn linkage.** With Q = Φ⁻¹, long-run PD p, long-run LGD L and conditional PD d, [Frye–Jacobs](https://www.chicagofed.org/~/media/others/people/research-resources/frye-jon/frye-lgd-as-a-function-of-the-default-rate-091013-pdf.pdf) gives Φ(Q(d) − [Q(p) − Q(pL)] / √(1 − ρ)) / d. Supply a long-run baseline to avoid stressing the same risk twice.
- **Revolving lines.** Realized LEQ = (default balance − drawn) / (limit − drawn). Fractional logit weights each CCF by undrawn availability. Fully drawn lines and out-of-range ratios require separate treatment before fitting. Predicted EAD = drawn + CCF × (limit − drawn).
- **Vasicek.** For supplied asset correlation ρ and systematic factor z, point-in-time PD is Φ((Q(TTC) − √ρ z) / √(1 − ρ)). The inverse is Φ(√(1 − ρ) Q(PIT) + √ρ z). Positive factors represent favorable conditions.

## Portfolio benchmark

[Raw timings and toolchain](benchmarks/results.json) on Apple M5 Max. Each implementation sums EAD × PD × (1 − cure probability) × uncured severity over 1,048,576 points on the same binary-fraction grid. Three warmups precede 11 timed calls per implementation. Input preparation and process startup are outside the timer. NumPy reuses two scratch arrays. The native loops use eight accumulators. All checksums equal 6717092.849609375, independently verified with integer arithmetic.

| Implementation | Median ns | Median divided by Rust |
|---|---:|---:|
| Rust release | 615,542 | 1.00× |
| Clang -O3 | 872,000 | 1.42× |
| Python / NumPy | 1,251,959 | 2.03× |

These timings measure scoring with supplied probabilities. SciPy independently checks model fits. Local verification refreshes the JSON and timings vary by host.

## Limits

The numerical grid contains no borrower observations. Benchmark parity provides no evidence of predictive accuracy, regulatory approval or equivalence to a particular SAS release. Validate identification, calibration, recoveries and out-of-time stability on governed data. The library supplies no standard errors or macro factor estimates. Dense BFGS uses quadratic parameter storage. Separation, extreme Gaussian tails and nearly singular correlations can make fits unreliable. The allocation-free portfolio kernel expects prevalidated columns and checks lengths and finite output only.
