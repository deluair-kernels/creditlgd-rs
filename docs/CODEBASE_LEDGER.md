# Codebase ledger

## 2026-12-30 (America/New_York)

| Path | Responsibility |
|---|---|
| `crates/creditlgd-core/src/fit.rs` | Weighted fractional logit, penalized inverse BFGS, Armijo backtracking |
| `reject.rs` | Seeded band quotas, hard and fuzzy augmentation, class weights, binary selection likelihood |
| `vintage.rs` | Indexed binomial cells, centered effects, calendar drift projection |
| `risk.rs` | Cure and severity estimation, discounted recoveries, CCF, Vasicek, Frye–Jacobs, portfolio reduction |
| `crates/creditlgd-cli/src/main.rs` | Numeric stdin and scalar commands |
| `benchmarks/` | Rust and C timing binaries, NumPy reduction and independent SciPy objectives |

Verified locally with `scripts/verify.sh` on main. Release build, formatting, Clippy, five Rust integration tests, Python parity and workflow scan passed. The tests exercise reject mass and population odds, independent selection, raw exposure boundaries, tail rows and the conditional loss identity. SciPy refits the selection likelihood by conditional-normal integration and checks the projected APC model, severity components and weighted CCF. APC effects sum to zero and period is orthogonal to centered calendar time.

[Timing receipt](../benchmarks/results.json) records 11 measurements per implementation after three warmups. All 33 scoring checksums matched the integer reduction exactly. Timings exclude fitting. The grid tests arithmetic only. Empirical validation and institution-specific model governance remain outside this repository.
