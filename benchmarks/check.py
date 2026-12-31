"""Independent likelihood checks and measured historical stress replay."""

import ast
import hashlib
import math
import os
import shutil
import sys
import pandas as pd
import statsmodels.api as sm
import json
import platform
import re
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import betaln, expit, ndtr, ndtri


def run(*args, rows=()):
    data = "".join(" ".join(map(str, row)) + "\n" for row in rows)
    return subprocess.check_output(args, text=True, input=data).strip()


def fit(method, rows, *args):
    return run("target/release/creditlgd", method, "0.1", *args, rows=rows)


def coefs(output):
    return [
        ast.literal_eval(v) for v in re.findall(r"coefficients: (\[[^\]]+\])", output)
    ]


def compare(fun, estimate):
    result = minimize(fun, np.zeros(len(estimate)), method="BFGS", tol=1e-7)
    np.testing.assert_allclose(result.x, estimate, atol=3e-6, rtol=1e-6)
    assert np.linalg.norm(result.jac, np.inf) < 1e-5


def logistic(x, y, w=1):
    def objective(b):
        z = x @ b
        return np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.05 * (b @ b)

    return objective


def parity():
    cli = "target/release/creditlgd"
    assert float(run(cli, "ead", "1", "3", "0.5")) == 2
    assert float(run(cli, "leq", "1", "3", "2")) == 0.5
    for method, args in [("hard", ("0.5",)), ("fuzzy", ("1",)), ("parcel", ("7", "1"))]:
        rows = [(1, 0, 1), (0, 1, 1), (-1, 0.25, 1), (-1, 0.75, 1)]
        output = fit(method, rows, "0.75", *args)
        np.testing.assert_equal(coefs(output), [[0.0]])
        assert "weights: [1.0, 1.0, 3.0, 3.0]" in output
    for factor in (-3, 0, 2):
        pd, rho, lgd = 0.03, 0.16, 0.45
        conditional = lambda p, rho=rho, factor=factor: ndtr(
            (ndtri(p) - np.sqrt(rho) * factor) / np.sqrt(1 - rho)
        )
        d = conditional(pd)
        for method, args, expected in [
            ("pit", (pd, rho, factor), d),
            ("ttc", (d, rho, factor), pd),
            ("frye", (pd, lgd, rho, d), conditional(pd * lgd) / d),
            (
                "workout",
                (100, 0.06, 0.5, 32, 1, -2),
                1 - (32 / np.sqrt(1.06) - 2 / 1.06) / 100,
            ),
        ]:
            value = float(run("target/release/creditlgd", method, *map(str, args)))
            np.testing.assert_allclose(value, expected, rtol=1e-11)

    # Numerical integration grids exercise boundaries, not empirical loan records.
    loss = np.arange(9) / 8
    loss = np.r_[loss, 0.0, 0.0]
    cured = np.arange(len(loss)) >= 9
    x = np.column_stack((np.ones(len(loss)), np.arange(len(loss)) % 3 - 1))
    rows = np.column_stack((cured, loss, x))
    cure, frac = coefs(fit("fractional", rows))
    compare(logistic(x, cured), cure)
    compare(logistic(x, loss, ~cured), frac)
    beta = fit("beta", rows)
    cure2, zero, one, mean = coefs(beta)
    np.testing.assert_equal(cure, cure2)
    compare(logistic(x, loss == 0, ~cured), zero)
    compare(logistic(x, loss == 1, loss > 0), one)
    precision = float(beta.split("precision: ")[1].split()[0])

    def interior(b):
        k = np.exp(b[-1])
        mu = expit(x[1:8] @ b[:-1])
        a, z = k * mu, k * (1 - mu)
        y = loss[1:8]
        return np.sum(
            betaln(a, z) - (a - 1) * np.log(y) - (z - 1) * np.log1p(-y)
        ) + 0.05 * (b @ b)

    compare(interior, [*mean, np.log(precision)])
    w = np.arange(1, len(loss) + 1)
    compare(
        logistic(x, loss, w),
        coefs(fit("ccf", np.column_stack((w, 2 * w, w * (1 + loss), x))))[0],
    )

    labels = [-1, -1, 0, -1, 0, 1, 0, 1, 1]
    z = np.column_stack((np.ones(9), np.repeat([-1.0, 0.0, 1.0], 3)))
    fitted = fit("selection", np.column_stack((labels, z, np.ones(9))), "2")
    acceptance, outcome = [
        ast.literal_eval(v) for v in re.findall(r"\[[^\]]+\]", fitted)
    ]
    rho = float(fitted.split("correlation: ")[1].split(",")[0])
    estimate = [*acceptance, *outcome, np.arctanh(rho)]

    def selection(b):
        value = 0.05 * (b @ b)
        r = np.tanh(b[-1])
        for a, label in zip(z @ b[:2], labels):
            prob = ndtr(-a)
            if label >= 0:

                def integrand(t, label=label):
                    return (
                        np.exp(-t * t / 2)
                        / np.sqrt(2 * np.pi)
                        * ndtr((2 * label - 1) * (b[2] + r * t) / np.sqrt(1 - r * r))
                    )

                prob = quad(integrand, -a, np.inf, epsabs=1e-12)[0]
            value -= np.log(prob)
        return value

    compare(selection, estimate)
    cells = [(i, j, (i * i + j + 1) % 5, 8) for i in range(3) for j in range(3)]
    out = fit("apc", cells)
    age, period, cohort = [
        np.array(ast.literal_eval(v))[:, 1] for v in re.findall(r"\[[^\]]+\]", out)
    ]
    intercept = float(out.split("intercept: ")[1].split(",")[0])
    np.testing.assert_allclose(
        [age.sum(), period.sum(), cohort.sum(), period @ np.arange(5)], 0, atol=1e-12
    )
    design = np.array(
        [[1, *np.eye(3)[i], *np.eye(5)[i + j], *np.eye(3)[j]] for i, j, _, _ in cells]
    )
    for block in (design[:, 1:4], design[:, 4:9], design[:, 9:]):
        block -= block.mean(axis=1, keepdims=True)
    t = np.arange(-2.0, 3.0)
    design[:, 4:9] -= np.outer(design[:, 4:9] @ t, t) / (t @ t)
    compare(
        logistic(design, np.array(cells)[:, 2] / 8, 8),
        [intercept, *age, *period, *cohort],
    )


def inference_checks(fed):
    cli = "target/release/creditlgd"
    x = np.column_stack((np.ones(len(fed)), fed.del_total))
    y = fed.chg_total.to_numpy() / 100
    ref = sm.GLM(y, x, family=sm.families.Binomial()).fit(tol=1e-14)
    out = run(
        cli,
        "infer",
        "hac:4",
        "--file",
        "data/fed_chgdel_quarterly.csv",
        "chg_total/100",
        "1",
        "1",
        "del_total",
    )
    beta = coefs(out)[0]
    np.testing.assert_allclose(beta, ref.params, rtol=0, atol=1e-10)

    def field(name, output):
        return np.array(
            ast.literal_eval(output.split(name + ": ")[1].split("]")[0] + "]")
        )

    se = field("standard_errors", out)
    ref_hac = sm.stats.sandwich_covariance.cov_hac(ref, nlags=4, use_correction=False)
    np.testing.assert_allclose(
        field("covariance", out), ref_hac.ravel(), rtol=0, atol=1e-10
    )

    # Check small-rank implementation against full observation-space hat blocks.
    n = len(y)
    ids = np.arange(n) // 4
    w = 1 + np.arange(n) % 3
    weighted = sm.GLM(y, x, family=sm.families.Binomial(), var_weights=w).fit(tol=1e-14)
    mu = weighted.predict()
    v = w * mu * (1 - mu)
    z = x * np.sqrt(v[:, None])
    bread = np.linalg.inv(z.T @ z)
    hat = z @ bread @ z.T
    scores = x * (w * (y - mu))[:, None]
    errors = {}
    for name in ["info", "hc0", "hc1", "hc2", "hc3", "crv1", "crv2", "crv3"]:
        if name.startswith("crv"):
            rows = np.column_stack((y, w, ids, x))
            groups = np.unique(ids)
            sums = []
            for g in groups:
                idx = ids == g
                a = np.eye(idx.sum()) - hat[idx][:, idx]
                d, q = np.linalg.eigh(a)
                adjust = (q * d ** {"crv1": 0, "crv2": -0.5, "crv3": -1}[name]) @ q.T
                sums.append(
                    z[idx].T @ adjust @ (w[idx] * (y[idx] - mu[idx]) / np.sqrt(v[idx]))
                )
            size = len(groups)
            scale = {
                "crv1": size / (size - 1) * (n - 1) / (n - 2),
                "crv2": 1,
                "crv3": (size - 1) / size,
            }[name]
            meat = np.array(sums).T @ sums * scale
        else:
            rows = np.column_stack((y, w, x))
            exponent = {"hc2": 1, "hc3": 2}.get(name, 0)
            meat = scores.T @ (scores / (1 - hat.diagonal()[:, None]) ** exponent)
            if name == "hc1":
                meat *= n / (n - 2)
        expected = bread if name == "info" else bread @ meat @ bread
        actual = field("covariance", run(cli, "infer", name, rows=rows))
        errors[name] = float(np.max(np.abs(actual - expected.ravel())))
        assert errors[name] <= 1e-10, (name, errors[name])

    return {
        "fractional_logit": beta,
        "hac4_se": se.tolist(),
        "statsmodels_max_coef_error": float(np.max(np.abs(ref.params - beta))),
        "statsmodels_max_hac_error": float(
            np.max(np.abs(ref_hac.ravel() - field("covariance", out)))
        ),
        "weighted_covariance_max_errors": errors,
    }


def numpy_runs(l, buffer, rates):
    scratch = np.empty((len(rates), len(l)))

    def full():
        np.multiply(l, rates[:, None], out=scratch)
        np.subtract(scratch, buffer, out=scratch)
        np.maximum(scratch, 0, out=scratch)
        return scratch.sum(axis=1)

    pos = np.flatnonzero(l > 0)
    idx = pos[np.argsort(buffer[pos] / l[pos], kind="stable")]
    knots = buffer[idx] / l[idx]
    pl = np.r_[0.0, l[idx].cumsum()]
    pb = np.r_[0.0, buffer[idx].cumsum()] - np.maximum(-buffer[l == 0], 0).sum()

    def indexed():
        j = knots.searchsorted(rates)
        return np.maximum(pl[j] * rates - pb[j], 0)

    for kernel, repeats in [(full, 10), (indexed, 10000)]:
        for i in range(12):
            start = time.perf_counter_ns()
            for _ in range(repeats):
                gaps = kernel()
            ns = (time.perf_counter_ns() - start) / repeats
            if i >= 3:
                yield ns, gaps


def parse(lines):
    for line in lines.splitlines():
        ns, *values = map(float, line.split())
        yield ns, np.array(values)


def summarize(samples, reference):
    result = {}
    for name, runs in samples.items():
        assert len(runs) == 9
        ns, values = zip(*runs)
        assert min(ns) > 0 and all(v.shape == reference.shape for v in values)
        sums = [math.fsum(v) for v in values]
        diff = float(np.max(np.abs(np.stack(values) - reference)))
        error = max(abs(s - math.fsum(reference)) for s in sums)
        assert diff <= 1e-10 and error <= 1e-10, (name, diff, error)
        result[name] = {
            "ns_per_call": ns,
            "median_ms": statistics.median(ns) / 1e6,
            "checksum": sums[0],
            "max_checksum_error": error,
            "max_scenario_error": diff,
            "max_vs_rust": float(
                np.max(np.abs(np.stack(values) - samples["Rust"][0][1]))
            ),
        }
        assert result[name]["max_vs_rust"] <= 1e-10
    for row in result.values():
        row["rust_speedup"] = row["median_ms"] / result["Rust"]["median_ms"]
    return result


def tables(result):
    e = result["empirical"]
    lines = [
        "| Quantity | Value |",
        "|---|---:|",
        f"| Banks at September 2026, including zero net loans | {e['banks']:,} ({e['zero_net_loans']} zero) |",
        f"| Total net loans, USD billions | {e['loans_bn']:,.3f} |",
        f"| Quarters, 1985 Q1 through 2026 Q3 | {e['quarters']} |",
        f"| Mean annualized net charge-off rate | {e['mean_pct']:.4f}% |",
        f"| Peak rate and quarter | {e['peak_pct']:.2f}% in {e['peak']} |",
        f"| 2026 Q3 rate | {e['latest_pct']:.2f}% |",
        f"| Equity gap at zero loss, USD billions | {e['base_gap']:.3f} |",
        f"| Gap at peak rate, USD billions | {e['peak_gap']:.3f} |",
        f"| Gap at latest rate, USD billions | {e['latest_gap']:.3f} |",
        f"| Logit intercept (HAC SE) | {e['fractional_logit'][0]:.6f} ({e['hac4_se'][0]:.6f}) |",
        f"| Logit slope per delinquency percentage point (HAC SE) | {e['fractional_logit'][1]:.6f} ({e['hac4_se'][1]:.6f}) |",
    ]
    timings = [
        "| Kernel | Engine | Median ms | Rust speedup | Checksum | Absolute checksum error | Worst scenario error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for kernel, engines in result["kernels"].items():
        for name, r in engines.items():
            timings.append(
                f"| {kernel} | {name} | {r['median_ms']:.9f} | {r['rust_speedup']:.2f}× | "
                f"{r['checksum']:.17g} | {r['max_checksum_error']:.3g} | {r['max_scenario_error']:.3g} |"
            )
    timings += [
        "",
        f"Median Rust index build took {statistics.median(result['rust_build_ns']) / 1e6:.6f} ms.",
    ]
    return {"empirical": lines, "timings": timings}


def main():
    parity()
    manifest = Path("data/MANIFEST.md").read_text()
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in Path("data").glob("*.csv")
    }
    assert len(hashes) == 2 and all(s in manifest for s in hashes.values())
    banks = pd.read_csv("data/fdic_call_2026q3.csv")
    fed = pd.read_csv("data/fed_chgdel_quarterly.csv")
    assert (
        banks.shape == (4267, 65)
        and banks.CERT.is_unique
        and (banks.REPDTE == 20260930).all()
    )
    assert fed.shape == (167, 17) and list(fed.quarter) == [
        f"{1985 + t // 4}:{1 + t % 4}" for t in range(167)
    ]
    empirical = inference_checks(fed)
    loans, equity, assets = [
        banks[c].to_numpy() / 1e6 for c in ("LNLSNET", "EQ", "ASSET")
    ]
    buffer = equity - 0.08 * assets
    rates = fed.chg_total.to_numpy() / 100
    data = np.concatenate((loans, equity, assets, rates)).astype("<f8")
    assert np.isfinite(data).all() and sys.byteorder == "little"
    data.tofile("target/stress.bin")
    # Independent direct sum, no threshold index or native reduction order.
    reference = np.array([math.fsum(np.maximum(loans * r - buffer, 0)) for r in rates])
    peak = rates.argmax()
    empirical.update(
        banks=len(banks),
        zero_net_loans=int((loans == 0).sum()),
        loans_bn=math.fsum(loans),
        quarters=len(fed),
        mean_pct=fed.chg_total.mean(),
        peak_pct=fed.chg_total[peak],
        peak=fed.quarter[peak].replace(":", " Q"),
        latest_pct=fed.chg_total.iloc[-1],
        base_gap=math.fsum(np.maximum(-buffer, 0)),
        peak_gap=reference[peak],
        latest_gap=reference[-1],
    )
    args = (str(len(banks)), str(len(fed)))
    rust = subprocess.run(
        ["target/release/kernel", *args], capture_output=True, text=True, check=True
    )
    samples = {
        "Rust": list(parse(rust.stdout)),
        "Clang": list(parse(run("target/reference", *args))),
        "NumPy": list(numpy_runs(loans, buffer, rates)),
    }
    if shutil.which("Rscript"):
        samples["R"] = list(
            parse(run("Rscript", "--vanilla", "benchmarks/reference.R", *args))
        )
    assert all(len(v) == 18 for v in samples.values())
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": run("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.machine(),
        "logical_cpus": os.cpu_count(),
        "rustc": run("rustc", "-V"),
        "rustflags": os.environ.get("RUSTFLAGS"),
        "clang": run("clang", "--version").splitlines()[0],
        "c_flags": os.environ["CFLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "statsmodels": sm.__version__,
        "R": run("Rscript", "--version") if "R" in samples else None,
        "sha256": hashes,
        "input_f64le_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        "empirical": empirical,
        "bank_scenarios": len(loans) * len(rates),
        "equity_floor": 0.08,
        "warmups": 3,
        "runs": 9,
        "calls_per_run": {"scan": 10, "indexed": 10000},
        "reference_checksum": math.fsum(reference),
        "reference_gaps_bn": reference.tolist(),
        "rust_build_ns": list(map(int, rust.stderr.split())),
        "kernels": {
            k: summarize({name: v[i : i + 9] for name, v in samples.items()}, reference)
            for k, i in [("Scan", 0), ("Indexed", 9)]
        },
    }
    assert len(result["rust_build_ns"]) == 9
    print("\n".join(tables(result)["timings"]))
    receipt = Path("benchmarks/results.json")
    readme = Path("README.md")
    if "--record" in sys.argv:
        receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        Path("target/results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        saved = json.loads(receipt.read_text())
        assert (
            saved["sha256"] == hashes
            and saved["input_f64le_sha256"] == result["input_f64le_sha256"]
        )
        np.testing.assert_allclose(
            saved["reference_gaps_bn"], reference, rtol=0, atol=1e-10
        )
    doc = readme.read_text()
    for label, body in tables(json.loads(receipt.read_text())).items():
        start, end = f"<!-- {label} -->", f"<!-- /{label} -->"
        block = "\n".join([start, *body, end])
        if "--record" in sys.argv:
            assert doc.count(start) == doc.count(end) == 1
            doc = re.sub(start + ".*?" + end, block, doc, flags=re.S)
        else:
            assert block in doc, "README table diverges from receipt"
    if "--record" in sys.argv:
        readme.write_text(doc)


if __name__ == "__main__":
    main()
