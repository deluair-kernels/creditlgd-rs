"""Independent likelihood checks and in-process, same-grid portfolio timings."""

import ast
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


def numpy_runs():
    i = np.arange(1 << 20)
    d = (i & 1023).astype(float)
    limit = d + (i >> 10) + 1
    c, p, q, s = [
        ((i >> shift) & 31) / scale
        for shift, scale in [(2, 32), (7, 512), (12, 32), (15, 32)]
    ]
    a, b = np.empty_like(d), np.empty_like(d)
    for j in range(14):
        start = time.perf_counter_ns()
        np.subtract(limit, d, out=a)
        a *= c
        a += d
        a *= p
        np.subtract(1, q, out=b)
        a *= b
        a *= s
        checksum = a.sum()
        elapsed = time.perf_counter_ns() - start
        if j >= 3:
            yield elapsed, float(checksum)


def native(path):
    for line in run(path).splitlines():
        ns, value = line.split()
        yield int(ns), float(value)


def main():
    parity()
    samples = {
        "rust": list(native("target/release/kernel")),
        "clang": list(native("target/reference")),
        "numpy": list(numpy_runs()),
    }
    checksum = samples["rust"][0][1]
    # Exact fixed-point reconstruction, independent of floating-point reductions.
    i = np.arange(1 << 20, dtype=np.int64)
    numerator = (
        ((i & 1023) * 32 + ((i >> 10) + 1) * ((i >> 2) & 31))
        * ((i >> 7) & 31)
        * (32 - ((i >> 12) & 31))
        * ((i >> 15) & 31)
    )
    assert checksum == int(numerator.sum()) / (32 * 512 * 32 * 32)
    for runs in samples.values():
        assert len(runs) == 11 and all(t > 0 and v == checksum for t, v in runs)
    med = {
        name: statistics.median(t for t, _ in runs) for name, runs in samples.items()
    }
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": run("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "rustc": run("rustc", "-V"),
        "clang": run("clang", "--version").splitlines()[0],
        "c_flags": "-O3 -ffp-contract=off",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "rows": 1 << 20,
        "warmups": 3,
        "runs": 11,
        "checksum": {k: v[0][1] for k, v in samples.items()},
        "times_ns": {k: [t for t, _ in v] for k, v in samples.items()},
        "median_ns": med,
        "rust_speedup": {k: v / med["rust"] for k, v in med.items()},
    }
    Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Parity passed", checksum, med, result["rust_speedup"])


if __name__ == "__main__":
    main()
