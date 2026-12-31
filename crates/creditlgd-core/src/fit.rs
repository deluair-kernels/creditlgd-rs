use super::*;

#[derive(Debug, Clone)]
pub struct Fit {
    pub coefficients: Vec<f64>,
    pub objective: f64,
    pub iterations: usize,
    pub gradient_max: f64,
}
impl Fit {
    pub fn predict(&self, x: &[f64]) -> Result<f64> {
        check(x.len() == self.coefficients.len() && x.iter().all(|t| t.is_finite()))?;
        let v = dot(x, &self.coefficients);
        check(v.is_finite())?;
        Ok(sigmoid(v))
    }
}

// Inverse BFGS on the summed penalized negative log likelihood.
pub(crate) fn minimize(
    n: usize,
    ridge: f64,
    eval: impl Fn(&[f64], &mut [f64]) -> f64,
) -> Result<Fit> {
    check(n > 0 && ridge.is_finite() && ridge >= 0.)?;
    let score = |x: &[f64], g: &mut [f64]| {
        g.fill(0.);
        let f = eval(x, g);
        for (v, b) in g.iter_mut().zip(x) {
            *v += ridge * b
        }
        f + 0.5 * ridge * dot(x, x)
    };
    let mut x = vec![0.; n];
    let mut g = x.clone();
    let mut y = x.clone();
    let mut d = x.clone();
    let mut next = x.clone();
    let mut hg = x.clone();
    let mut h = vec![0.; n * n];
    for i in 0..n {
        h[i * n + i] = 1.;
    }
    let mut f = score(&x, &mut g);
    for k in 0..500 {
        if !f.is_finite() || g.iter().any(|a| !a.is_finite()) {
            return Err("nonfinite objective");
        }
        let norm = g.iter().fold(0_f64, |s, v| s.max(v.abs()));
        if norm <= 1e-7 + 1e-10 * f.abs() {
            return Ok(Fit {
                coefficients: x,
                objective: f,
                iterations: k,
                gradient_max: norm,
            });
        }
        for i in 0..n {
            d[i] = -dot(&h[i * n..][..n], &g)
        }
        let slope = dot(&g, &d);
        let mut step = 1.;
        loop {
            for i in 0..n {
                next[i] = x[i] + step * d[i]
            }
            let val = score(&next, &mut y);
            if val.is_finite() && val <= f + 1e-4 * step * slope {
                f = val;
                break;
            }
            step *= 0.5;
            if step < 1e-16 {
                return Err("line search failed");
            }
        }
        for i in 0..n {
            d[i] *= step;
            std::mem::swap(&mut g[i], &mut y[i]);
            y[i] = g[i] - y[i]
        }
        std::mem::swap(&mut x, &mut next);
        let sy = dot(&d, &y);
        if sy > 1e-18 {
            for i in 0..n {
                hg[i] = dot(&h[i * n..][..n], &y)
            }
            let c = 1. + dot(&y, &hg) / sy;
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += (c * d[i] * d[j] - hg[i] * d[j] - d[i] * hg[j]) / sy
                }
            }
        }
    }
    Err("optimizer did not converge")
}

pub fn logit(x: &[f64], y: &[f64], weights: &[f64], ridge: f64) -> Result<Fit> {
    check(
        !y.is_empty()
            && !x.is_empty()
            && x.len().is_multiple_of(y.len())
            && weights.len() == y.len()
            && x.iter().all(|v| v.is_finite())
            && y.iter().copied().all(unit)
            && weights.iter().all(|v| v.is_finite() && *v >= 0.)
            && weights.iter().any(|v| *v > 0.),
    )?;
    let p = x.len() / y.len();
    minimize(p, ridge, |b, g| {
        let mut loss = 0.;
        for ((row, &t), &w) in x.chunks_exact(p).zip(y).zip(weights) {
            let z = dot(row, b);
            loss += w * (softplus(z) - t * z);
            let e = w * (sigmoid(z) - t);
            for j in 0..p {
                g[j] += e * row[j]
            }
        }
        loss
    })
}
