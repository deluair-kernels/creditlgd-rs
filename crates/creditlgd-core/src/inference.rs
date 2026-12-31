//! Fractional logit with analytic weights and linearized sandwich inference.
use super::*;
use nalgebra::{DMatrix as Matrix, DVector as Vector};

#[derive(Clone, Copy, Debug)]
pub enum Covariance<'a> {
    Information,
    HC0,
    HC1,
    HC2,
    HC3,
    CRV1(&'a [u64]),
    CRV2(&'a [u64]),
    CRV3(&'a [u64]),
    Hac(usize),
    Bootstrap { draws: usize, seed: u64 },
}

#[derive(Debug)]
pub struct LogitReport {
    pub model: Fit,
    pub rank: usize,
    pub observations: usize,
    pub condition_number: f64,
    pub max_leverage: f64,
    pub brier: f64,
    pub covariance: Vec<f64>,
    pub standard_errors: Vec<f64>,
}

struct Solution {
    fit: Fit,
    design: Matrix<f64>,
    transform: Matrix<f64>,
    information: Matrix<f64>,
    condition: f64,
}

// Equilibrate first so that dollars and ratios can coexist. The SVD acts on
// sqrt(W) X directly, never on the normal equations. Ridge uses original units.
fn solve(x: &[f64], y: &[f64], w: &[f64], ridge: f64) -> Result<Solution> {
    validate_logit(x, y, w)?;
    check(ridge.is_finite() && ridge >= 0.)?;
    let n = y.len();
    let p = x.len() / n;
    let mut a = Matrix::from_row_slice(n, p, x);
    let mut scales = Vector::zeros(p);
    for (i, weight) in w.iter().enumerate() {
        if *weight == 0. {
            a.row_mut(i).fill(0.);
        }
    }
    for (j, mut col) in a.column_iter_mut().enumerate() {
        let scale = col.amax();
        scales[j] = if scale > 0. { 1. / scale } else { 1. };
        col *= scales[j];
    }
    check(a.iter().chain(scales.iter()).all(|v| v.is_finite()))?;
    let (basis, condition) = if ridge == 0. {
        let mut weighted = a.clone();
        for (i, mut row) in weighted.row_iter_mut().enumerate() {
            row *= w[i].sqrt();
        }
        let svd = weighted
            .try_svd(false, true, f64::EPSILON, 1000)
            .ok_or("SVD failed")?;
        let s = svd.singular_values;
        let tol = s[0] * f64::EPSILON * n.max(p) as f64;
        let rank = s.iter().take_while(|v| **v > tol).count();
        if rank == 0 {
            return Err("zero rank design");
        }
        let mut v = svd.v_t.unwrap().rows(0, rank).transpose();
        // Whiten retained columns for accurate IRLS near collinearity.
        for (j, mut col) in v.column_iter_mut().enumerate() {
            col *= s[0] / s[j];
        }
        (v, s[0] / s[rank - 1])
    } else {
        (Matrix::identity(p, p), 1.)
    };
    let r = basis.ncols();
    let transform = Matrix::from_diagonal(&scales) * &basis;
    let design = a * basis;
    let mut b = Vector::zeros(r);
    let penalty = if ridge > 0. {
        transform.tr_mul(&transform) * ridge
    } else {
        Matrix::zeros(r, r)
    };
    let mut h = Matrix::zeros(r, r);
    let mut g = Vector::zeros(r);
    let objective = |b: &Vector<f64>| {
        let mut loss = 0.5 * b.dot(&(&penalty * b));
        for i in 0..n {
            let z = (0..r).map(|j| design[(i, j)] * b[j]).sum::<f64>();
            loss += w[i]
                * if z >= 0. {
                    softplus(-z) + (1. - y[i]) * z
                } else {
                    softplus(z) - y[i] * z
                };
        }
        loss
    };
    let mut f = objective(&b);
    for iterations in 0..100 {
        h.copy_from(&penalty);
        g.copy_from(&(&penalty * &b));
        for i in 0..n {
            let z = (0..r).map(|j| design[(i, j)] * b[j]).sum::<f64>();
            let mu = sigmoid(z);
            let q = sigmoid(-z);
            let e = w[i] * (mu * (1. - y[i]) - q * y[i]);
            let v = w[i] * mu * q;
            for j in 0..r {
                let t = design[(i, j)];
                g[j] += e * t;
                for k in 0..=j {
                    h[(j, k)] += v * t * design[(i, k)];
                }
            }
        }
        h.fill_upper_triangle_with_lower_triangle();
        check(f.is_finite() && h.iter().chain(g.iter()).all(|v| v.is_finite()))?;
        let step = h
            .clone()
            .cholesky()
            .ok_or("singular information or separation")?
            .solve(&g);
        let slope = g.dot(&step);
        check(step.iter().all(|v| v.is_finite()) && slope.is_finite())?;
        if step.amax() <= 1e-12 * (1. + b.amax()) {
            let coefficients = (&transform * &b).as_slice().to_vec();
            let mut gradient = Vector::from_column_slice(&coefficients) * ridge;
            for ((row, &t), &weight) in x.chunks_exact(p).zip(y).zip(w) {
                if weight == 0. {
                    continue;
                }
                let z = dot(row, &coefficients);
                let e = weight * (sigmoid(z) * (1. - t) - sigmoid(-z) * t);
                for j in 0..p {
                    gradient[j] += e * row[j];
                }
            }
            check(
                coefficients
                    .iter()
                    .chain(gradient.iter())
                    .all(|v| v.is_finite()),
            )?;
            let fit = Fit {
                coefficients,
                objective: f,
                iterations,
                gradient_max: gradient.amax(),
            };
            return Ok(Solution {
                fit,
                design,
                transform,
                information: h,
                condition,
            });
        }
        let mut alpha = 1.;
        loop {
            let next = &b - alpha * &step;
            let val = objective(&next);
            if val.is_finite()
                && val <= f - 1e-4 * alpha * slope + 16. * f64::EPSILON * (n as f64) * f.abs()
            {
                b = next;
                f = val;
                break;
            }
            alpha *= 0.5;
            if alpha < 1e-14 {
                return Err("IRLS line search failed");
            }
        }
    }
    Err("IRLS did not converge; check for separation")
}

pub fn logit(x: &[f64], y: &[f64], weights: &[f64], ridge: f64) -> Result<Fit> {
    Ok(solve(x, y, weights, ridge)?.fit)
}

/// Unpenalized inference. Positive analytic weights only. HAC follows input order.
/// The covariance of aliased coefficients refers to the scaled SVD solution.
pub fn infer_logit(x: &[f64], y: &[f64], w: &[f64], method: Covariance<'_>) -> Result<LogitReport> {
    use Covariance::*;
    check(w.iter().all(|v| *v > 0.))?;
    let Solution {
        fit,
        design,
        transform,
        information,
        condition,
    } = solve(x, y, w, 0.)?;
    let (n, r) = design.shape();
    check(n > r)?;
    let p = fit.coefficients.len();
    // L L' = information. Z = X L^-T, so sum v_i z_i z_i' = I.
    let inv = information
        .cholesky()
        .ok_or("singular information")?
        .l()
        .try_inverse()
        .ok_or("singular factor")?
        .transpose();
    let z = &design * &inv;
    let map = &transform * inv;
    let mut scores = z.clone();
    let mut v = vec![0.; n];
    let mut brier = 0.;
    let mut max_leverage = 0_f64;
    for i in 0..n {
        let eta = dot(&x[i * p..][..p], &fit.coefficients);
        let mu = sigmoid(eta);
        v[i] = w[i] * mu * sigmoid(-eta);
        let h = v[i] * z.row(i).norm_squared();
        max_leverage = max_leverage.max(h);
        let e = y[i] - mu;
        brier += w[i] * e * e;
        if matches!(method, HC2 | HC3) && h >= 1. - 1e-12 {
            return Err("unit leverage");
        }
        let divisor = match method {
            HC2 => (1. - h).sqrt(),
            HC3 => 1. - h,
            _ => 1.,
        };
        scores.row_mut(i).scale_mut(w[i] * e / divisor);
    }
    let meat = match method {
        Information => Matrix::identity(r, r),
        HC0 | HC2 | HC3 => scores.tr_mul(&scores),
        HC1 => scores.tr_mul(&scores) * (n as f64 / (n - r) as f64),
        Hac(lags) => {
            check(lags < n)?;
            let mut m = scores.tr_mul(&scores);
            for lag in 1..=lags {
                let cross = scores.rows(lag, n - lag).tr_mul(&scores.rows(0, n - lag));
                m += (cross.transpose() + cross) * (1. - lag as f64 / (lags + 1) as f64);
            }
            m
        }
        CRV1(ids) | CRV2(ids) | CRV3(ids) => {
            check(ids.len() == n)?;
            let mut groups = std::collections::BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                groups.entry(id).or_insert_with(Vec::new).push(i);
            }
            let count = groups.len();
            check(count > 1)?;
            let mut m = Matrix::zeros(r, r);
            for rows in groups.values() {
                let mut s = Vector::<f64>::zeros(r);
                let mut residual = Matrix::<f64>::identity(r, r);
                for &i in rows {
                    for j in 0..r {
                        s[j] += scores[(i, j)];
                        if !matches!(method, CRV1(_)) {
                            for k in 0..r {
                                residual[(j, k)] -= v[i] * z[(i, j)] * z[(i, k)];
                            }
                        }
                    }
                }
                if !matches!(method, CRV1(_)) {
                    // Push the cluster leverage adjustment through Z' to
                    // diagonalize an r x r matrix instead of an n_g x n_g block.
                    let eig = residual.symmetric_eigen();
                    if eig.eigenvalues.min() <= 1e-12 {
                        return Err("singular cluster leverage");
                    }
                    let power = if matches!(method, CRV2(_)) { -0.5 } else { -1. };
                    let q = eig.eigenvectors;
                    s = &q
                        * (eig
                            .eigenvalues
                            .map(|a| a.powf(power))
                            .component_mul(&q.tr_mul(&s)));
                }
                m += &s * s.transpose();
            }
            let scale = match method {
                CRV1(_) => count as f64 / (count - 1) as f64 * (n - 1) as f64 / (n - r) as f64,
                CRV3(_) => (count - 1) as f64 / count as f64,
                _ => 1.,
            };
            m * scale
        }
        Bootstrap { draws, mut seed } => {
            check(draws >= 2)?;
            // Refit on the original estimable subspace to keep the
            // coefficient convention fixed even if a column maximum is absent.
            let reduced = design.transpose();
            let mut mean = Vector::zeros(p);
            let mut sum = Matrix::zeros(p, p);
            let mut weights = vec![0.; n];
            for b in 1..=draws {
                weights.fill(0.);
                for _ in 0..n {
                    let i = sample_index(&mut seed, n);
                    weights[i] += w[i];
                }
                let sample = solve(reduced.as_slice(), y, &weights, 0.)?;
                if sample.design.ncols() != r {
                    return Err("bootstrap rank changed");
                }
                let value = &transform * Vector::from_vec(sample.fit.coefficients);
                let delta = &value - &mean;
                mean += &delta / (b as f64);
                sum += delta * (value - &mean).transpose();
            }
            return report(
                fit,
                r,
                n,
                condition,
                max_leverage,
                brier / w.iter().sum::<f64>(),
                sum / ((draws - 1) as f64),
            );
        }
    };
    report(
        fit,
        r,
        n,
        condition,
        max_leverage,
        brier / w.iter().sum::<f64>(),
        &map * meat * map.transpose(),
    )
}

fn report(
    model: Fit,
    rank: usize,
    observations: usize,
    condition_number: f64,
    max_leverage: f64,
    brier: f64,
    cov: Matrix<f64>,
) -> Result<LogitReport> {
    check(
        cov.iter().all(|x| x.is_finite()) && cov.diagonal().min() >= -1e-14 && brier.is_finite(),
    )?;
    Ok(LogitReport {
        model,
        rank,
        observations,
        condition_number,
        max_leverage,
        brier,
        standard_errors: cov.diagonal().iter().map(|v| v.max(0.).sqrt()).collect(),
        covariance: ((&cov + cov.transpose()) * 0.5).as_slice().to_vec(),
    })
}
