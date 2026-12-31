use super::*;
use std::f64::consts::{FRAC_PI_2, TAU};

/// Return good and bad weights for a rejected application.
pub fn fuzzy(pd: f64, weight: f64) -> Result<[f64; 2]> {
    check(unit(pd) && weight.is_finite() && weight >= 0.)?;
    Ok([(1. - pd) * weight, pd * weight])
}

/// Increasing score denotes higher risk. Each band needs observed performance.
pub fn parcel(
    scores: &[f64],
    observed: &[Option<bool>],
    cuts: &[f64],
    multipliers: &[f64],
    mut seed: u64,
) -> Result<Vec<bool>> {
    check(
        !scores.is_empty()
            && scores.len() == observed.len()
            && cuts.windows(2).all(|v| v[0] < v[1])
            && cuts.iter().chain(scores).all(|x| x.is_finite())
            && multipliers.len() == cuts.len() + 1
            && multipliers.iter().all(|&x| x.is_finite() && x >= 0.),
    )?;
    let mut bands = vec![(0usize, 0usize, Vec::new()); multipliers.len()];
    let mut out = vec![false; scores.len()];
    for (i, &s) in scores.iter().enumerate() {
        let (n, b, r) = &mut bands[cuts.partition_point(|&c| s >= c)];
        if let Some(y) = observed[i] {
            *n += 1;
            *b += y as usize;
            out[i] = y
        } else {
            r.push(i)
        }
    }
    for ((n, b, mut r), m) in bands.into_iter().zip(multipliers) {
        if r.is_empty() {
            continue;
        }
        check(n > 0)?;
        let count = ((b as f64 / n as f64 * m).min(1.) * r.len() as f64).round() as usize;
        for i in 0..count {
            let j = i + sample_index(&mut seed, r.len() - i);
            r.swap(i, j);
            out[r[i]] = true;
        }
    }
    Ok(out)
}

/// Hard classification of rejects followed by within-cell expansion of accepts.
pub fn cutoff_weights(pd: &[f64], observed: &[Option<bool>], cut: f64) -> Result<Vec<f64>> {
    check(
        pd.len() == observed.len() && !pd.is_empty() && open(cut) && pd.iter().copied().all(unit),
    )?;
    let mut a = [0usize; 2];
    let mut r = a;
    for (&p, y) in pd.iter().zip(observed) {
        match y {
            Some(v) => a[*v as usize] += 1,
            None => r[(p >= cut) as usize] += 1,
        }
    }
    check((0..2).all(|j| r[j] == 0 || a[j] > 0))?;
    Ok(observed
        .iter()
        .map(|y| {
            y.map_or(0., |v| {
                let j = v as usize;
                1. + r[j] as f64 / a[j] as f64
            })
        })
        .collect())
}

// Plackett's identity after the substitution rho = sin(theta).
fn joint(a: f64, b: f64, r: f64) -> f64 {
    if r == 0. {
        return phi(a) * phi(b);
    }
    let (start, base) = if r < 0. && a + b < -0.5 && (r < -0.7 || r * a * b < -4.) {
        (-FRAC_PI_2, (phi(a) - phi(-b)).max(0.))
    } else {
        (0., phi(a) * phi(b))
    };
    let panels = if r.abs() > 0.98 {
        32
    } else if start < 0. {
        12
    } else {
        4
    };
    let width = (r.asin() - start) / panels as f64;
    let mut sum = 0.;
    for i in 0..panels {
        let mid = start + (i as f64 + 0.5) * width;
        for (node, w) in [
            (0.1834346424956498, 0.362683783378362),
            (0.525532409916329, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ] {
            for t in [mid - node * width * 0.5, mid + node * width * 0.5] {
                let z = (a - b * t.sin()) / t.cos();
                sum += w * (-0.5 * (b * b + z * z)).exp();
            }
        }
    }
    base + sum * width / (2. * TAU)
}

#[derive(Debug)]
pub struct Selection {
    pub acceptance: Vec<f64>,
    pub outcome: Vec<f64>,
    pub correlation: f64,
    pub objective: f64,
    pub iterations: usize,
    pub gradient_max: f64,
}
impl Selection {
    pub fn rho(&self) -> f64 {
        self.correlation
    }
    pub fn reject_pd(&self, z: &[f64], x: &[f64]) -> Result<f64> {
        check(
            z.len() == self.acceptance.len()
                && x.len() == self.outcome.len()
                && z.iter().chain(x).all(|v| v.is_finite()),
        )?;
        let a = -dot(z, &self.acceptance);
        let v = joint(a, dot(x, &self.outcome), -self.rho()) / phi(a);
        check(unit(v))?;
        Ok(v)
    }
}

/// Full information binary outcome sample selection. None indicates rejection.
pub fn selection(z: &[f64], x: &[f64], y: &[Option<bool>], ridge: f64) -> Result<Selection> {
    let n = y.len();
    check(
        n > 0
            && z.len().is_multiple_of(n)
            && x.len().is_multiple_of(n)
            && !x.is_empty()
            && !z.is_empty()
            && z.iter().chain(x).all(|v| v.is_finite())
            && [None, Some(true), Some(false)]
                .iter()
                .all(|v| y.contains(v)),
    )?;
    let p = z.len() / n;
    let q = x.len() / n;
    let fit = minimize(p + q + 1, ridge, |b, g| {
        let rho = b[p + q].tanh();
        let h = (1. - rho * rho).sqrt();
        if h < 1e-5 {
            return f64::INFINITY;
        }
        let mut f = 0.;
        for ((u, v), label) in z.chunks_exact(p).zip(x.chunks_exact(q)).zip(y) {
            let a = dot(u, b);
            let da = if let Some(bad) = label {
                let sign = if *bad { 1. } else { -1. };
                let t = sign * dot(v, &b[p..]);
                let r = rho * sign;
                let l = joint(a, t, r);
                if l <= 0. {
                    return f64::INFINITY;
                }
                f -= l.ln();
                let dt = -sign * density(t) * phi((a - r * t) / h) / l;
                for j in 0..q {
                    g[p + j] += dt * v[j]
                }
                g[p + q] -= sign * density(a) * density((t - r * a) / h) * h / l;
                -density(a) * phi((t - r * a) / h) / l
            } else {
                let l = phi(-a);
                f -= l.ln();
                density(a) / l
            };
            for j in 0..p {
                g[j] += da * u[j]
            }
        }
        f
    })?;
    Ok(Selection {
        acceptance: fit.coefficients[..p].to_vec(),
        outcome: fit.coefficients[p..p + q].to_vec(),
        correlation: fit.coefficients[p + q].tanh(),
        objective: fit.objective,
        iterations: fit.iterations,
        gradient_max: fit.gradient_max,
    })
}

pub enum Inference<'a> {
    Hard {
        cutoff: f64,
    },
    Fuzzy {
        multiplier: f64,
    },
    Parcel {
        cuts: &'a [f64],
        multipliers: &'a [f64],
        seed: u64,
    },
}

#[derive(Debug)]
pub struct Augmentation {
    pub target: Vec<f64>,
    pub weights: Vec<f64>,
    pub model: Fit,
}

/// Retain rejected feature rows. Reweight the sampled rejects to population odds.
/// A fractional target is likelihood-equivalent to two weighted binary rows.
pub fn refit(
    x: &[f64],
    pd: &[f64],
    observed: &[Option<bool>],
    rejection_rate: f64,
    method: Inference<'_>,
    ridge: f64,
) -> Result<Augmentation> {
    let n = pd.len();
    let accepted = observed.iter().flatten().count();
    check(
        n == observed.len()
            && accepted > 0
            && accepted < n
            && open(rejection_rate)
            && pd.iter().copied().all(unit),
    )?;
    let scale =
        (accepted as f64 / (n - accepted) as f64) * (rejection_rate / (1. - rejection_rate));
    let weights = observed
        .iter()
        .map(|y| if y.is_some() { 1. } else { scale })
        .collect::<Vec<_>>();
    let mut target = match method {
        Inference::Hard { cutoff } => {
            check(open(cutoff))?;
            pd.iter()
                .map(|&p| (p >= cutoff) as u8 as f64)
                .collect::<Vec<_>>()
        }
        Inference::Fuzzy { multiplier } => {
            check(multiplier.is_finite() && multiplier >= 0.)?;
            pd.iter().map(|&p| (multiplier * p).min(1.)).collect()
        }
        Inference::Parcel {
            cuts,
            multipliers,
            seed,
        } => parcel(pd, observed, cuts, multipliers, seed)?
            .into_iter()
            .map(|v| v as u8 as f64)
            .collect(),
    };
    for (v, y) in target.iter_mut().zip(observed) {
        if let Some(bad) = y {
            *v = *bad as u8 as f64
        }
    }
    let model = logit(x, &target, &weights, ridge)?;
    Ok(Augmentation {
        target,
        weights,
        model,
    })
}

// SplitMix64 with multiply-high range reduction.
pub(crate) fn sample_index(state: &mut u64, n: usize) -> usize {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    ((z as u128 * n as u128) >> 64) as usize
}
