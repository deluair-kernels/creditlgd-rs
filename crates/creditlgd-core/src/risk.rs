use super::*;
use std::f64::consts::{SQRT_2, TAU};

pub(crate) fn phi(x: f64) -> f64 {
    0.5 * libm::erfc(-x / SQRT_2)
}
pub(crate) fn density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / TAU.sqrt()
}
fn quantile(p: f64) -> f64 {
    let (mut l, mut h) = (-40., 0.);
    for _ in 0..64 {
        let m = (l + h) * 0.5;
        if phi(m) < p.min(1. - p) { l = m } else { h = m }
    }
    if p > 0.5 { -h } else { h }
}

pub fn ttc(pit: f64, rho: f64, factor: f64) -> Result<f64> {
    check(open(pit) && (0.0..1.0).contains(&rho) && factor.is_finite())?;
    Ok(phi((1. - rho).sqrt() * quantile(pit) + rho.sqrt() * factor))
}
pub fn pit(ttc: f64, rho: f64, factor: f64) -> Result<f64> {
    check(open(ttc) && (0.0..1.0).contains(&rho) && factor.is_finite())?;
    Ok(phi(
        (quantile(ttc) - rho.sqrt() * factor) / (1. - rho).sqrt()
    ))
}
pub fn frye_jacobs(pd: f64, lgd: f64, rho: f64, conditional_pd: f64) -> Result<f64> {
    check(open(pd) && unit(lgd) && (0.0..1.0).contains(&rho) && open(conditional_pd))?;
    if lgd == 0. || lgd == 1. {
        return Ok(lgd);
    }
    check(pd * lgd > 0.)?;
    let k = (quantile(pd) - quantile(pd * lgd)) / (1. - rho).sqrt();
    Ok(phi(quantile(conditional_pd) - k) / conditional_pd)
}

pub fn workout(ead: f64, annual_rate: f64, flows: &[(f64, f64)]) -> Result<f64> {
    check(ead.is_finite() && ead > 0. && annual_rate.is_finite() && annual_rate > -1.)?;
    let mut pv = 0_f64;
    let mut correction = 0.;
    let discount = annual_rate.ln_1p();
    for &(years, net) in flows {
        check(years.is_finite() && years >= 0. && net.is_finite())?;
        if net == 0. {
            continue;
        }
        let amount = net * (-years * discount).exp();
        let next = pv + amount;
        correction += if pv.abs() >= amount.abs() {
            (pv - next) + amount
        } else {
            (amount - next) + pv
        };
        pv = next;
    }
    let v = 1. - (pv + correction) / ead;
    check(v.is_finite())?;
    Ok(v)
}
pub fn ead(drawn: f64, limit: f64, ccf: f64) -> Result<f64> {
    check(drawn >= 0. && limit.is_finite() && limit >= drawn && unit(ccf))?;
    Ok(drawn + (limit - drawn) * ccf)
}
pub fn leq(drawn: f64, limit: f64, default_balance: f64) -> Result<f64> {
    check(drawn >= 0. && limit.is_finite() && limit > drawn && default_balance >= 0.)?;
    let v = (default_balance - drawn) / (limit - drawn);
    check(v.is_finite())?;
    Ok(v)
}
pub fn fit_ccf(lines: &[[f64; 3]], x: &[f64], ridge: f64) -> Result<Fit> {
    let mut y = Vec::with_capacity(lines.len());
    let mut w = Vec::with_capacity(lines.len());
    for &[d, l, b] in lines {
        y.push(leq(d, l, b)?);
        w.push(l - d)
    }
    logit(x, &y, &w, ridge)
}

#[derive(Debug)]
pub enum Severity {
    Fractional(Fit),
    InflatedBeta {
        zero: Fit,
        one_given_positive: Fit,
        interior: Fit,
        precision: f64,
    },
}
impl Severity {
    pub fn predict(&self, x: &[f64]) -> Result<f64> {
        match self {
            Self::Fractional(m) => m.predict(x),
            Self::InflatedBeta {
                zero,
                one_given_positive,
                interior,
                ..
            } => {
                let p = one_given_positive.predict(x)?;
                Ok((1. - zero.predict(x)?) * (p + (1. - p) * interior.predict(x)?))
            }
        }
    }
}
#[derive(Debug)]
pub struct Lgd {
    pub cure: Fit,
    pub severity: Severity,
}
impl Lgd {
    pub fn predict(&self, x: &[f64]) -> Result<f64> {
        Ok((1. - self.cure.predict(x)?) * self.severity.predict(x)?)
    }
}
fn digamma(mut x: f64) -> f64 {
    let mut s = 0.;
    while x < 12. {
        s -= 1. / x;
        x += 1.
    }
    let u = 1. / (x * x);
    s + x.ln()
        - 0.5 / x
        - u * (1. / 12. - u * (1. / 120. - u * (1. / 252. - u * (1. / 240. - u / 132.))))
}
pub fn fit_lgd(x: &[f64], cured: &[bool], loss: &[f64], inflated: bool, ridge: f64) -> Result<Lgd> {
    let n = loss.len();
    check(
        n > 0
            && cured.len() == n
            && x.len().is_multiple_of(n)
            && !x.is_empty()
            && loss
                .iter()
                .zip(cured)
                .all(|(&v, &c)| unit(v) && (!c || v == 0.))
            && cured.contains(&true)
            && cured.contains(&false),
    )?;
    let p = x.len() / n;
    let mask = |keep: fn(bool, f64) -> bool| {
        cured
            .iter()
            .zip(loss)
            .map(|(&c, &v)| keep(c, v) as u8 as f64)
            .collect::<Vec<_>>()
    };
    let cure = logit(x, &mask(|c, _| c), &vec![1.; n], ridge)?;
    let uncured = mask(|c, _| !c);
    let severity = if !inflated {
        Severity::Fractional(logit(x, loss, &uncured, ridge)?)
    } else {
        let zero = logit(x, &mask(|_, v| v == 0.), &uncured, ridge)?;
        let one_given_positive =
            logit(x, &mask(|_, v| v == 1.), &mask(|c, v| !c && v > 0.), ridge)?;
        let data: Vec<_> = x
            .chunks_exact(p)
            .zip(loss)
            .filter(|&(_, &v)| open(v))
            .map(|(r, &v)| (r, v.ln(), (-v).ln_1p()))
            .collect();
        check(data.len() > p)?;
        let mut interior = minimize(p + 1, ridge, |b, g| {
            let k = b[p].exp();
            let mut f = 0.;
            for &(row, l, r) in &data {
                let m = sigmoid(dot(row, b));
                let a = k * m;
                let z = k * (1. - m);
                if !(a > 0. && z > 0. && k.is_finite()) {
                    return f64::INFINITY;
                }
                f += libm::lgamma(a) + libm::lgamma(z)
                    - libm::lgamma(k)
                    - (a - 1.) * l
                    - (z - 1.) * r;
                let da = digamma(a) - l;
                let dz = digamma(z) - r;
                for j in 0..p {
                    g[j] += row[j] * a * (1. - m) * (da - dz)
                }
                g[p] += a * da + z * dz - k * digamma(k);
            }
            f
        })?;
        let precision = interior.coefficients.pop().unwrap().exp();
        Severity::InflatedBeta {
            zero,
            one_given_positive,
            interior,
            precision,
        }
    };
    Ok(Lgd { cure, severity })
}

/// Columns are drawn, limit, CCF, PD, cure probability and uncured severity.
pub fn portfolio(cols: [&[f64]; 6]) -> Result<f64> {
    let [d, l, c, p, q, s] = cols;
    let n = d.len();
    check(cols.iter().all(|v| v.len() == n))?;
    let mut sum = [0.; 8];
    let end = n / 8 * 8;
    for offset in (0..end).step_by(8) {
        let [d, l, c, p, q, s] = cols.map(|col| &col[offset..offset + 8]);
        for i in 0..8 {
            sum[i] += (d[i] + (l[i] - d[i]) * c[i]) * p[i] * (1. - q[i]) * s[i];
        }
    }
    for i in end..n {
        sum[i % 8] += (d[i] + (l[i] - d[i]) * c[i]) * p[i] * (1. - q[i]) * s[i];
    }
    let v = sum.iter().sum::<f64>();
    check(v.is_finite())?;
    Ok(v)
}

#[derive(Debug)]
pub struct Calibration {
    pub ttc_pd: f64,
    pub correlation: f64,
    pub probit: Fit,
}

/// Binomial probit on [factor, observed PD, exposure count]. The supplied
/// factor must be standardized externally, with positive values favorable.
pub fn calibrate(series: &[[f64; 3]]) -> Result<Calibration> {
    check(
        series.len() >= 2
            && series
                .iter()
                .all(|&[z, y, w]| z.is_finite() && unit(y) && w > 0. && w.is_finite())
            && series.iter().any(|row| row[0] != series[0][0]),
    )?;
    // Two columns (constant and factor) permit a simple separation test.
    let bounds = |event: bool| {
        series
            .iter()
            .filter(|row| if event { row[1] > 0. } else { row[1] < 1. })
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), row| {
                (lo.min(row[0]), hi.max(row[0]))
            })
    };
    let (a, b) = bounds(true);
    let (c, d) = bounds(false);
    if a >= d || c >= b {
        return Err("separated probit sample");
    }
    let probit = minimize(2, 0., |b, g| {
        let mut f = 0.;
        for &[z, y, w] in series {
            let t = b[0] + z * b[1];
            for (sign, mass) in [(1., y), (-1., 1. - y)] {
                if mass == 0. {
                    continue;
                }
                let p = phi(sign * t);
                if p == 0. {
                    return f64::INFINITY;
                }
                f -= w * mass * p.ln();
                let e = -w * mass * sign * density(t) / p;
                g[0] += e;
                g[1] += z * e;
            }
        }
        f
    })?;
    let slope = probit.coefficients[1];
    if slope > 1e-8 {
        return Err("positive slope incompatible with favorable factor");
    }
    let scale = slope.hypot(1.);
    let correlation = (slope / scale).powi(2);
    let ttc_pd = phi(probit.coefficients[0] / scale);
    check(open(ttc_pd) && correlation < 1.)?;
    Ok(Calibration {
        ttc_pd,
        correlation,
        probit,
    })
}

#[derive(Debug)]
pub struct CcfReport {
    pub fit: Fit,
    pub fully_drawn: usize,
    pub below_zero: usize,
    pub above_one: usize,
    pub availability: f64,
}

/// Explicit alternative to strict fit_ccf. Exclude fully drawn lines and
/// winsorize LEQ to [0,1], retaining the out-of-range counts for audit.
pub fn capped_ccf(lines: &[[f64; 3]], x: &[f64], ridge: f64) -> Result<CcfReport> {
    let (mut fully_drawn, mut below_zero, mut above_one) = (0, 0, 0);
    let mut y = Vec::with_capacity(lines.len());
    let mut w = Vec::with_capacity(lines.len());
    for &[d, l, b] in lines {
        check(d >= 0. && l.is_finite() && l >= d && b >= 0. && b.is_finite())?;
        w.push(l - d);
        if l == d {
            fully_drawn += 1;
            y.push(0.);
            continue;
        }
        let value = leq(d, l, b)?;
        below_zero += usize::from(value < 0.);
        above_one += usize::from(value > 1.);
        y.push(value.clamp(0., 1.));
    }
    let availability = w.iter().sum::<f64>();
    check(availability.is_finite())?;
    Ok(CcfReport {
        fit: logit(x, &y, &w, ridge)?,
        fully_drawn,
        below_zero,
        above_one,
        availability,
    })
}
