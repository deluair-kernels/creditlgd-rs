use super::*;

#[derive(Clone, Copy)]
pub struct Cell {
    pub age: i32,
    pub cohort: i32,
    pub defaults: u64,
    pub accounts: u64,
}
#[derive(Debug)]
pub struct Vintage {
    pub intercept: f64,
    pub age: Vec<(i32, f64)>,
    pub period: Vec<(i32, f64)>,
    pub cohort: Vec<(i32, f64)>,
    pub objective: f64,
    pub iterations: usize,
    pub gradient_max: f64,
}

fn center(v: &mut [f64], time: Option<&[f64]>) {
    let avg = v.iter().sum::<f64>() / v.len() as f64;
    for x in v.iter_mut() {
        *x -= avg
    }
    if let Some(t) = time {
        let slope = dot(v, t) / dot(t, t);
        for (x, u) in v.iter_mut().zip(t) {
            *x -= slope * u
        }
    }
}

/// Binomial APC. Each component sums to zero and period has zero drift.
pub fn vintage(cells: &[Cell], ridge: f64) -> Result<Vintage> {
    check(
        ridge > 0.
            && cells.iter().all(|c| {
                c.age >= 0
                    && c.accounts > 0
                    && c.defaults <= c.accounts
                    && c.age.checked_add(c.cohort).is_some()
            }),
    )?;
    let mut levels = [vec![], vec![], vec![]];
    let key = |c: &Cell| [c.age, c.age + c.cohort, c.cohort];
    for c in cells {
        for (v, k) in levels.iter_mut().zip(key(c)) {
            v.push(k)
        }
    }
    for v in &mut levels {
        v.sort_unstable();
        v.dedup();
        check(v.len() >= 2)?
    }
    let a = 1 + levels[0].len();
    let b = a + levels[1].len();
    let n = b + levels[2].len();
    let idx: Vec<_> = cells
        .iter()
        .map(|c| {
            let k = key(c);
            [0, 1, 2].map(|i| [1, a, b][i] + levels[i].binary_search(&k[i]).unwrap())
        })
        .collect();
    let mut time: Vec<_> = levels[1].iter().map(|&i| i as f64).collect();
    center(&mut time, None);
    let project = |v: &mut [f64]| {
        center(&mut v[1..a], None);
        center(&mut v[a..b], Some(&time));
        center(&mut v[b..], None)
    };
    let mut fit = minimize(n, ridge, |x, g| {
        let mut f = 0.;
        for (&[i, j, k], c) in idx.iter().zip(cells) {
            let s = x[0] + x[i] + x[j] + x[k];
            let w = c.accounts as f64;
            let y = c.defaults as f64;
            f += w * softplus(s) - y * s;
            let e = w * sigmoid(s) - y;
            for l in [0, i, j, k] {
                g[l] += e
            }
        }
        project(g);
        f
    })?;
    project(&mut fit.coefficients);
    let x = &fit.coefficients;
    let pairs = |i: usize, start: usize| {
        levels[i]
            .iter()
            .copied()
            .zip(x[start..].iter().copied())
            .collect()
    };
    Ok(Vintage {
        intercept: x[0],
        age: pairs(0, 1),
        period: pairs(1, a),
        cohort: pairs(2, b),
        objective: fit.objective,
        iterations: fit.iterations,
        gradient_max: fit.gradient_max,
    })
}

impl Vintage {
    /// Score only observed levels. Supply an explicit calendar effect for
    /// stress projections outside the observed period range.
    pub fn predict(&self, age: i32, cohort: i32, calendar: Option<f64>) -> Result<f64> {
        let effect = |levels: &[(i32, f64)], key| {
            levels
                .binary_search_by_key(&key, |v| v.0)
                .map(|i| levels[i].1)
                .map_err(|_| "unknown APC level")
        };
        let period = age.checked_add(cohort).ok_or("period overflow")?;
        let macro_effect = match calendar {
            Some(v) => v,
            None => effect(&self.period, period)?,
        };
        check(macro_effect.is_finite())?;
        Ok(sigmoid(
            self.intercept + effect(&self.age, age)? + effect(&self.cohort, cohort)? + macro_effect,
        ))
    }
}
