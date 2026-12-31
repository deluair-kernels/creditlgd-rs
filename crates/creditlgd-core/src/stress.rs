use super::*;

/// Static balance sheet. Amounts can use any common currency unit.
pub struct StressBook {
    loans: Vec<f64>,
    buffer: Vec<f64>,
}

impl StressBook {
    /// Negative starting buffers are retained. Denominator is pre-stress assets.
    pub fn new(banks: &[[f64; 3]], floor: f64) -> Result<Self> {
        check(!banks.is_empty() && unit(floor))?;
        let mut loans = Vec::with_capacity(banks.len());
        let mut buffer = Vec::with_capacity(banks.len());
        for &[l, e, a] in banks {
            check(l.is_finite() && l >= 0. && e.is_finite() && a.is_finite() && a > 0.)?;
            let b = e - floor * a;
            check(b.is_finite())?;
            loans.push(l);
            buffer.push(b);
        }
        Ok(Self { loans, buffer })
    }
    /// Aggregate positive equity gaps for each annual net charge-off scenario.
    pub fn replay(&self, rates: &[f64], gaps: &mut [f64]) -> Result<()> {
        check(
            !rates.is_empty() && rates.len() == gaps.len() && rates.iter().all(|v| v.is_finite()),
        )?;
        // Reuse each cache line for two independent rate reductions.
        let (pairs, tail) = rates.as_chunks::<2>();
        let (out, last) = gaps.as_chunks_mut::<2>();
        for (pair, dest) in pairs.iter().zip(out) {
            *dest = self.scan(*pair);
            check(dest.iter().all(|v| v.is_finite()))?;
        }
        if let Some(&r) = tail.first() {
            last[0] = self.scan([r])[0];
            check(last[0].is_finite())?;
        }
        Ok(())
    }
    fn scan<const N: usize>(&self, rates: [f64; N]) -> [f64; N] {
        let mut sums = [[0.; 8]; N];
        let (loans, lt) = self.loans.as_chunks::<8>();
        let (buffer, bt) = self.buffer.as_chunks::<8>();
        for (l, b) in loans.iter().zip(buffer) {
            for k in 0..N {
                for i in 0..8 {
                    sums[k][i] += (l[i] * rates[k] - b[i]).max(0.);
                }
            }
        }
        std::array::from_fn(|k| {
            let mut sum = sums[k].iter().sum::<f64>();
            for (l, b) in lt.iter().zip(bt) {
                sum += (l * rates[k] - b).max(0.);
            }
            sum
        })
    }
}

/// Reusable piecewise-linear gap curve. Prefix j stores sums for the first
/// j banks ordered by the rate at which the gap first becomes positive.
pub struct GapCurve {
    knots: Vec<f64>,
    prefixes: Vec<[f64; 2]>,
    buckets: Vec<Bucket>,
}

struct Bucket {
    prefix: [f64; 2],
    next: f64,
    start: usize,
}

const BINS: usize = 1 << u16::BITS;
impl StressBook {
    pub fn index(&self) -> Result<GapCurve> {
        let mut base = 0.;
        let mut points = Vec::with_capacity(self.loans.len());
        for (&l, &b) in self.loans.iter().zip(&self.buffer) {
            if l == 0. {
                base += (-b).max(0.);
            } else {
                points.push((b / l, l, b));
            }
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut knots = Vec::with_capacity(points.len());
        let mut prefixes = Vec::with_capacity(points.len() + 1);
        let mut sum = [0., -base];
        prefixes.push(sum);
        for (k, l, b) in points {
            knots.push(k);
            sum[0] += l;
            sum[1] += b;
            prefixes.push(sum);
        }
        check(prefixes.iter().flatten().all(|v| v.is_finite()))?;
        let mut j = 0;
        let buckets = (0..BINS)
            .map(|i| {
                while i > 0 && j < knots.len() && knots[j] < i as f64 / BINS as f64 {
                    j += 1;
                }
                Bucket {
                    prefix: prefixes[j],
                    next: knots.get(j).copied().unwrap_or(f64::INFINITY),
                    start: j,
                }
            })
            .collect();
        Ok(GapCurve {
            knots,
            prefixes,
            buckets,
        })
    }
}
impl GapCurve {
    // Floating casts saturate, so the extreme buckets also cover
    // rates below zero and above one. A knot at exactly rate adds zero.
    pub fn replay(&self, rates: &[f64], gaps: &mut [f64]) -> Result<()> {
        check(!rates.is_empty() && rates.len() == gaps.len())?;
        assert_eq!(self.buckets.len(), BINS);
        let (blocks, tail) = rates.as_chunks::<4>();
        let (out, last) = gaps.as_chunks_mut::<4>();
        for (block, dest) in blocks.iter().zip(out) {
            let values = block.map(|r| self.gap(r));
            check(values.iter().all(|v| v.is_finite()))?;
            *dest = values.map(|v| v.max(0.));
        }
        for (&rate, gap) in tail.iter().zip(last) {
            let v = self.gap(rate);
            check(v.is_finite())?;
            *gap = v.max(0.);
        }
        Ok(())
    }
    #[inline(always)]
    fn gap(&self, rate: f64) -> f64 {
        let i = (rate * BINS as f64) as u16 as usize;
        let slot = &self.buckets[i];
        let [l, b] = if rate > slot.next {
            self.refine(i, rate)
        } else {
            slot.prefix
        };
        l * rate - b
    }
    fn refine(&self, i: usize, rate: f64) -> [f64; 2] {
        let end = self
            .buckets
            .get(i + 1)
            .map_or(self.knots.len(), |next| next.start);
        let j = self.buckets[i].start + 1;
        self.prefixes[j + self.knots[j..end].partition_point(|&k| k < rate)]
    }
}

impl StressBook {
    /// Split large scans by scenario. Each reduction preserves the serial
    /// bank order. The caller controls the worker budget.
    pub fn replay_parallel(&self, rates: &[f64], gaps: &mut [f64], workers: usize) -> Result<()> {
        check(workers > 0 && !rates.is_empty() && rates.len() == gaps.len())?;
        let threads = workers.min(std::thread::available_parallelism().map_or(1, usize::from));
        if threads == 1 || rates.len() < 2 {
            return self.replay(rates, gaps);
        }
        let chunk = rates.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (input, output) in rates.chunks(chunk).zip(gaps.chunks_mut(chunk)) {
                handles.push(scope.spawn(move || self.replay(input, output)));
            }
            for handle in handles {
                handle.join().map_err(|_| "stress worker failed")??;
            }
            Ok(())
        })
    }
}
