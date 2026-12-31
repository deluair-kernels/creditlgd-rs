use creditlgd_core::portfolio;
use std::{hint::black_box, time::Instant};
fn main() {
    let n = 1 << 20;
    let mut data: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(n));
    for i in 0..n {
        let d = (i & 1023) as f64;
        for (v, t) in data.iter_mut().zip([
            d,
            d + ((i >> 10) + 1) as f64,
            ((i >> 2) & 31) as f64 / 32.,
            ((i >> 7) & 31) as f64 / 512.,
            ((i >> 12) & 31) as f64 / 32.,
            ((i >> 15) & 31) as f64 / 32.,
        ]) {
            v.push(t)
        }
    }
    let cols = data.each_ref().map(Vec::as_slice);
    for i in 0..14 {
        let start = Instant::now();
        let sum = black_box(portfolio(black_box(cols)).unwrap());
        let ns = start.elapsed().as_nanos();
        if i >= 3 {
            println!("{ns} {sum:.17}")
        }
    }
}
