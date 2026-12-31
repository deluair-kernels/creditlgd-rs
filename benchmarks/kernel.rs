use creditlgd_core::StressBook;
use std::{hint::black_box, time::Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().unwrap().parse().unwrap();
    let data = std::fs::read("target/stress.bin").unwrap();
    let nums = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect::<Vec<_>>();
    let banks = (0..n)
        .map(|i| [nums[i], nums[n + i], nums[2 * n + i]])
        .collect::<Vec<_>>();
    let book = StressBook::new(&banks, 0.08).unwrap();
    let rates = &nums[n * 3..];
    let mut out = vec![0.; rates.len()];
    for i in 0..12 {
        let now = Instant::now();
        let curve = black_box(&book).index().unwrap();
        let ns = now.elapsed().as_nanos();
        black_box(curve);
        if i >= 3 {
            eprintln!("{ns}");
        }
    }
    let index = book.index().unwrap();
    for indexed in [false, true] {
        let repeats = if indexed { 10000 } else { 10 };
        for i in 0..12 {
            let now = Instant::now();
            for _ in 0..repeats {
                if indexed {
                    black_box(&index)
                        .replay(black_box(rates), black_box(&mut out))
                        .unwrap();
                } else {
                    black_box(&book)
                        .replay(black_box(rates), black_box(&mut out))
                        .unwrap();
                }
            }
            let ns = now.elapsed().as_nanos() as f64 / repeats as f64;
            if i >= 3 {
                print!("{ns}");
                for gap in &out {
                    print!(" {gap:.17e}");
                }
                println!();
            }
        }
    }
}
