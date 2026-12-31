//! Credit risk estimation. Design matrices are row-major with explicit intercepts.
mod fit;
mod reject;
mod risk;
mod vintage;
pub use fit::*;
pub use reject::*;
pub use risk::*;
pub use vintage::*;

pub type Result<T> = std::result::Result<T, &'static str>;
pub(crate) fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err("invalid input or unsupported sample")
    }
}
fn unit(x: f64) -> bool {
    (0.0..=1.0).contains(&x)
}
fn open(x: f64) -> bool {
    x > 0. && x < 1.
}
fn dot(x: &[f64], b: &[f64]) -> f64 {
    x.iter().zip(b).map(|(x, b)| x * b).sum()
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

mod inference;
mod input;
mod stress;
pub use inference::*;
pub use input::*;
pub use stress::*;
