use creditlgd_core::*;

#[test]
fn reject_mass() {
    let y = [Some(true), Some(false), None, None];
    let p = [1., 0., 0.5, 0.25];
    let labels = parcel(&p, &y, &[], &[1.], 17).unwrap();
    assert!(labels[0] && !labels[1] && labels[2] != labels[3]);
    assert_eq!(cutoff_weights(&p, &y, 0.5).unwrap(), [2., 2., 0., 0.]);
    assert_eq!(fuzzy(0.25, 4.).unwrap(), [3., 1.]);
    assert!(parcel(&p, &y, &[0.1, 0.8], &[1.; 3], 0).is_err());
}
#[test]
fn independence() {
    let m = selection(
        &[1.; 4],
        &[1.; 4],
        &[None, None, Some(true), Some(false)],
        0.1,
    )
    .unwrap();
    assert_eq!(m.rho(), 0.);
    assert_eq!(m.reject_pd(&[1.], &[1.]).unwrap(), 0.5);
}
#[test]
fn exposure() {
    assert!(leq(1., 1., 1.).is_err());
    assert_eq!(leq(1., 2., 3.).unwrap(), 2.);
    assert!(fit_ccf(&[[1., 2., 3.]], &[1.], 0.).is_err());
    assert_eq!(workout(1., 0., &[(1., -1.)]).unwrap(), 2.);
    assert_eq!(
        portfolio([
            &[1.; 11], &[3.; 11], &[0.5; 11], &[1.; 11], &[0.; 11], &[1.; 11]
        ])
        .unwrap(),
        22.
    );
}
#[test]
fn link() {
    for p in [1e-7, 0.02, 0.5, 0.999] {
        for z in [-2., 0., 2.] {
            let d = pit(p, 0.15, z).unwrap();
            assert!((ttc(d, 0.15, z).unwrap() - p).abs() < 1e-11);
            assert!(
                (d * frye_jacobs(p, 0.4, 0.15, d).unwrap() - pit(p * 0.4, 0.15, z).unwrap()).abs()
                    < 1e-12
            );
        }
    }
}

#[test]
fn population_odds() {
    let y = [Some(true), Some(false), None, None];
    let x = [1.; 4];
    let p = [0., 1., 0.5, 0.25];
    let hard = refit(&x, &p, &y, 0.75, Inference::Hard { cutoff: 0.5 }, 0.).unwrap();
    assert_eq!(hard.weights, [1., 1., 3., 3.]);
    assert_eq!(hard.target, [1., 0., 1., 0.]);
    let soft = refit(&x, &p, &y, 0.75, Inference::Fuzzy { multiplier: 1. }, 0.).unwrap();
    assert!((soft.model.predict(&[1.]).unwrap() - 3.25 / 8.).abs() < 1e-7);
    let sampled = refit(
        &x,
        &p,
        &y,
        0.75,
        Inference::Parcel {
            cuts: &[],
            multipliers: &[1.],
            seed: 0,
        },
        0.,
    )
    .unwrap();
    assert_eq!(sampled.model.predict(&[1.]).unwrap(), 0.5);
}
