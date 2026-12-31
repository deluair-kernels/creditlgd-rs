use creditlgd_core::*;

#[test]
fn real_projection_and_aliases() {
    let table = read_table(
        "../../data/fed_chgdel_quarterly.csv",
        &["chg_cc/100", "1", "del_cc", "del_cc"],
    )
    .unwrap();
    assert_eq!((table.rows.len(), table.dropped), (143, 24));
    let x = table
        .rows
        .iter()
        .flat_map(|row| row[1..].iter().copied())
        .collect::<Vec<_>>();
    let y = table.rows.iter().map(|row| row[0]).collect::<Vec<_>>();
    let w = vec![1.; y.len()];
    let report = infer_logit(&x, &y, &w, Covariance::Hac(4)).unwrap();
    assert_eq!(report.rank, 2);
    let b = &report.model.coefficients;
    assert!((b[1] - b[2]).abs() < 1e-12);
    assert!(report.max_leverage > 0. && report.max_leverage < 1.);
    let reduced = table
        .rows
        .iter()
        .flat_map(|row| row[1..3].iter().copied())
        .collect::<Vec<_>>();
    let other = infer_logit(&reduced, &y, &w, Covariance::Hac(4)).unwrap();
    assert!((2. * report.standard_errors[1] - other.standard_errors[1]).abs() < 1e-12);
    let boot = || {
        infer_logit(
            &x,
            &y,
            &w,
            Covariance::Bootstrap {
                draws: 24,
                seed: 245,
            },
        )
        .unwrap()
        .standard_errors
    };
    let se = boot();
    assert_eq!(se, boot());
    assert!(se.iter().all(|s| *s > 0.) && (se[1] - se[2]).abs() < 1e-12);
}

#[test]
fn json_missing_and_invalid() {
    let file = std::env::temp_dir().join(format!("creditlgd-{}.json", std::process::id()));
    std::fs::write(
        &file,
        r#"[{"amount": "25","v":1},{"amount":null},{"amount":"NaN"},{"v":1}]"#,
    )
    .unwrap();
    let data = read_table(&file, &["amount/100", "1"]).unwrap();
    assert_eq!(data.dropped, 3);
    assert_eq!(data.rows, vec![vec![0.25, 1.]]);
    assert!(read_table(&file, &["typo"]).is_err());
    std::fs::write(&file, r#"[{"v":1},{"v":"infinite"}]"#).unwrap();
    assert!(read_table(&file, &["v"]).is_err());
    std::fs::remove_file(file).unwrap();
}

#[test]
fn inference_guards() {
    use Covariance::*;
    let w = [1.; 4];
    let x = [1., 0., 1., 0., 1., 0., 1., 1.];
    let y = [0.1, 0.5, 0.3, 0.7];
    for m in [
        HC2,
        HC3,
        Hac(4),
        CRV1(&[1; 4]),
        CRV2(&[1, 1, 1, 2]),
        CRV3(&[1, 2, 3, 4]),
    ] {
        assert!(infer_logit(&x, &y, &w, m).is_err(), "{m:?}");
    }
    assert!(logit(&w, &[1.; 4], &w, 0.).is_err());
    assert!(logit(&[0.; 4], &y, &w, 0.).is_err());
    assert!(logit(&w, &[1.; 4], &w, 0.01).is_ok());
    let m = logit(&[1., 1., 1e150], &[0.1, 0.7, 1.], &[1., 1., 0.], 0.).unwrap();
    assert!((m.predict(&[1.]).unwrap() - 0.4).abs() < 1e-12);
}

#[test]
fn historical_book() {
    let rows = read_table(
        "../../data/fdic_call_2026q3.csv",
        &["LNLSNET/1000000", "EQ/1000000", "ASSET/1000000"],
    )
    .unwrap();
    assert_eq!(rows.rows.len(), 4267);
    let banks = rows
        .rows
        .iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect::<Vec<_>>();
    let book = StressBook::new(&banks, 0.08).unwrap();
    let curve = book.index().unwrap();
    let mut rates = vec![-1., -0.005, 0., 0.0302, 1., 2.];
    rates.extend(
        banks
            .iter()
            .filter(|r| r[0] > 0.)
            .map(|r| (r[1] - 0.08 * r[2]) / r[0]),
    );
    let mut direct = vec![0.; rates.len()];
    let mut indexed = direct.clone();
    book.replay_parallel(&rates, &mut direct, 4).unwrap();
    curve.replay(&rates, &mut indexed).unwrap();
    assert!((indexed[3] - 206.075062494).abs() < 1e-10);
    for (a, b) in direct.iter().zip(indexed) {
        assert!((a - b).abs() < 1e-11 * a.abs().max(1.));
    }
    assert!(curve.replay(&[f64::NAN], &mut [0.]).is_err());
    assert!(curve.replay(&[], &mut []).is_err());
    assert!(book.replay_parallel(&rates, &mut direct, 0).is_err());
    let zeros = StressBook::new(&[[0., -1., 2.]], 0.5)
        .unwrap()
        .index()
        .unwrap();
    let mut out = [0.; 3];
    zeros.replay(&[-1., 0., 1.], &mut out).unwrap();
    assert_eq!(out, [2.; 3]);
}

#[test]
fn vasicek_recovery() {
    let series = [-2., -1., 0., 1., 2.].map(|z| [z, pit(0.03, 0.16, z).unwrap(), 100.]);
    let fit = calibrate(&series).unwrap();
    assert!((fit.ttc_pd - 0.03).abs() < 1e-8);
    assert!((fit.correlation - 0.16).abs() < 1e-8);
    assert!(calibrate(&[[-1., 0., 10.], [1., 1., 10.]]).is_err());
    assert!(calibrate(&[[-1., 0.2, 10.], [1., 0.4, 10.]]).is_err());
}

#[test]
fn exposure_policies() {
    let lines = [[1., 1., 1.], [1., 2., 0.], [1., 2., 3.], [1., 3., 1.5]];
    let result = capped_ccf(&lines, &[1.; 4], 0.).unwrap();
    assert_eq!(
        (
            result.fully_drawn,
            result.below_zero,
            result.above_one,
            result.availability
        ),
        (1, 1, 1, 4.)
    );
    assert!((result.fit.predict(&[1.]).unwrap() - 0.375).abs() < 1e-12);
    assert!(capped_ccf(&lines[..1], &[1.], 0.).is_err());
    assert_eq!(
        workout(2., 0., &[(0., 1e18), (0., 1.), (0., -1e18)]).unwrap(),
        0.5
    );
}

#[test]
fn calendar_override() {
    let cells = [(0, 0), (1, 0), (0, 1)].map(|(age, cohort)| Cell {
        age,
        cohort,
        defaults: 2,
        accounts: 10,
    });
    let fit = vintage(&cells, 0.5).unwrap();
    assert!(fit.predict(1, 1, None).is_err());
    assert!(fit.predict(1, 1, Some(1.)).unwrap() > fit.predict(1, 1, Some(0.)).unwrap());
    assert!(fit.predict(2, 1, Some(0.)).is_err());
}
