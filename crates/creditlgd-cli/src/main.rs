use creditlgd_core::*;
use std::io::Read;
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
fn run() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "creditlgd pit|ttc PD RHO FACTOR | frye PD LGD RHO CONDITIONAL_PD | ead DRAWN LIMIT CCF | leq DRAWN LIMIT DEFAULT | workout EAD RATE [YEARS NET]... | logit|ccf|capped-ccf|fractional|beta|apc RIDGE | cutoff RIDGE CUTOFF | hard|fuzzy RIDGE RATE CUTOFF_OR_MULTIPLIER | parcel RIDGE RATE SEED MULTIPLIER [CUT MULTIPLIER]... | selection RIDGE Z_WIDTH | infer info|hc0..hc3|crv1..crv3|hac:LAGS|boot:DRAWS:SEED | calibrate (stdin or --file PATH COLUMN... after fit arguments)";
    let file = args
        .iter()
        .position(|s| s == "--file")
        .map(|i| args.split_off(i));
    let cmd = args.first().ok_or(usage)?.as_str();
    if cmd == "--help" {
        println!("{usage}");
        return Ok(());
    }
    let parse = |s: &str| {
        s.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or("expected finite number")
    };
    let infer = cmd == "infer" && args.len() == 2;
    let values = if infer {
        vec![0.]
    } else {
        args[1..]
            .iter()
            .map(|v| parse(v))
            .collect::<Result<Vec<_>>>()?
    };
    let value = match (cmd, values.as_slice()) {
        ("pit", [p, r, z]) => pit(*p, *r, *z)?,
        ("ttc", [p, r, z]) => ttc(*p, *r, *z)?,
        ("frye", [p, l, r, c]) => frye_jacobs(*p, *l, *r, *c)?,
        ("ead", [d, l, c]) => ead(*d, *l, *c)?,
        ("leq", [d, l, b]) => leq(*d, *l, *b)?,
        ("workout", [e, r, rest @ ..]) if rest.len() % 2 == 0 => workout(
            *e,
            *r,
            &rest
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| (v[0], v[1]))
                .collect::<Vec<_>>(),
        )?,
        ("calibrate", []) | ("infer", [_]) if cmd == "calibrate" || infer => {
            let rows = read_rows(file)?;
            if infer {
                return inference(&args[1], &rows);
            }
            if rows.iter().any(|r| r.len() != 3) {
                return Err("expected factor, default rate, weight");
            }
            let series = rows.iter().map(|r| [r[0], r[1], r[2]]).collect::<Vec<_>>();
            println!("{:?}", calibrate(&series)?);
            return Ok(());
        }
        ("logit" | "ccf" | "capped-ccf" | "fractional" | "beta" | "apc", [_])
        | ("selection" | "cutoff", [_, _])
        | ("hard" | "fuzzy", [_, _, _])
        | ("parcel", [_, _, _, _, ..]) => {
            let rows = read_rows(file)?;
            let width = rows.first().ok_or(usage)?.len();
            let ridge = values[0];
            let z = if cmd == "selection" {
                args[2].parse::<usize>().map_err(|_| usage)?
            } else {
                0
            };
            let skip = match cmd {
                "ccf" | "capped-ccf" => 3,
                "apc" => 4,
                "selection" if z > 0 && z < width => 1 + z,
                "selection" => return Err(usage),
                _ => 2,
            };
            if rows.iter().any(|v| v.len() != width)
                || !(if cmd == "apc" {
                    width == 4
                } else {
                    width > skip
                })
            {
                return Err("invalid row width");
            }
            let x = rows
                .iter()
                .flat_map(|v| v[skip..].iter().copied())
                .collect::<Vec<_>>();
            let col = |i: usize| rows.iter().map(|v| v[i]).collect::<Vec<_>>();
            match cmd {
                "apc" => {
                    let cells = rows
                        .iter()
                        .map(|r| {
                            if r.iter()
                                .any(|v| v.fract() != 0. || v.abs() > i32::MAX as f64)
                                || r[2] < 0.
                                || r[3] < 0.
                            {
                                return Err("invalid cell");
                            }
                            Ok(Cell {
                                age: r[0] as i32,
                                cohort: r[1] as i32,
                                defaults: r[2] as u64,
                                accounts: r[3] as u64,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    println!("{:?}", vintage(&cells, ridge)?)
                }
                "selection" | "cutoff" | "hard" | "fuzzy" | "parcel" => {
                    let labels = rows
                        .iter()
                        .map(|r| match r[0] {
                            -1. => Ok(None),
                            0. => Ok(Some(false)),
                            1. => Ok(Some(true)),
                            _ => Err("invalid outcome"),
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if cmd == "cutoff" {
                        let weights = cutoff_weights(&col(1), &labels, values[1])?;
                        let y = labels
                            .iter()
                            .map(|v| v.unwrap_or(false) as u8 as f64)
                            .collect::<Vec<_>>();
                        println!("{:?}", logit(&x, &y, &weights, ridge)?);
                        return Ok(());
                    }
                    if cmd != "selection" {
                        let cuts: Vec<_> = values.iter().skip(4).step_by(2).copied().collect();
                        let multipliers: Vec<_> =
                            values.iter().skip(3).step_by(2).copied().collect();
                        let method = match cmd {
                            "hard" => Inference::Hard { cutoff: values[2] },
                            "fuzzy" => Inference::Fuzzy {
                                multiplier: values[2],
                            },
                            _ => Inference::Parcel {
                                cuts: &cuts,
                                multipliers: &multipliers,
                                seed: args[3].parse().map_err(|_| usage)?,
                            },
                        };
                        println!(
                            "{:?}",
                            refit(&x, &col(1), &labels, values[1], method, ridge)?
                        );
                        return Ok(());
                    }
                    let design = rows
                        .iter()
                        .flat_map(|v| v[1..skip].iter().copied())
                        .collect::<Vec<_>>();
                    println!("{:?}", selection(&design, &x, &labels, ridge)?)
                }
                "logit" => println!("{:?}", logit(&x, &col(0), &col(1), ridge)?),
                "capped-ccf" => println!(
                    "{:?}",
                    capped_ccf(
                        &rows.iter().map(|v| [v[0], v[1], v[2]]).collect::<Vec<_>>(),
                        &x,
                        ridge
                    )?
                ),
                "ccf" => println!(
                    "{:?}",
                    fit_ccf(
                        &rows.iter().map(|v| [v[0], v[1], v[2]]).collect::<Vec<_>>(),
                        &x,
                        ridge
                    )?
                ),
                _ => {
                    let cured = rows
                        .iter()
                        .map(|r| match r[0] {
                            0. => Ok(false),
                            1. => Ok(true),
                            _ => Err("invalid cure flag"),
                        })
                        .collect::<Result<Vec<_>>>()?;
                    println!("{:?}", fit_lgd(&x, &cured, &col(1), cmd == "beta", ridge)?)
                }
            }
            return Ok(());
        }
        _ => return Err(usage),
    };
    println!("{value}");
    Ok(())
}

fn read_rows(file: Option<Vec<String>>) -> Result<Vec<Vec<f64>>> {
    if let Some(args) = file {
        let path = args.get(1).ok_or("missing file path")?;
        let fields = args[2..].iter().map(String::as_str).collect::<Vec<_>>();
        let t = read_table(path, &fields)?;
        eprintln!("{} complete rows, {} dropped", t.rows.len(), t.dropped);
        return Ok(t.rows);
    }
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .map_err(|_| "cannot read stdin")?;
    input
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|s| {
                    s.parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or("expected finite number")
                })
                .collect()
        })
        .collect()
}

fn inference(name: &str, rows: &[Vec<f64>]) -> Result<()> {
    use Covariance::*;
    let width = rows.first().ok_or("empty sample")?.len();
    let offset = if name.starts_with("crv") { 3 } else { 2 };
    if width <= offset || rows.iter().any(|r| r.len() != width) {
        return Err("expected target, weight, optional cluster, features");
    }
    let mut ids = vec![];
    if offset == 3 {
        for row in rows {
            let id = row[2];
            if id.fract() != 0. || !(0.0..9007199254740992.).contains(&id) {
                return Err("expected nonnegative integer cluster ID");
            }
            ids.push(id as u64);
        }
    }
    let method = match name.split(':').collect::<Vec<_>>().as_slice() {
        ["info"] => Information,
        ["hc0"] => HC0,
        ["hc1"] => HC1,
        ["hc2"] => HC2,
        ["hc3"] => HC3,
        ["crv1"] => CRV1(&ids),
        ["crv2"] => CRV2(&ids),
        ["crv3"] => CRV3(&ids),
        ["hac", l] => Hac(l.parse().map_err(|_| "bad lag")?),
        ["boot", b, s] => Bootstrap {
            draws: b.parse().map_err(|_| "bad draws")?,
            seed: s.parse().map_err(|_| "bad seed")?,
        },
        _ => return Err("unknown covariance"),
    };
    let x = rows
        .iter()
        .flat_map(|r| r[offset..].iter().copied())
        .collect::<Vec<_>>();
    let col = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<_>>();
    println!("{:?}", infer_logit(&x, &col(0), &col(1), method)?);
    Ok(())
}
