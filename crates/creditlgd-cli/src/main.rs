use creditlgd_core::*;
use std::io::Read;
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "creditlgd pit|ttc PD RHO FACTOR | frye PD LGD RHO CONDITIONAL_PD | ead DRAWN LIMIT CCF | leq DRAWN LIMIT DEFAULT | workout EAD RATE [YEARS NET]... | logit|ccf|fractional|beta|apc RIDGE | hard|fuzzy RIDGE RATE CUTOFF_OR_MULTIPLIER | parcel RIDGE RATE SEED MULTIPLIER [CUT MULTIPLIER]... | selection RIDGE Z_WIDTH (fit data on stdin)";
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
    let values = args[1..]
        .iter()
        .map(|v| parse(v))
        .collect::<Result<Vec<_>>>()?;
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
        ("logit" | "ccf" | "fractional" | "beta" | "apc", [_])
        | ("selection", [_, _])
        | ("hard" | "fuzzy", [_, _, _])
        | ("parcel", [_, _, _, _, ..]) => {
            let mut input = String::new();
            std::io::stdin()
                .read_to_string(&mut input)
                .map_err(|_| "cannot read stdin")?;
            let rows = input
                .lines()
                .map(|l| l.split_whitespace().map(parse).collect::<Result<Vec<_>>>())
                .collect::<Result<Vec<_>>>()?;
            let width = rows.first().ok_or(usage)?.len();
            let ridge = values[0];
            let z = if cmd == "selection" {
                args[2].parse::<usize>().map_err(|_| usage)?
            } else {
                0
            };
            let skip = match cmd {
                "ccf" => 3,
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
                "selection" | "hard" | "fuzzy" | "parcel" => {
                    let labels = rows
                        .iter()
                        .map(|r| match r[0] {
                            -1. => Ok(None),
                            0. => Ok(Some(false)),
                            1. => Ok(Some(true)),
                            _ => Err("invalid outcome"),
                        })
                        .collect::<Result<Vec<_>>>()?;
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
