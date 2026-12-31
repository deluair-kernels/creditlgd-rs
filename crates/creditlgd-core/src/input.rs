//! Named numeric projections from CSV or a JSON array of records.
use super::*;
use serde_json::Value;
use std::path::Path;

#[derive(Debug)]
pub struct Table {
    pub rows: Vec<Vec<f64>>,
    pub dropped: usize,
}

fn number(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if ["", ".", "na", "n/a", "nan", "null"]
        .iter()
        .any(|m| s.eq_ignore_ascii_case(m))
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(Some)
        .ok_or("malformed or infinite numeric field")
}

/// Select columns in order. "1" inserts an intercept, "field/100" scales a column.
/// Incomplete rows are counted. Unknown fields and malformed numbers are errors.
pub fn read_table(path: impl AsRef<Path>, columns: &[&str]) -> Result<Table> {
    check(!columns.is_empty())?;
    let fields = columns
        .iter()
        .map(|s| {
            if let Some((name, scale)) = s.rsplit_once('/') {
                let d = number(scale)?.ok_or("missing divisor")?;
                check(d != 0.)?;
                Ok((name, d))
            } else {
                Ok((*s, 1.))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut table = Table {
        rows: vec![],
        dropped: 0,
    };
    let mut add = |values: Vec<Option<f64>>| -> Result<()> {
        if let Some(mut row) = values.into_iter().collect::<Option<Vec<_>>>() {
            for (v, (_, d)) in row.iter_mut().zip(&fields) {
                *v /= d;
                check(v.is_finite())?;
            }
            table.rows.push(row);
        } else {
            table.dropped += 1;
        }
        Ok(())
    };
    let file = std::fs::File::open(&path).map_err(|_| "cannot open input file")?;
    if path.as_ref().extension().is_some_and(|s| s == "json") {
        let data: Vec<Value> =
            serde_json::from_reader(file).map_err(|_| "expected JSON array of records")?;
        for (key, _) in &fields {
            if *key != "1" && !data.iter().any(|r| r.get(*key).is_some()) {
                return Err("unknown JSON field");
            }
        }
        for record in data {
            check(record.is_object())?;
            add(fields
                .iter()
                .map(|&(key, _)| {
                    if key == "1" {
                        return Ok(Some(1.));
                    }
                    match record.get(key) {
                        None | Some(Value::Null) => Ok(None),
                        Some(Value::String(s)) => number(s),
                        Some(v) => v.as_f64().map(Some).ok_or("expected JSON number"),
                    }
                })
                .collect::<Result<_>>()?)?;
        }
    } else {
        let mut csv = csv::Reader::from_reader(file);
        let header = csv.headers().map_err(|_| "invalid CSV header")?;
        let idx = fields
            .iter()
            .map(|&(key, _)| {
                if key == "1" {
                    return Ok(None);
                }
                let mut hits = header.iter().enumerate().filter(|(_, s)| s.trim() == key);
                let (i, _) = hits.next().ok_or("unknown CSV column")?;
                if hits.next().is_some() {
                    return Err("ambiguous CSV column");
                }
                Ok(Some(i))
            })
            .collect::<Result<Vec<_>>>()?;
        for row in csv.records() {
            let r = row.map_err(|_| "malformed CSV row")?;
            add(idx
                .iter()
                .map(|i| match i {
                    None => Ok(Some(1.)),
                    Some(j) => number(&r[*j]),
                })
                .collect::<Result<_>>()?)?;
        }
    }
    if table.rows.is_empty() {
        return Err("no complete rows");
    }
    Ok(table)
}
