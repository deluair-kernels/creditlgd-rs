# Empirical inputs

These are byte-for-byte copies of the staged public extracts. Counts exclude the CSV header. SHA-256 covers all bytes including line endings.

| Local source copied into this directory | Publisher and coverage | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| `/tmp/sota-data/fdic_call_2026q3.csv` | [FDIC BankFind financial reports](https://banks.data.fdic.gov/bankfind-suite/financialreporting), REPDTE 20260930, one row per CERT | 4,267 | 65 | `fefcfe6c3dc66a1372f05e7043cce60dcf2e94c190dac19b9bf28d6f773e4ea8` |
| `/tmp/sota-data/fed_chgdel_quarterly.csv` | [Federal Reserve Board, Charge-Off and Delinquency Rates on Loans and Leases at Commercial Banks](https://www.federalreserve.gov/releases/chargeoff/), 1985 Q1 through 2026 Q3 | 167 | 17 | `c9965de26ea6bf0a48ea9be838138b9149f5d4ab9f34c62e40a8206e8c1ace4e` |

Publisher links identify the series. The staged CSVs are the precise sources for this run. The extraction timestamps, original query parameters and revision history were not supplied. To reproduce the copies on the staging host run `cp /tmp/sota-data/{fdic_call_2026q3,fed_chgdel_quarterly}.csv data/` from the repository root.

The stress replay uses LNLSNET, EQ and ASSET in thousands of dollars, divided by one million to obtain billions. It applies the total annualized net charge-off rate chg_total in percent divided by 100. The descriptive fractional logit also uses del_total in percentage points. No missing values occur in these selected fields. Empty series entries elsewhere are missing, never zeros. The cross product is a scenario calculation on a fixed book. There are no matched historical bank-quarter outcomes.
