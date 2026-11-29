"""
lc_donor_prep.py -- turn the big Lending Club "accepted loans" CSV into a small, clean donor file.

Run it LOCALLY (the raw file is ~1.6 GB):
    python lc_donor_prep.py path/to/accepted_2007_to_2018Q4.csv --n 150000 \
           --out datasets/raw/lendingclub_donor_sample.csv

What it does
  * reads only the columns we need, in chunks (low memory)
  * keeps individual applications with the shared matching variables present
  * parses Lending Club's text formats ("10+ years", "Dec-2015", "83.7%")
  * maps LC `purpose` onto the recipient's six `loan_intent` classes (assumption documented below)
  * deliberately DROPS lender-assigned fields (grade, sub_grade, int_rate) and the outcome
    (loan_status): they describe LC's decision, not the borrower, and must never be transferred.
  * draws a reproducible random sample (seed 42)
Output columns are the matching variables + the candidate donor attributes used by donor_gate.py.
"""
import argparse
import numpy as np
import pandas as pd

WANTED = [
    "annual_inc", "home_ownership", "emp_length", "loan_amnt", "purpose",
    "earliest_cr_line", "issue_d", "fico_range_low", "fico_range_high", "revol_util",
    "revol_bal", "open_acc", "total_acc", "inq_last_6mths", "delinq_2yrs", "pub_rec",
    "pub_rec_bankruptcies", "mort_acc", "application_type",
]

# ASSUMPTION (state it in the paper): LC purposes -> recipient loan_intent
PURPOSE_MAP = {
    "debt_consolidation": "DEBTCONSOLIDATION", "credit_card": "DEBTCONSOLIDATION",
    "home_improvement": "HOMEIMPROVEMENT", "medical": "MEDICAL", "educational": "EDUCATION",
    "small_business": "VENTURE",
}  # everything else (car, house, vacation, wedding, moving, major_purchase, other, ...) -> PERSONAL


def parse_emp_length(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out[s.str.startswith("<", na=False)] = 0.0
    out[s.str.startswith("10+", na=False)] = 10.0
    num = pd.to_numeric(s.str.extract(r"(\d+)")[0], errors="coerce")
    mask = out.isna() & num.notna()
    out[mask] = num[mask]
    return out


def to_pct_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace("%", "", regex=False), errors="coerce")


def clean_chunk(ch: pd.DataFrame) -> pd.DataFrame:
    if "application_type" in ch.columns:
        ch = ch[ch["application_type"].astype("string").str.lower() == "individual"]
    issue = pd.to_datetime(ch["issue_d"], format="%b-%Y", errors="coerce")
    first = pd.to_datetime(ch["earliest_cr_line"], format="%b-%Y", errors="coerce")
    out = pd.DataFrame(index=ch.index)
    out["annual_inc"] = pd.to_numeric(ch["annual_inc"], errors="coerce")
    ho = ch["home_ownership"].astype("string").str.upper().str.strip()
    out["home_ownership"] = ho.where(ho.isin(["RENT", "OWN", "MORTGAGE"]), "OTHER")
    out["emp_length_years"] = parse_emp_length(ch["emp_length"])
    out["loan_amnt"] = pd.to_numeric(ch["loan_amnt"], errors="coerce")
    pur = ch["purpose"].astype("string").str.lower().str.strip()
    out["loan_intent_equiv"] = pur.map(PURPOSE_MAP).fillna("PERSONAL")
    out["cred_hist_years"] = (issue - first).dt.days / 365.25
    out["fico"] = (pd.to_numeric(ch["fico_range_low"], errors="coerce")
                   + pd.to_numeric(ch["fico_range_high"], errors="coerce")) / 2
    out["revol_util"] = to_pct_number(ch["revol_util"])
    for c in ["revol_bal", "open_acc", "total_acc", "inq_last_6mths", "delinq_2yrs", "mort_acc"]:
        out[c] = pd.to_numeric(ch[c], errors="coerce") if c in ch.columns else np.nan
    # binary history flags (aggregated as proportions after matching, like Bankruptcy/PrevDefault before)
    out["pub_rec_any"] = (pd.to_numeric(ch["pub_rec"], errors="coerce") > 0).astype(float)
    pb = pd.to_numeric(ch["pub_rec_bankruptcies"], errors="coerce") if "pub_rec_bankruptcies" in ch.columns else np.nan
    out["bankruptcy_any"] = (pb > 0).astype(float).where(pd.Series(pb, index=ch.index).notna())
    out["issue_year"] = issue.dt.year
    core = ["annual_inc", "emp_length_years", "loan_amnt", "cred_hist_years", "fico", "issue_year"]
    out = out.dropna(subset=core)
    out = out[(out.annual_inc > 1000) & (out.annual_inc <= 1_000_000) & (out.loan_amnt > 0)
              & (out.cred_hist_years >= 0)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_csv")
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--out", default="datasets/raw/lendingclub_donor_sample.csv")
    ap.add_argument("--chunksize", type=int, default=250_000)
    a = ap.parse_args()

    parts = []
    reader = pd.read_csv(a.raw_csv, usecols=lambda c: c in WANTED, chunksize=a.chunksize, low_memory=False)
    for i, ch in enumerate(reader, 1):
        if "issue_d" not in ch.columns:
            raise SystemExit("issue_d column missing: need the 'accepted loans' file, not 'rejected'.")
        parts.append(clean_chunk(ch))
        print(f"chunk {i}: kept {len(parts[-1]):,}")
    df = pd.concat(parts, ignore_index=True)
    print(f"total usable donors: {len(df):,}")
    if len(df) > a.n:
        df = df.sample(a.n, random_state=42).reset_index(drop=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows -> {a.out}")
    print(df.describe(include='all').T[["count", "mean", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
