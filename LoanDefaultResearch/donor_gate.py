"""
donor_gate.py -- decide WHICH donor attributes are worth transferring (run before fusing).

    python donor_gate.py datasets/raw/lendingclub_donor_sample.csv

Statistical matching can only move information that the shared (matching) variables carry.
For every candidate attribute we measure how well it can be predicted from those variables in
the DONOR data (5-fold CV):
    numeric attribute -> R^2          keep if >= 0.05
    binary attribute  -> ROC-AUC      keep if >= 0.55
We report two matching sets so the paper can show the improvement over the original 3-variable design:
    "narrow"   : log income + home ownership                       (age is not available in Lending Club)
    "expanded" : narrow + employment length + log loan amount + credit-history length + loan intent
If fewer than ~3 attributes pass with the expanded set, fusion with this donor is not worthwhile.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score

NUMERIC = ["fico", "revol_util", "revol_bal", "open_acc", "total_acc", "inq_last_6mths", "delinq_2yrs", "mort_acc"]
BINARY = ["pub_rec_any", "bankruptcy_any"]
R2_MIN, AUC_MIN = 0.05, 0.55


def design(df, expanded):
    X = pd.DataFrame({"log_income": np.log1p(df.annual_inc)})
    X = pd.concat([X, pd.get_dummies(df.home_ownership, prefix="home", dtype=float)], axis=1)
    if expanded:
        X["emp_length_years"] = df.emp_length_years
        X["log_loan_amnt"] = np.log1p(df.loan_amnt)
        X["cred_hist_years"] = df.cred_hist_years
        X = pd.concat([X, pd.get_dummies(df.loan_intent_equiv, prefix="intent", dtype=float)], axis=1)
    return X


def score(X, y, binary):
    if binary:
        m = HistGradientBoostingClassifier(max_iter=100, random_state=0)
        return cross_val_score(m, X, y, cv=5, scoring="roc_auc").mean()
    m = HistGradientBoostingRegressor(max_iter=100, random_state=0)
    return cross_val_score(m, X, y, cv=5, scoring="r2").mean()


def main(path, max_rows=60_000):
    df = pd.read_csv(path)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=0)
    Xn, Xe = design(df, False), design(df, True)
    rows = []
    for attr, binary in [(a, False) for a in NUMERIC] + [(b, True) for b in BINARY]:
        if attr not in df.columns or df[attr].notna().sum() < 1000:
            continue
        ok = df[attr].notna()
        sn = score(Xn[ok], df.loc[ok, attr], binary)
        se = score(Xe[ok], df.loc[ok, attr], binary)
        thr = AUC_MIN if binary else R2_MIN
        rows.append({"attribute": attr, "metric": "AUC" if binary else "R2",
                     "narrow": round(sn, 3), "expanded": round(se, 3), "threshold": thr,
                     "keep": "YES" if se >= thr else "no"})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    keep = out[out.keep == "YES"].attribute.tolist()
    print(f"\nattributes passing the gate ({len(keep)}): {keep}")
    print("VERDICT:", "fusion worthwhile" if len(keep) >= 3 else
          "fewer than 3 usable attributes -> do NOT build the paper around fusion with this donor")
    out.to_csv("results/donor_gate.csv", index=False)
    return keep


if __name__ == "__main__":
    main(sys.argv[1])
