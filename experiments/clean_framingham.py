"""Builds data/framingham_carroll_1997_cleaned.csv from data/framingham_carroll_1997_prepared.csv.

Covariates are min-max normalized. Observations are removed in two steps:
 1. A logistic GLM is fitted to all covariates; with beta the normalized
    coefficients of (age, log_sbp, log_chol), observations with index
    x^T beta outside [-1.2, -0.4] are removed.
 2. The GPLSIM is fitted (renormalizing the covariates), observations with index
    outside [0.4, 1.2] are removed, and this is repeated until none is removed.
The response is coded as in the prepared file (Y = 1: coronary heart disease).
"""
import argparse

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from counterfactus.fit_GPLSIM import fit_gplsim_loglik

from common import DATA_DIR, new_output_file

X_COLS = ["X1_age", "X2_log_sbp", "X3_log_chol"]
Z_COLS = ["Z_smoker"]


def min_max(a):
    lo, hi = a.min(axis=0), a.max(axis=0)
    return (a - lo) / (hi - lo)


def clean(df):
    y = 1.0 - df["Y"].to_numpy(dtype=float)
    X = min_max(df[X_COLS].to_numpy(dtype=float))
    Z = min_max(df[Z_COLS].to_numpy(dtype=float))

    XZ = np.hstack([X, Z])
    ro.globalenv["y_pilot"] = ro.FloatVector(y)
    ro.globalenv["xz_pilot"] = ro.r.matrix(ro.FloatVector(XZ.ravel(order="F")), nrow=XZ.shape[0], ncol=XZ.shape[1])
    coefs = np.array(ro.r("coef(glm(y_pilot ~ xz_pilot, family = binomial(link = 'logit')))"))
    beta = coefs[1:1 + len(X_COLS)] / np.linalg.norm(coefs[1:1 + len(X_COLS)])
    u = X @ beta
    keep = (u >= -1.2) & (u <= -0.4)
    print(f"Step 1: {np.sum(~keep)} observations removed, {np.sum(keep)} remain.")
    df = df[keep].reset_index(drop=True)

    while True:
        X = min_max(df[X_COLS].to_numpy(dtype=float))
        Z = min_max(df[Z_COLS].to_numpy(dtype=float))
        beta, *_ = fit_gplsim_loglik(X=X, Z=Z, Y=1.0 - df["Y"].to_numpy(dtype=float),
                                     family_name="binomial", link_name="logit")
        u = X @ np.asarray(beta)
        keep = (u >= 0.4) & (u <= 1.2)
        if keep.all():
            return df
        print(f"Step 2: {np.sum(~keep)} observations removed, {np.sum(keep)} remain.")
        df = df[keep].reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(DATA_DIR / "framingham_carroll_1997_cleaned.csv"))
    out = new_output_file(parser.parse_args().output)
    prepared = pd.read_csv(DATA_DIR / "framingham_carroll_1997_prepared.csv")
    cleaned = clean(prepared)[X_COLS + Z_COLS + ["Y"]]
    cleaned["Y"] = cleaned["Y"].astype(int)
    cleaned.to_csv(out, index=False)
    print(f"{len(prepared)} -> {len(cleaned)} observations -> {out}")
