"""Figures 3, 4 and 12: Monte Carlo study of the ordinary and robust CEs (sine-bump model).

For each sample size n and replicate r (R seed 42 + 100 r) the GPLSIM is fitted
and the CE of w0 for rho = g^{-1}(0.6) is computed for 1 - alpha in
{0.5, 0.9, 0.95, 0.99}. The three figures are computed from these results:
distance to the CE of the underlying model (Fig. 3, 1 - alpha in {0.5, 0.95}),
coverage (Fig. 4, 1 - alpha in {0.9, 0.95, 0.99}) and underlying-model mean at
the robust CE (Fig. 5, 1 - alpha = 0.95). Each CE is solved with Gurobi
FeasibilityTol = 1e-9.

Output: results/sine_mc/<family>_n<n>_reps<first>-<last>.csv, with one row per
replicate and confidence level. If the model fit of a replicate fails in R, or its
sandwich covariance matrix is not positive definite, its rows have an empty status
and the error message in the column `error`.
"""
import argparse

import numpy as np
import pandas as pd
from rpy2.rinterface_lib.embedded import RRuntimeError

from common import (RESULTS_DIR, SINE_FAMILIES, SINE_LINKS, inverse_link, new_output_file, parse_range,
                    sine_counterfactuals, sine_data)

SAMPLE_SIZES = [500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
CONFIDENCE_LEVELS = [0.5, 0.9, 0.95, 0.99]
ETA_THRESHOLD = 0.6
FEASIBILITY_TOL = 1e-9
KEEP = ["status", "x_cf_x1", "x_cf_x2", "x_cf_x3", "z_cf_z1", "y", "theta", "robust_theta", "y_sqrt"]


def run(family, n, reps):
    out = new_output_file(RESULTS_DIR / "sine_mc" / f"{family}_n{n}_reps{reps.start}-{reps.stop - 1}.csv")
    rho = float(inverse_link(ETA_THRESHOLD, SINE_LINKS[family]))
    for r in reps:
        X, Z, Y = sine_data(n, family, 42 + 100 * r)
        rows = pd.DataFrame({"rep": r, "n": n, "confidence_level": CONFIDENCE_LEVELS})
        try:
            res = sine_counterfactuals(X, Z, Y, family, prediction_threshold=rho, distance_threshold=None,
                                       objective="distance", confidence_level=CONFIDENCE_LEVELS,
                                       feasibility_tol=FEASIBILITY_TOL)
        except (RRuntimeError, np.linalg.LinAlgError) as e:
            print(f"{family} n={n} rep {r} failed: {e}")
            for c in KEEP:
                rows[c] = np.nan
            rows["error"] = str(e).strip()
        else:
            if not np.allclose(res["confidence_level"].to_numpy(dtype=float), CONFIDENCE_LEVELS):
                raise RuntimeError("Rows returned by compute_counterfactuals are not in the expected order.")
            for c in KEEP:
                rows[c] = res[c].to_numpy()
            rows["error"] = ""
        rows.to_csv(out, mode="a", header=(r == reps.start), index=False)
        print(f"{family} n={n} rep {r} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=SINE_FAMILIES)
    parser.add_argument("--n", type=int, nargs="+", default=SAMPLE_SIZES, help="sample sizes (default: all)")
    parser.add_argument("--reps", type=parse_range, default="0:2000", help="replicates start:stop (default 0:2000)")
    args = parser.parse_args()
    for n in args.n:
        run(args.family, n, args.reps)
