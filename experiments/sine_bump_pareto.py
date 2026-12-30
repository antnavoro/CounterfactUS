"""Figure 2 and its appendix counterpart: Pareto fronts of the ordinary CE (sine-bump model).

For each replicate r (sample of size n = 2500, R seed 42 + 100 r) the GPLSIM is
fitted and the ordinary CE (1 - alpha = 0.5) of w0 is computed for 50 values of
  --objective distance:   the prediction threshold rho (minimum distance), 50 equally
                          spaced values from the underlying-model mean at w0 to
                          g^{-1}(1.3) (Figure 2);
  --objective prediction: the distance budget (maximum prediction), 50 equally
                          spaced values in [0, 2.5] (appendix figure).

Output: results/sine_pareto/<family>_<objective>_reps<first>-<last>.csv, with one
row per replicate and threshold. If the model fit of a replicate fails in R, its
rows have an empty status and the R message in the column `error`.
"""
import argparse

import numpy as np
import pandas as pd
from rpy2.rinterface_lib.embedded import RRuntimeError

from common import (RESULTS_DIR, SINE_BETA, SINE_FAMILIES, SINE_LINKS, SINE_MAX_ETA, SINE_TIME_LIMIT, SINE_X0, SINE_Z0,
                    inverse_link, new_output_file, parse_range, sine_counterfactuals, sine_data, sine_mean)

N = 2500
N_THRESHOLDS = 50


def threshold_grid(family, objective):
    if objective == "distance":
        rho_min = float(sine_mean(np.dot(SINE_X0, SINE_BETA), SINE_Z0[0], family))
        rho_max = float(inverse_link(SINE_MAX_ETA, SINE_LINKS[family]))
        return np.linspace(rho_min, rho_max, N_THRESHOLDS)
    return np.linspace(0.0, 2.5, N_THRESHOLDS)


def run(family, objective, reps, time_limit):
    out = new_output_file(RESULTS_DIR / "sine_pareto" / f"{family}_{objective}_reps{reps.start}-{reps.stop - 1}.csv")
    grid = threshold_grid(family, objective)
    if objective == "distance":
        options = dict(prediction_threshold=list(grid), distance_threshold=None, objective="distance")
        threshold_col, value_col = "prediction_threshold", "cost"
    else:
        options = dict(prediction_threshold=None, distance_threshold=list(grid), objective="prediction")
        threshold_col, value_col = "distance_threshold", "y"

    for r in reps:
        X, Z, Y = sine_data(N, family, 42 + 100 * r)
        rows = pd.DataFrame({"rep": r, "k": np.arange(len(grid)), "threshold": grid})
        try:
            res = sine_counterfactuals(X, Z, Y, family, confidence_level=0.5, time_limit=time_limit, **options)
        except RRuntimeError as e:
            print(f"{family} rep {r}: model fit failed in R: {e}")
            rows["status"], rows["value"], rows["error"] = np.nan, np.nan, str(e).strip()
        else:
            if not np.allclose(res[threshold_col].to_numpy(dtype=float), grid):
                raise RuntimeError("Rows returned by compute_counterfactuals are not in threshold order.")
            rows["status"], rows["value"], rows["error"] = res["status"].to_numpy(), res[value_col].to_numpy(), ""
        rows.to_csv(out, mode="a", header=(r == reps.start), index=False)
        print(f"{family} {objective} rep {r} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=SINE_FAMILIES)
    parser.add_argument("--objective", required=True, choices=["distance", "prediction"])
    parser.add_argument("--reps", type=parse_range, default="0:2000", help="replicates start:stop (default 0:2000)")
    parser.add_argument("--time-limit", type=float, default=SINE_TIME_LIMIT, help="Gurobi TimeLimit (s) for each CE.")
    args = parser.parse_args()
    run(args.family, args.objective, args.reps, args.time_limit)
