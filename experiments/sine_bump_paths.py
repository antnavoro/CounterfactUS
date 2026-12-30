"""Figure 1: ordinary and robust CEs of w0 along a path of thresholds (sine-bump model).

One sample of size n = 2500 per family (R seed 0). Thresholds: 10 equally spaced
values from the underlying-model mean at w0 to g^{-1}(1.3), the maximum of the
underlying model. Confidence levels 1 - alpha in {0.5, 0.95}.

Output: results/sine_paths/<family>.csv and results/sine_paths/<family>_model.json
"""
import argparse

import numpy as np

from common import (RESULTS_DIR, SINE_BETA, SINE_FAMILIES, SINE_LINKS, SINE_MAX_ETA, SINE_X0, SINE_Z0,
                    inverse_link, new_output_file, save_model, sine_counterfactuals, sine_data, sine_mean)

N = 2500
SEED = 0
CONFIDENCE_LEVELS = [0.5, 0.95]
N_THRESHOLDS = 10


def thresholds(family):
    rho_min = float(sine_mean(np.dot(SINE_X0, SINE_BETA), SINE_Z0[0], family))
    rho_max = float(inverse_link(SINE_MAX_ETA, SINE_LINKS[family]))
    return np.linspace(rho_min, rho_max, N_THRESHOLDS)


def run(family):
    out_dir = RESULTS_DIR / "sine_paths"
    out_csv = new_output_file(out_dir / f"{family}.csv")
    out_model = new_output_file(out_dir / f"{family}_model.json")
    X, Z, Y = sine_data(N, family, SEED)
    res = sine_counterfactuals(X, Z, Y, family, prediction_threshold=list(thresholds(family)),
                               distance_threshold=None, objective="distance",
                               confidence_level=CONFIDENCE_LEVELS)
    res = save_model(res, out_model, extra={"X_min": X.min().tolist(), "X_max": X.max().tolist()})
    res.to_csv(out_csv, index=False)
    print(f"{family}: {len(res)} CEs, statuses {res['status'].value_counts().to_dict()} -> {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="+", default=SINE_FAMILIES, choices=SINE_FAMILIES)
    for family in parser.parse_args().families:
        run(family)
