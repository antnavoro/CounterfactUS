"""Counterfactual explanations for the real datasets (Section 5 and Appendices C and D).

The model is fitted and, for p = 1, ..., 50, the observation whose predicted value
is closest to the p-th percentile of the predicted values is taken as a factual
instance. With rho_p the p-th percentile of the predicted values, k the number of
covariates and L = min(k - #immutable - 1, 3), the CEs computed are

  design               instances             thresholds         1 - alpha               sparsity
  rest                 percentiles not S10   rho_50             0.5, 0.95               none
  s10_confidence       S10 = {10,...,50}     rho_50             0.5, 0.9, 0.95, 0.99    none
  s10_sparsity         S10                   rho_50             0.5, 0.95               1..L
  s10_high_threshold   S10                   rho_60..rho_90     0.5, 0.95               none, 1..L

All of them are solved in one call to compute_counterfactuals. Output:
results/real/<dataset>.csv (one row per CE) and results/real/<dataset>_model.json.
"""
import argparse

import numpy as np
from counterfactus import compute_counterfactuals
from counterfactus.fit_GPLSIM import fit_gplsim_loglik
from counterfactus.main import _normalize_df, _preprocess_and_infer_types

from common import REAL_DATASETS, RESULTS_DIR, load_dataset, new_output_file, save_model

S10 = [10, 20, 30, 40, 50]
HIGH_PERCENTILES = [60, 70, 80, 90]


def normalized_covariates(df):
    """Covariates encoded and min-max normalized as compute_counterfactuals does before fitting."""
    if df is None:
        return None, [], [], []
    processed, columns, *_ = _preprocess_and_infer_types(df, list(df.columns))
    normalized, mins, maxs = _normalize_df(processed)
    return normalized, columns, [float(v) for v in mins], [float(v) for v in maxs]


def select_instances(y_pred):
    """Observation closest to each percentile 1..50 of the fitted values.
    Returns {observation: percentile}; S10 observations keep their S10 percentile."""
    nearest = {p: int(np.argmin(np.abs(y_pred - np.percentile(y_pred, p)))) for p in range(1, 51)}
    s10 = [nearest[p] for p in S10]
    if len(set(s10)) < len(S10):
        raise RuntimeError(f"Two S10 percentiles have the same nearest observation: {dict(zip(S10, s10))}")
    percentile = {}
    for p, i in nearest.items():
        percentile.setdefault(i, p)
    for p in S10:
        percentile[nearest[p]] = p
    unused = [p for p, i in nearest.items() if percentile[i] != p]
    if unused:
        print(f"Percentiles {unused} have the same nearest observation as another percentile and are not used.")
    return percentile, s10


def build_tasks(percentile, s10, y_pred, max_sparsity):
    median = float(np.percentile(y_pred, 50))
    high = [float(np.percentile(y_pred, p)) for p in HIGH_PERCENTILES]
    sparsities = list(range(1, max_sparsity + 1))
    rest = [i for i in percentile if i not in s10]
    designs = [
        ("rest", rest, [median], [0.5, 0.95], [None]),
        ("s10_confidence", s10, [median], [0.5, 0.9, 0.95, 0.99], [None]),
        ("s10_sparsity", s10, [median], [0.5, 0.95], sparsities),
        ("s10_high_threshold", s10, high, [0.5, 0.95], [None] + sparsities),
    ]
    tasks = []
    for design, instances, thresholds, confidences, l0s in designs:
        for i in instances:
            for t in thresholds:
                for l0 in l0s:
                    for c in confidences:
                        tasks.append({"design": design, "instance": i, "percentile": percentile[i],
                                      "prediction_threshold": t, "max_l0": l0, "confidence_level": c})
    return tasks, median, high


def run(name, time_limit):
    out_csv = new_output_file(RESULTS_DIR / "real" / f"{name}.csv")
    out_model = new_output_file(RESULTS_DIR / "real" / f"{name}_model.json")
    data = load_dataset(name)

    # Same fit as the one inside compute_counterfactuals (robust CEs are requested,
    # so it is fitted with robustness=True), used to choose the factual instances.
    Xn, x_columns, x_mins, x_maxs = normalized_covariates(data.X)
    Zn, z_columns, z_mins, z_maxs = normalized_covariates(data.Z)
    beta, gamma, knots, _, y_pred, _, _ = fit_gplsim_loglik(
        X=Xn, Z=Zn, Y=data.Y, family_name=data.family, link_name=data.link, robustness=True)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_pred) != len(data.Y):
        raise RuntimeError(f"{len(y_pred)} fitted values for {len(data.Y)} observations.")

    percentile, s10 = select_instances(y_pred)
    n_immutable = len(data.immutable_x or [])
    max_sparsity = min(len(data.covariates) - n_immutable - 1, 3)
    tasks, median, high = build_tasks(percentile, s10, y_pred, max_sparsity)
    instances = [t["instance"] for t in tasks]
    print(f"{name}: {len(percentile)} instances, {len(tasks)} CEs, TimeLimit {time_limit} s.")

    results = compute_counterfactuals(
        X=data.X, Z=data.Z, Y=data.Y, family=data.family, link=data.link,
        x0s=data.X.iloc[instances] if data.X is not None else None,
        z0s=data.Z.iloc[instances] if data.Z is not None else None,
        prediction_threshold=[t["prediction_threshold"] for t in tasks],
        max_l0=[t["max_l0"] for t in tasks],
        confidence_level=[t["confidence_level"] for t in tasks],
        objective="distance", distance="default",
        weights_x=data.weights_x, weights_z=data.weights_z, immutable_x=data.immutable_x,
        gurobi_params={"TimeLimit": time_limit},
        use_zip_iteration=True, plot_figures=False, output_csv="")

    # The rows must correspond to the tasks, and the model to the one used above.
    if len(results) != len(tasks):
        raise RuntimeError(f"{len(results)} rows returned for {len(tasks)} tasks.")
    if list(results["id_x0"]) != instances:
        raise RuntimeError("id_x0 of the output does not match the requested instances.")
    if not np.allclose(results["prediction_threshold"], [t["prediction_threshold"] for t in tasks]) or \
            not np.allclose(results["confidence_level"], [t["confidence_level"] for t in tasks]) or \
            [None if v is None or np.isnan(v) else int(v) for v in results["max_l0"]] != [t["max_l0"] for t in tasks]:
        raise RuntimeError("Thresholds, confidence levels or max_l0 of the output do not match the tasks.")
    for column, value in (("beta", beta), ("gamma", gamma), ("knots", knots)):
        fitted = np.asarray(results[column].iloc[0], dtype=float)
        value = np.asarray([] if value is None else value, dtype=float)
        if fitted.shape != value.shape or not np.allclose(fitted, value):
            raise RuntimeError(f"The fit inside compute_counterfactuals gives a different {column}.")

    results.insert(0, "design", [t["design"] for t in tasks])
    results.insert(1, "instance", instances)
    results.insert(2, "percentile", [t["percentile"] for t in tasks])
    results.insert(3, "y_observed", data.Y[instances])

    extra = {"dataset": name, "family": data.family, "link": data.link,
             "x_columns": x_columns, "x_mins": x_mins, "x_maxs": x_maxs,
             "z_columns": z_columns, "z_mins": z_mins, "z_maxs": z_maxs,
             "median_threshold": median, "high_thresholds": high,
             "max_sparsity": max_sparsity, "time_limit": time_limit}
    if Zn is not None:
        linear_term = np.asarray(Zn) @ np.asarray(gamma, dtype=float)
        extra["linear_term_range"] = [float(linear_term.min()), float(linear_term.max())]
    results = save_model(results, out_model, extra)
    results.to_csv(out_csv, index=False)
    print(f"Status counts: {results['status'].value_counts().to_dict()}")
    print(f"Saved {out_csv} and {out_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=REAL_DATASETS)
    parser.add_argument("--time-limit", type=float, default=3600, help="Gurobi TimeLimit (s) for each CE.")
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, args.time_limit)
