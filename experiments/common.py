"""Definitions shared by the experiment scripts: paths, link functions, the
sine-bump model of the simulation study and the real datasets."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"

# Gurobi statuses for which the package may return a solution:
# OPTIMAL (2), TIME_LIMIT (9) and SUBOPTIMAL (13). A row with one of these
# statuses but no incumbent has NaN in the solution columns.
SOLVED_STATUSES = (2, 9, 13)


def inverse_link(eta, link):
    eta = np.asarray(eta, dtype=float)
    if link == "identity":
        return eta
    if link == "logit":
        return 1.0 / (1.0 + np.exp(-eta))
    if link == "probit":
        return norm.cdf(eta)
    if link == "log":
        return np.exp(eta)
    raise ValueError(f"Unknown link: {link}")


def link_function(mu, link):
    mu = np.asarray(mu, dtype=float)
    if link == "identity":
        return mu
    if link == "logit":
        return np.log(mu / (1.0 - mu))
    if link == "probit":
        return norm.ppf(mu)
    if link == "log":
        return np.log(mu)
    raise ValueError(f"Unknown link: {link}")


def has_solution(df, column):
    """Rows for which the solver returned a solution (value of `column` available)."""
    return df["status"].isin(SOLVED_STATUSES) & df[column].notna()


def eval_piecewise_polynomial(t, knots, coeffs):
    """Evaluate the fitted ridge function eta at t.

    `knots` and `coeffs` are the ones returned by compute_counterfactuals:
    on [knots[i], knots[i+1]] the function is sum_k coeffs[i][k] * t**k.
    Values outside [knots[0], knots[-1]] use the first or last piece.
    """
    t = np.asarray(t, dtype=float)
    knots = np.asarray(knots, dtype=float)
    piece = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(coeffs) - 1)
    out = np.empty_like(t)
    for i, c in enumerate(coeffs):
        mask = piece == i
        out[mask] = np.polynomial.polynomial.polyval(t[mask], c)
    return out


def new_output_file(path):
    """Return `path` after checking that it does not exist, so that results from
    different runs are never mixed. Creates the parent folder."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists. Delete it or choose another output.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def parse_range(text):
    """'0:2000' -> range(0, 2000)."""
    start, stop = (int(v) for v in text.split(":"))
    return range(start, stop)


def save_model(results, path, extra=None):
    """Store the fitted model returned in the columns of a compute_counterfactuals
    output (identical in all rows of one call) and drop those columns."""
    model_cols = ["beta", "gamma", "knots", "coefficients"]
    first = results.iloc[0]
    for c in model_cols:
        if any(results[c].map(lambda v: v != first[c])):
            raise RuntimeError(f"Column {c} differs between rows of the same call.")
    model = {c: [float(v) for v in first[c]] for c in ["beta", "gamma", "knots"]}
    model["coefficients"] = [[float(v) for v in piece] for piece in first["coefficients"]]
    if extra:
        model.update(extra)
    with open(new_output_file(path), "w") as f:
        json.dump(model, f, indent=1)
    return results.drop(columns=model_cols)


def load_model(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Sine-bump model (Carroll et al., 1997), as simulated by gplsim::generate_data:
# X ~ U[0,1]^3, Z alternating 0/1, eta(u) = sin(pi (u - c1) / (c2 - c1)),
# linear predictor eta(x^T beta) + 0.3 z with beta = (1,1,1)/sqrt(3).
# ---------------------------------------------------------------------------
SINE_C1, SINE_C2 = 0.3912, 1.3409
SINE_GAMMA = 0.3
SINE_BETA = np.ones(3) / np.sqrt(3)
SINE_MAX_ETA = 1.0 + SINE_GAMMA
SINE_LINKS = {"gaussian": "identity", "binomial": "logit", "poisson": "log"}
SINE_FAMILIES = ["gaussian", "binomial", "poisson"]
SINE_X0 = [0.25, 0.25, 0.25]
SINE_Z0 = [0.0]
SINE_TIME_LIMIT = 9000


def sine_eta(u, z):
    return np.sin(np.pi * (np.asarray(u) - SINE_C1) / (SINE_C2 - SINE_C1)) + SINE_GAMMA * np.asarray(z)


def sine_mean(u, z, family):
    return inverse_link(sine_eta(u, z), SINE_LINKS[family])


def sine_data(n, family, seed):
    """Draw a sample with gplsim::generate_data after set.seed(seed)."""
    import rpy2.robjects as ro
    ro.r(f"set.seed({int(seed)})")
    ro.r(f"sine_data <- gplsim::generate_data({int(n)}, family = '{family}')")
    X = pd.DataFrame(np.array(ro.r("sine_data$X")), columns=["x1", "x2", "x3"])
    Z = pd.DataFrame({"z1": np.array(ro.r("sine_data$Z"), dtype=float)})
    Y = np.array(ro.r("sine_data$Y"), dtype=float).ravel()
    return X, Z, Y


def sine_counterfactuals(X, Z, Y, family, time_limit=SINE_TIME_LIMIT, feasibility_tol=1e-6, **options):
    """compute_counterfactuals for w0 = (0.25, 0.25, 0.25, 0) with the settings of
    the simulation study; `options` holds thresholds, objective and confidence levels,
    and `time_limit` and `feasibility_tol` are the Gurobi TimeLimit (s) and
    FeasibilityTol of each CE."""
    from counterfactus import compute_counterfactuals
    return compute_counterfactuals(
        X=X, Z=Z, Y=Y, family=family, link=SINE_LINKS[family],
        x0s=[SINE_X0], z0s=[SINE_Z0], distance="default", max_l0=None,
        immutable_x=[False] * 3, immutable_z=[False],
        weights_x=[(1.0, 1.0)] * 3, bounds_x=[(0.0, 1.0)] * 3,
        weights_z=[(1.0, 1.0)], bounds_z=[(0.0, 1.0)],
        gurobi_params={"TimeLimit": time_limit, "FeasibilityTol": feasibility_tol},
        plot_figures=False, output_csv="", **options)


def sine_population_ce(family, threshold=None, max_distance=None):
    """CE for the underlying sine-bump model, solved with Gurobi.

    With `threshold`: minimum distance such that the mean is >= threshold.
    With `max_distance`: maximum mean such that the distance is <= max_distance.
    The distance is the one of the empirical problem with unit weights:
    ||x - x0||_2 + |z - z0|. Returns None if the problem is infeasible.
    """
    import gurobipy as gp
    from gurobipy import GRB
    if (threshold is None) == (max_distance is None):
        raise ValueError("Give exactly one of threshold and max_distance.")
    m = gp.Model()
    m.Params.OutputFlag = 0
    x = m.addVars(3, lb=0.0, ub=1.0)
    z = m.addVar(vtype=GRB.BINARY)
    arg = m.addVar(lb=-GRB.INFINITY)
    m.addConstr(arg == np.pi * (gp.quicksum(SINE_BETA[i] * x[i] for i in range(3)) - SINE_C1) / (SINE_C2 - SINE_C1))
    s = m.addVar(lb=-1.0, ub=1.0)
    m.addGenConstrSin(arg, s)
    eta = m.addVar(lb=-GRB.INFINITY)
    m.addConstr(eta == s + SINE_GAMMA * z)
    dist_x = m.addVar(lb=0.0)
    m.addQConstr(dist_x * dist_x >= gp.quicksum((x[i] - SINE_X0[i]) * (x[i] - SINE_X0[i]) for i in range(3)))
    dist_z = m.addVar(lb=0.0)
    m.addConstr(dist_z >= z - SINE_Z0[0])
    m.addConstr(dist_z >= SINE_Z0[0] - z)
    distance = dist_x + dist_z
    if threshold is not None:
        m.addConstr(eta >= float(link_function(threshold, SINE_LINKS[family])))
        m.setObjective(distance, GRB.MINIMIZE)
    else:
        m.addConstr(distance <= max_distance)
        m.setObjective(eta, GRB.MAXIMIZE)
    m.optimize()
    if m.Status == GRB.INFEASIBLE:
        return None
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Population CE not solved to optimality (Gurobi status {m.Status}).")
    return {"x": np.array([x[i].X for i in range(3)]), "z": round(z.X),
            "distance": distance.getValue(), "mean": float(inverse_link(eta.X, SINE_LINKS[family]))}


# ---------------------------------------------------------------------------
# Real datasets
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    name: str
    X: pd.DataFrame | None  # covariates of the single-index (nonparametric) term
    Z: pd.DataFrame | None  # covariates of the linear term
    Y: np.ndarray
    family: str
    link: str
    weights_x: dict | None = None
    weights_z: dict | None = None
    immutable_x: list | None = None
    covariates: list = field(default_factory=list)  # original order, for tables


REAL_DATASETS = ["framingham", "framingham_modified", "munich_dust", "munich_probit",
                 "seoul_bike_sharing_demand_glm", "communities_and_crime", "communities_and_crime_gplsim"]

# Columns (0-based, among the 100 covariates) of the single-index term in the GPLSIM
# fitted to the communities and crime dataset; the remaining 68 enter linearly.
COMMUNITIES_X_INDICES = [1, 2, 3, 7, 12, 15, 22, 27, 28, 29, 30, 34, 44, 45, 50, 51, 58, 60,
                         65, 68, 72, 74, 75, 78, 81, 83, 85, 87, 89, 90, 97, 99]


def load_dataset(name):
    if name in ("framingham", "framingham_modified"):
        df = pd.read_csv(DATA_DIR / "framingham_carroll_1997_cleaned.csv")
        X = df[["X1_age", "X2_log_sbp", "X3_log_chol"]].astype(float)
        Z = df[["Z_smoker"]].astype(float)
        Y = 1.0 - df["Y"].to_numpy(dtype=float)  # 1 = no coronary heart disease
        data = Dataset(name, X, Z, Y, "binomial", "logit", covariates=list(X.columns) + list(Z.columns))
        if name == "framingham_modified":
            rng_sbp = X["X2_log_sbp"].max() - X["X2_log_sbp"].min()
            rng_chol = X["X3_log_chol"].max() - X["X3_log_chol"].min()
            # (weight to decrease, weight to increase)
            data.weights_x = {"X2_log_sbp": (0.25 / rng_sbp ** 2, 1.0 / rng_sbp ** 2),
                              "X3_log_chol": (0.25 / rng_chol ** 2, 1.0 / rng_chol ** 2)}
            data.weights_z = {"Z_smoker": (0.1, 0.05)}
            data.immutable_x = ["X1_age"]
        return data

    if name in ("munich_dust", "munich_probit"):
        df = pd.read_csv(DATA_DIR / "munich_dust_carroll_1997_prepared.csv")
        X = df[["X1_log_dust", "X2_years"]].astype(float)
        Z = df[["Z_smoker"]].astype(float)
        Y = 1.0 - df["Y"].to_numpy(dtype=float)  # 1 = no bronchitis
        link = "logit" if name == "munich_dust" else "probit"
        return Dataset(name, X, Z, Y, "binomial", link, covariates=list(X.columns) + list(Z.columns))

    if name == "seoul_bike_sharing_demand_glm":
        df = pd.read_csv(DATA_DIR / "SeoulBikeData.csv", encoding="latin1")
        df["Functioning Day"] = df["Functioning Day"].map({"Yes": 1.0, "No": 0.0})
        df["Holiday"] = df["Holiday"].map({"Holiday": 1.0, "No Holiday": 0.0})
        Y = df["Rented Bike Count"].to_numpy(dtype=float)
        Z = df.drop(columns=["Date", "Rented Bike Count"])
        return Dataset(name, None, Z, Y, "poisson", "log", covariates=list(Z.columns))

    if name in ("communities_and_crime", "communities_and_crime_gplsim"):
        with open(DATA_DIR / "communities.names") as f:
            columns = [line.split()[1] for line in f if line.startswith("@attribute")]
        df = pd.read_csv(DATA_DIR / "communities.data", header=None, names=columns, na_values="?")
        df = df.drop(columns=["state", "county", "community", "communityname", "fold"])
        n_missing = df.isna().sum()
        df = df.drop(columns=n_missing[n_missing > 1].index).dropna()
        Y = 1.0 - df["ViolentCrimesPerPop"].to_numpy(dtype=float)  # 1 = fewest violent crimes
        W = df.drop(columns=["ViolentCrimesPerPop"]).astype(float).reset_index(drop=True)
        if name == "communities_and_crime":
            return Dataset(name, W, None, Y, "gaussian", "identity", covariates=list(W.columns))
        x_cols = [W.columns[i] for i in COMMUNITIES_X_INDICES]
        z_cols = [c for c in W.columns if c not in x_cols]
        return Dataset(name, W[x_cols], W[z_cols], Y, "gaussian", "identity", covariates=list(W.columns))

    raise ValueError(f"Unknown dataset: {name}")
