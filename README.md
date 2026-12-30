# CounterfactUS: Optimal and Robust Counterfactual Explanations for GPLSIMs

**CounterfactUS** is a Python library designed to generate optimal and robust counterfactual explanations for Generalized Partially Linear Single-Index Models (GPLSIMs). It formulates the counterfactual generation as a Mixed-Integer Programming (MIP) problem, allowing for exact counterfactuals.

## Key Features

*   **Model Support:** Designed for Generalized Partially Linear Single-Index Models (GPLSIMs), including special subcases like Single-Index Models (SIMs) and Generalized Linear Models (GLMs). (Uses R's `mgcv` and `gplsim` internally).
*   **Optimal Explanations:** Uses Gurobi as an optimization backend to find counterfactuals that minimize distance exactly, rather than relying on heuristics.
*   **Statistical Robustness:** Provides ground-truth model guarantees by enforcing prediction thresholds within a user-defined *confidence level*.
*   **Highly Customizable Constraints:**
    *   **Distance Metrics:** Supports L1, L2, Gower and other distance metrics.
    *   **Asymmetric Feature Weights:** Assign different weights to increasing or decreasing specific features.
    *   **Sparsity (L0):** Limit the maximum number of features that can be modified.
    *   **Immutability and Bounds:** Prevent specific features (e.g., *Age*, *Race*) from changing or restrict their allowable ranges.
    *   **Linear Constraints:** Define linear relationships (e.g., $X_1 + X_2 \le b$).
*   **Automated Preprocessing:** Automatically infers feature types (binary, categorical, continuous), normalizes data, and handles one-hot encoding internally.

## Installation

This package requires Python 3.9+ and an active Gurobi license (or academic license, https://www.gurobi.com/academics) to solve the MIP problems. 

Additionally, it requires an R installation. You must manually install the required R packages by opening your R console and running:
```R
install.packages(c("mgcv", "gplsim"))
```

You can install the package directly via pip:

```bash
pip install CounterfactUS
```

*Note: Ensure that your system's R environment is accessible to Python via `rpy2`.*

## Quick Start

Generating counterfactuals is done by calling the `compute_counterfactuals` function. 

```python
import pandas as pd
from counterfactus import compute_counterfactuals

# 1. Load your dataset
X_train = pd.DataFrame(...) # Non-parametric features
Z_train = pd.DataFrame(...) # Linear features
Y_train = pd.Series(...)    # Target variable

# 2. Define the query instances you want to explain
x_queries = pd.DataFrame(...)
z_queries = pd.DataFrame(...)

# 3. Generate counterfactuals
results_df = compute_counterfactuals(
    X=X_train, 
    Z=Z_train, 
    Y=Y_train,
    family="binomial", 
    link="logit",
    prediction_threshold=0.5,       # Target prediction threshold
    x0s=x_queries,
    z0s=z_queries,
    distance="l1",                  # Distance metric to minimize
    max_l0=2,                       # Allow a maximum of 2 feature changes
    confidence_level=0.95,          # Ensure 95% statistical confidence in the recourse
    immutable_z=["Race", "Age"],    # Prevent certain features from changing
    gurobi_verbose=False
)

# 4. View results
print(results_df)
# The results are also saved in a CSV file in the current working directory.
```

## Advanced Usage

`compute_counterfactuals` handles complex parameter grids natively. You can pass lists to parameters like `prediction_threshold`, `max_l0`, or `confidence_level` to explore the Pareto frontier of counterfactuals. 

By default, the library computes the Cartesian product of all list parameters. You can change this behavior to iterate through the lists concurrently by setting `use_zip_iteration=True`.

```python
# Explore trade-offs between sparsity and target threshold
results = compute_counterfactuals(
    # ... data ...
    prediction_threshold=[0.5, 0.6, 0.7, 0.8],
    max_l0=[1, 2, 3], 
    confidence_level=[0.5, 0.90, 0.95],
)
# or
# Automatically generate trade-off plots
results = compute_counterfactuals(
    # ... data ...
    plot_figures=True
)
```

If `prediction_threshold` is not given but the problem needs one, the median of the fitted values on the training data is used (with `plot_figures=True`, their 50th, 60th, 70th, 80th and 90th percentiles).

### Range of the Single Index

The parameter `index_extrapolation` sets how far the single index $u = x^\top \beta$ of the counterfactual may go outside the values seen in the training data:

*   `"none"` (default): $u$ stays between the knots enclosing the index values of the training data.
*   `"knots"`: $u$ may go up to the outermost knots of the spline basis.
*   `"unbounded"`: $u$ has no bounds.

Outside the range of the training data, the nonparametric curve is continued linearly, as in the predictions of `mgcv`.

### Numerical Tolerances

The optimization problems are solved with Gurobi's default tolerances, which may let a counterfactual miss the prediction threshold by a small amount. If you need the threshold to be met more precisely, you can tighten them through `gurobi_params`, at the cost of longer solving times:

```python
results = compute_counterfactuals(
    # ... data ...
    gurobi_params={"FeasibilityTol": 1e-9, "IntFeasTol": 1e-9},
)
```

## Output

`compute_counterfactuals` returns a DataFrame with one row per query and parameter combination. Its main columns are:

*   **Queries and counterfactuals:** `x0_<feature>`, `z0_<feature>` (query) and `x_cf_<feature>`, `z_cf_<feature>` (counterfactual), on the original scale of the data.
*   **Predictions:** `y0` (prediction at the query), `y` (prediction at the counterfactual) and `theta` (linear predictor at the counterfactual).
*   **Robustness:** `y_sqrt` (estimated standard error of `theta`), `robust_prediction` (lower confidence bound of the prediction at the given `confidence_level`) and `confidence` (estimated probability that the counterfactual satisfies the prediction threshold in the true model). They are computed when some robust counterfactual is requested (`confidence_level` above 0.5, or the `robust_prediction` and `confidence_level` objectives); otherwise `y_sqrt` and `confidence` are `NaN` and `robust_prediction` equals `y`. `confidence` also requires a prediction threshold.
*   **Optimization:** `status` (Gurobi status code), `mipgap`, `cost` (distance to the query) and `l0` (number of changed features).
*   **Fitted model:** `beta`, `gamma`, `knots` and `coefficients`.

The reported values are computed from the counterfactual itself. The values of the corresponding variables of the optimization problem are given in `cost_model`, `l0_model`, `theta_model` and `y_sqrt_model`, so that any difference due to the solver tolerances can be seen.

## License

MIT License
