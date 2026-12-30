"""
Tests of the sandwich covariance, of its factor and of the delta-method constraint of the solver,
plus some input-handling checks. Small toy data only.

The parameters are ordered as (alpha, beta, intercept, gamma) everywhere: the smooth basis
coefficients, the single-index direction (GPLSIM only), the intercept and the coefficients of Z.
"""
import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro
from scipy.stats import norm

from counterfactus import compute_counterfactuals
from counterfactus.fit_GPLSIM import fit_gplsim_loglik
from counterfactus.covariance_GPLSIM import (
    compute_sandwich_covariance,
    extract_H_and_derivatives,
    get_link_derivatives,
    model_coefficients,
    _hessian_and_meat,
)

# name: (columns of X, columns of Z, model_type of the covariance module)
CASES = {
    "gplsim": (3, 2, "gplsim"),
    "sim": (3, 0, "gplsim"),      # single-index model, Z = None
    "gam": (1, 2, "gam"),
    "gam_no_z": (1, 0, "gam"),
    "glm": (0, 2, "glm"),
}


def _unit_range(A):
    """Min-max scale each column to exactly [0, 1], so the normalization of compute_counterfactuals is the identity."""
    return (A - A.min(axis=0)) / (A.max(axis=0) - A.min(axis=0))


def toy_data(n_x, n_z, link="logit", n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = _unit_range(rng.uniform(size=(n, n_x))) if n_x > 0 else None
    Z = _unit_range(rng.uniform(size=(n, n_z))) if n_z > 0 else None
    theta = np.full(n, -0.3)
    if X is not None:
        theta += 1.5 * np.sin(2.0 * X @ (np.ones(n_x) / np.sqrt(n_x)))
    if Z is not None:
        theta += Z @ np.linspace(1.0, -0.5, n_z)
    mu = norm.cdf(theta) if link == "probit" else 1.0 / (1.0 + np.exp(-theta))
    Y = rng.binomial(1, mu).astype(float)
    return X, Z, Y


def fit(case, link="logit", robustness=True):
    n_x, n_z, model_type = CASES[case]
    X, Z, Y = toy_data(n_x, n_z, link)
    out = fit_gplsim_loglik(X, Z, Y, "binomial", link, robustness=robustness)
    return X, Z, Y, model_type, out


def beta_for_covariance(model_type, beta):
    return np.array([1.0]) if model_type == "gam" else np.asarray(beta, dtype=float)


# ---------------------------------------------------------------------------
# Factor of the covariance matrix and layout of the parameters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", list(CASES))
def test_factor_reproduces_covariance(case):
    X, Z, Y, model_type, (beta, gamma, knots, coeffs, y_pred, L, H_analytic) = fit(case)
    n_z = 0 if Z is None else Z.shape[1]
    l_alpha = 0 if H_analytic is None else len(H_analytic["alpha"])
    l_beta = len(beta) if model_type == "gplsim" else 0
    n_params = l_alpha + l_beta + 1 + n_z

    # Same number of smooth coefficients as R's smooth basis s(...)
    _, _, alpha = model_coefficients(n_z)
    assert l_alpha == len(alpha)
    if H_analytic is not None:
        np.testing.assert_array_equal(H_analytic["alpha"], alpha)
        assert len(H_analytic["H"]) == l_alpha

    expected_cols = n_params - 1 if model_type == "gplsim" else n_params
    assert L.shape == (n_params, expected_cols)

    Sigma = compute_sandwich_covariance(model_type, X, Z, Y, beta_for_covariance(model_type, beta),
                                        gamma, "binomial", "logit")
    assert Sigma.shape == (n_params, n_params)
    np.testing.assert_allclose(L @ L.T, Sigma, rtol=1e-10, atol=1e-12 * np.abs(Sigma).max())

    if model_type == "gplsim":
        # ||beta|| = 1: the covariance is singular in the radial direction of beta, which must sit
        # right after the l_alpha smooth coefficients
        radial = np.zeros(n_params)
        radial[l_alpha:l_alpha + l_beta] = beta
        assert np.linalg.norm(Sigma @ radial) <= 1e-10 * np.linalg.norm(Sigma)
        assert np.linalg.matrix_rank(Sigma) == n_params - 1


@pytest.mark.parametrize("case", ["gplsim", "sim", "gam", "gam_no_z"])
def test_H_analytic_rebuilds_eta(case):
    """intercept + H(u)^T alpha, from the piecewise polynomials used by the solver, is the fitted eta(u)."""
    X, Z, Y, model_type, (beta, gamma, knots, coeffs, y_pred, L, H) = fit(case)
    u = np.linspace(knots[0], knots[-1], 301)
    piece = np.clip(np.searchsorted(knots, u, side="right") - 1, 0, len(knots) - 2)

    def evaluate(poly_pieces):
        return np.array([np.polyval(np.asarray(poly_pieces[i])[::-1], t) for i, t in zip(piece, u)])

    eta = evaluate(coeffs)
    rebuilt = H["intercept"] + sum(a * evaluate(H_j) for a, H_j in zip(H["alpha"], H["H"]))
    np.testing.assert_allclose(rebuilt, eta, atol=1e-6)


# ---------------------------------------------------------------------------
# Derivatives of the log-likelihood (probit included)
# ---------------------------------------------------------------------------

def _loglik(family, link, y, theta):
    if family == "gaussian":
        return y * theta - theta ** 2 / 2
    if family == "poisson":
        return y * theta - np.exp(theta)
    if link == "probit":   # y log(Phi(theta)) + (1 - y) log(1 - Phi(theta)), stable for large |theta|
        return y * norm.logcdf(theta) + (1 - y) * norm.logcdf(-theta)
    return y * theta - np.logaddexp(0.0, theta)


@pytest.mark.parametrize("family,link", [("gaussian", "identity"), ("poisson", "log"),
                                         ("binomial", "logit"), ("binomial", "probit")])
def test_link_derivatives(family, link):
    """(y - psi') phi' and -psi'' phi'^2 + (y - psi') phi'' are the 1st and 2nd derivatives of the log-likelihood in theta."""
    phi, dphi, d2phi, dpsi, d2psi = get_link_derivatives(family, link)
    theta = np.linspace(-2.0, 2.0, 9)
    h = 1e-4
    for y in ([0.0, 1.0] if family == "binomial" else [0.0, 2.0]):
        d1 = (y - dpsi(phi(theta))) * dphi(theta)
        d2 = -d2psi(phi(theta)) * dphi(theta) ** 2 + (y - dpsi(phi(theta))) * d2phi(theta)
        ll = lambda t: _loglik(family, link, y, t)
        np.testing.assert_allclose(d1, (ll(theta + h) - ll(theta - h)) / (2 * h), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(d2, (ll(theta + h) - 2 * ll(theta) + ll(theta - h)) / h ** 2, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_hessian_matches_finite_differences(link):
    """
    Hessian of the average penalized log-likelihood of a GPLSIM against finite differences of
    the log-likelihood itself, on the blocks involving beta (where theta is not linear in the
    parameters, so the term (y - psi') phi' d^2 theta appears).
    """
    X, Z, Y, model_type, (beta, gamma, *_) = fit("gplsim", link=link, robustness=False)
    n_z = Z.shape[1]
    hess, _, _, l_alpha = _hessian_and_meat("gplsim", X, Z, Y, beta, gamma, "binomial", link)
    intercept, _, alpha = model_coefficients(n_z)
    lam = float(ro.r("model_r$sp")[0])
    D = np.array(ro.r("model_r$smooth[[1]]$S[[1]]"), dtype=float)
    Z_ext = np.column_stack([np.ones(len(Y)), Z])
    params0 = np.concatenate([alpha, beta, [intercept], gamma])
    d = len(beta)
    cache = {}

    def f(params):
        a, b, g = params[:l_alpha], params[l_alpha:l_alpha + d], params[l_alpha + d:]
        key = tuple(np.round(b, 14))
        if key not in cache:
            cache[key] = extract_H_and_derivatives("gplsim", X, b, n_z)[0]
        theta = cache[key] @ a + Z_ext @ g
        return np.mean(_loglik("binomial", link, Y, theta)) - lam / (2 * len(Y)) * a @ D @ a

    h = 1e-4
    rows = range(l_alpha, l_alpha + d)          # beta
    cols = range(l_alpha + d)                   # alpha and beta
    for i in rows:
        for j in cols:
            e_i = np.zeros_like(params0); e_i[i] = h
            e_j = np.zeros_like(params0); e_j[j] = h
            fd = (f(params0 + e_i + e_j) - f(params0 + e_i - e_j)
                  - f(params0 - e_i + e_j) + f(params0 - e_i - e_j)) / (4 * h ** 2)
            assert abs(hess[i, j] - fd) <= 1e-4 * np.abs(hess).max(), (i, j, hess[i, j], fd)


# ---------------------------------------------------------------------------
# Delta method in the solver: y_sqrt = sqrt(V^T Sigma V), with V computed here from R
# ---------------------------------------------------------------------------

def _newdata(case, u_name, n, z=None):
    """R newdata for the fitted model_r, with the index/smooth variable u_name and Z = z (or 0)."""
    n_x, n_z, _ = CASES[case]
    if z is None:
        z_mat = f"matrix(0, {n}, {max(1, n_z)})"
    else:
        ro.globalenv["._z_test"] = ro.FloatVector(np.asarray(z, dtype=float))
        z_mat = f"matrix(._z_test, {n}, {n_z})"
    if case in ("gplsim", "sim"):
        return f"list(a={u_name}, z={z_mat})"
    if n_z > 0:
        return f"list(x_sm_r={u_name}, X_lin={z_mat})"
    return f"list(x_sm_r={u_name})"


def _gradient_of_linear_predictor(case, beta, x, z):
    """V = (H(u), eta'(u) x, 1, z) at the counterfactual, from R's prediction matrix (no piecewise fit)."""
    n_x, n_z, model_type = CASES[case]
    z = np.zeros(0) if z is None else np.asarray(z, dtype=float)
    if n_x == 0:
        return np.concatenate([[1.0], z])
    x = np.asarray(x, dtype=float)
    u = float(x @ beta) if model_type == "gplsim" else float(x[0])
    h = 1e-6
    ro.globalenv["._u_test"] = ro.FloatVector([u, u + h, u - h])
    ro.r(f"._lp_test <- predict(model_r, newdata={_newdata(case, '._u_test', 3)}, type='lpmatrix')")
    lp = np.array(ro.r("._lp_test"), dtype=float)
    names = [str(c) for c in ro.r("colnames(._lp_test)")]
    smooth = [k for k, c in enumerate(names) if c.startswith("s(")]
    H = lp[0, smooth]
    eta = np.array(ro.r(f"predict(model_r, newdata={_newdata(case, '._u_test', 3)}, type='link')"), dtype=float)
    eta_prime = (eta[1] - eta[2]) / (2 * h)
    v_beta = eta_prime * x if model_type == "gplsim" else np.zeros(0)
    return np.concatenate([H, v_beta, [1.0], z])


def _linear_predictor(case, beta, x, z):
    n_x, n_z, model_type = CASES[case]
    if n_x == 0:
        ro.globalenv["._z_test"] = ro.FloatVector(np.asarray(z, dtype=float))
        return float(np.array(ro.r(f"predict(model_r, newdata=list(X_lin=matrix(._z_test, 1, {n_z})), type='link')"))[0])
    u = float(np.asarray(x) @ beta) if model_type == "gplsim" else float(x[0])
    ro.globalenv["._u_test"] = ro.FloatVector([u])
    return float(np.array(ro.r(f"predict(model_r, newdata={_newdata(case, '._u_test', 1, z)}, type='link')"))[0])


@pytest.mark.parametrize("case,degree", [("gplsim", None), ("sim", None), ("gam", None), ("glm", None),
                                         ("gplsim", 2), ("gplsim", 4)])
def test_delta_method_in_solver(case, degree):
    n_x, n_z, model_type = CASES[case]
    X, Z, Y = toy_data(n_x, n_z)
    beta, gamma, knots, coeffs, y_pred = fit_gplsim_loglik(X, Z, Y, "binomial", "logit", spline_degree=degree)
    query = int(np.argmin(y_pred))
    # Low threshold: in the toy SIM the fitted linear predictor only ranges in about [0.64, 1.06],
    # and the largest robust one, theta - 1.645 s, is about 0.85 (between the 20th and 30th
    # percentiles of the fitted values), so higher thresholds make the robust CE infeasible.
    threshold = float(np.percentile(y_pred, 10))

    res = compute_counterfactuals(
        X=None if X is None else pd.DataFrame(X, columns=[f"x{j}" for j in range(n_x)]),
        Z=None if Z is None else pd.DataFrame(Z, columns=[f"z{j}" for j in range(n_z)]),
        Y=Y, family="binomial", link="logit",
        x0s=None if X is None else X[[query]], z0s=None if Z is None else Z[[query]],
        prediction_threshold=threshold, confidence_level=0.95, objective="distance", spline_degree=degree,
        gurobi_params={"TimeLimit": 120, "FeasibilityTol": 1e-9}, plot_figures=False, output_csv="")
    row = res.iloc[0]
    assert row["status"] == 2

    x_cf = None if X is None else np.array([row[f"x_cf_x{j}"] for j in range(n_x)], dtype=float)
    z_cf = None if Z is None else np.array([row[f"z_cf_z{j}"] for j in range(n_z)], dtype=float)

    # Refit (same data, same model) so that model_r is this model, and compute Sigma
    beta2, gamma2, *_ = fit_gplsim_loglik(X, Z, Y, "binomial", "logit", spline_degree=degree)
    np.testing.assert_allclose(beta2, row["beta"])
    Sigma = compute_sandwich_covariance(model_type, X, Z, Y, beta_for_covariance(model_type, beta2),
                                        gamma2, "binomial", "logit")
    V = _gradient_of_linear_predictor(case, np.asarray(beta2), x_cf, z_cf)
    assert V.shape == (Sigma.shape[0],)
    s_hat = np.sqrt(V @ Sigma @ V)

    theta = _linear_predictor(case, np.asarray(beta2), x_cf, z_cf)
    assert abs(row["theta"] - theta) <= 1e-4
    np.testing.assert_allclose(row["y_sqrt"], s_hat, rtol=1e-3)
    # The MIP variable satisfies y_sqrt >= ||L^T V||, with equality when the robust constraint binds
    assert row["y_sqrt_model"] >= row["y_sqrt"] * (1 - 1e-4)
    np.testing.assert_allclose(row["y_sqrt_model"], row["y_sqrt"], rtol=1e-3)
    tau = np.log(threshold / (1 - threshold))
    assert row["theta"] - norm.ppf(0.95) * row["y_sqrt"] >= tau - 1e-5


# ---------------------------------------------------------------------------
# Queries and constraints on the original scale of the data
# ---------------------------------------------------------------------------

def _glm_data(seed=1, n=200):
    rng = np.random.default_rng(seed)
    Z = pd.DataFrame({"z0": rng.uniform(5, 15, n), "z1": rng.uniform(-3, 3, n)})
    theta = -4 + 0.4 * Z["z0"] + 0.3 * Z["z1"]
    Y = rng.binomial(1, 1 / (1 + np.exp(-theta))).astype(float)
    return Z, Y


def test_queries_without_X_are_used():
    """With X = None, the given z0s are the queries, and id_x0 comes from their index."""
    Z, Y = _glm_data()
    z0s = Z.iloc[[7, 3]]
    res = compute_counterfactuals(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=z0s,
                                  prediction_threshold=0.9, plot_figures=False, output_csv="")
    assert list(res["id_x0"]) == [7, 3]
    np.testing.assert_allclose(res[["z0_z0", "z0_z1"]].to_numpy(), z0s.to_numpy())


def test_default_queries_on_original_scale():
    Z, Y = _glm_data()
    res = compute_counterfactuals(X=None, Z=Z, Y=Y, family="binomial", link="logit",
                                  prediction_threshold=0.9, plot_figures=False, output_csv="")
    for _, row in res.iterrows():
        np.testing.assert_allclose([row["z0_z0"], row["z0_z1"]], Z.loc[row["id_x0"]].to_numpy())


def test_linear_constraints_on_original_scale():
    """A_z z <= b is imposed on the original scale of z (z0 ranges in [5, 15])."""
    Z, Y = _glm_data()
    z0s = Z.iloc[[0]].copy()
    z0s.iloc[0] = [6.0, -3.0]
    kwargs = dict(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=z0s,
                  prediction_threshold=0.5, plot_figures=False, output_csv="")
    free = compute_counterfactuals(**kwargs).iloc[0]
    assert free["status"] == 2
    rhs = (6.0 + free["z_cf_z0"]) / 2      # active: the unconstrained CE goes beyond it
    constrained = compute_counterfactuals(**kwargs, A_z=[[1.0, 0.0]], b=[rhs]).iloc[0]
    assert constrained["status"] == 2
    assert constrained["z_cf_z0"] <= rhs + 1e-4 * rhs      # Gurobi feasibility tolerance


def test_one_hot_groups_matched_by_prefix():
    """A categorical column whose name ends another one's ('age' and 'page') keeps its own group."""
    rng = np.random.default_rng(2)
    n = 200
    Z = pd.DataFrame({"age": rng.choice(["a", "b", "c"], n), "page": rng.choice(["a", "b", "c"], n)})
    Y = rng.binomial(1, 0.5, n).astype(float)
    z0s = pd.DataFrame({"age": ["b"], "page": ["b"]})
    res = compute_counterfactuals(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=z0s,
                                  objective="prediction", immutable_z=["age", "page"],
                                  plot_figures=False, output_csv="")
    assert res.iloc[0]["status"] == 2


def test_default_link():
    Z, Y = _glm_data()
    kwargs = dict(X=None, Z=Z, Y=Y, family="binomial", z0s=Z.iloc[[0, 1]], prediction_threshold=0.8,
                  plot_figures=False, output_csv="")
    with_none = compute_counterfactuals(link=None, **kwargs)
    with_logit = compute_counterfactuals(link="logit", **kwargs)
    pd.testing.assert_frame_equal(with_none, with_logit)


def test_robust_prediction_at_one_half_is_prediction():
    Z, Y = _glm_data()
    kwargs = dict(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=Z.iloc[[0]],
                  distance_threshold=0.5, plot_figures=False, output_csv="")
    robust = compute_counterfactuals(objective="robust_prediction", confidence_level=0.5, prediction_threshold=0.01, **kwargs).iloc[0]
    plain = compute_counterfactuals(objective="prediction", **kwargs).iloc[0]
    assert robust["status"] == plain["status"] == 2
    np.testing.assert_allclose(robust["theta"], plain["theta"], rtol=1e-6)


def test_reported_cost_and_l0_are_those_of_the_counterfactual():
    Z, Y = _glm_data()
    res = compute_counterfactuals(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=Z.iloc[[0, 5, 9]],
                                  prediction_threshold=0.8, plot_figures=False, output_csv="")
    rng = (Z.max() - Z.min()).to_numpy()
    for _, row in res.iterrows():
        assert row["status"] == 2
        delta = np.array([row["z_cf_z0"] - row["z0_z0"], row["z_cf_z1"] - row["z0_z1"]])
        # 'default' distance with the default weights 1 / range^2
        np.testing.assert_allclose(row["cost"], np.sqrt(np.sum((delta / rng) ** 2)), rtol=1e-9)
        assert row["l0"] == np.sum(~np.isclose(delta, 0.0, rtol=0, atol=1e-6))
        assert row["l0_model"] >= row["l0"] - 1e-9
        assert row["cost_model"] >= row["cost"] * (1 - 1e-4)      # up to Gurobi's tolerances


@pytest.mark.parametrize("distance", ["l1", "l2"])
def test_change_of_category_costs_one_weight(distance):
    """Changing category costs one weight in l1 and l2, also between two non-reference categories."""
    rng = np.random.default_rng(3)
    n = 400
    cat = rng.choice(["a", "b", "c"], n)
    w = rng.uniform(size=n)
    theta = -1 + pd.Series(cat).map({"a": 0.0, "b": -1.0, "c": 2.5}).to_numpy() + 0.5 * w
    Y = rng.binomial(1, 1 / (1 + np.exp(-theta))).astype(float)
    Z = pd.DataFrame({"cat": cat, "w": w})
    res = compute_counterfactuals(X=None, Z=Z, Y=Y, family="binomial", link="logit",
                                  z0s=pd.DataFrame({"cat": ["b"], "w": [0.5]}), immutable_z=["w"],
                                  prediction_threshold=0.65, distance=distance,
                                  plot_figures=False, output_csv="").iloc[0]
    assert res["status"] == 2
    assert res["z_cf_cat__cat_c"] == 1.0          # from b to c, both non-reference (a is the reference)
    np.testing.assert_allclose(res["cost"], 1.0, rtol=1e-6)
    np.testing.assert_allclose(res["cost_model"], 1.0, rtol=1e-6)


def test_integer_column_labels():
    """Keys of immutable/weights/bounds work with integer column labels (as positions)."""
    Z, Y = _glm_data()
    Z.columns = [0, 1]
    kwargs = dict(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=pd.DataFrame({0: [8.0], 1: [-3.0]}),
                  prediction_threshold=0.4, plot_figures=False, output_csv="")
    free = compute_counterfactuals(**kwargs).iloc[0]
    assert free["z_cf_0"] != pytest.approx(free["z0_0"])      # so that immutability matters
    fixed = compute_counterfactuals(immutable_z={0: True}, **kwargs).iloc[0]
    assert fixed["status"] == 2
    assert fixed["z_cf_0"] == pytest.approx(fixed["z0_0"])


def test_queries_are_checked():
    rng = np.random.default_rng(4)
    n = 150
    Z = pd.DataFrame({"cat": rng.choice(["a", "b", "c"], n), "w": rng.uniform(size=n)})
    Y = rng.binomial(1, 0.5, n).astype(float)
    kwargs = dict(X=None, Z=Z, Y=Y, family="binomial", link="logit", objective="prediction",
                  plot_figures=False, output_csv="")
    with pytest.raises(ValueError, match="not in the data"):
        compute_counterfactuals(z0s=pd.DataFrame({"cat": ["a"], "ww": [0.5]}), **kwargs)
    with pytest.raises(ValueError, match="lack"):
        compute_counterfactuals(z0s=pd.DataFrame({"cat": ["a"]}), **kwargs)
    with pytest.raises(ValueError, match="Categories"):
        compute_counterfactuals(z0s=pd.DataFrame({"cat": ["d"], "w": [0.5]}), **kwargs)


def test_default_bounds_contain_the_query():
    """A query outside the range of the data, with an immutable variable, is feasible."""
    Z, Y = _glm_data()
    z0s = pd.DataFrame({"z0": [20.0], "z1": [0.0]})      # z0 ranges in [5, 15] in the data
    res = compute_counterfactuals(X=None, Z=Z, Y=Y, family="binomial", link="logit", z0s=z0s,
                                  immutable_z=["z0"], prediction_threshold=0.5,
                                  plot_figures=False, output_csv="").iloc[0]
    assert res["status"] == 2
    assert res["z_cf_z0"] == pytest.approx(20.0)


def test_var_types_are_checked():
    rng = np.random.default_rng(5)
    n = 150
    Z = pd.DataFrame({"cat": rng.choice(["a", "b", "c"], n), "w": rng.uniform(size=n)})
    Y = rng.binomial(1, 0.5, n).astype(float)
    kwargs = dict(X=None, Z=Z, Y=Y, family="binomial", link="logit", objective="prediction",
                  plot_figures=False, output_csv="")
    with pytest.raises(ValueError, match="one entry per column"):
        compute_counterfactuals(var_types_Z=["binary", "continuous"], **kwargs)      # 3 columns after one-hot
    with pytest.raises(ValueError, match="must be 'binary'"):
        compute_counterfactuals(var_types_Z=["binary", "continuous", "continuous"], **kwargs)


def test_one_dimensional_data_is_one_column():
    """Z given as a vector (Series or 1-D array) of n observations is a single column."""
    Z, Y = _glm_data()
    kwargs = dict(Y=Y, family="binomial", link="logit", prediction_threshold=0.6, output_csv="")
    z0s = Z[["z0"]].iloc[[3]]
    ref = compute_counterfactuals(Z=Z[["z0"]], z0s=z0s, **kwargs).iloc[0]
    for z in (Z["z0"], Z["z0"].to_numpy()):
        row = compute_counterfactuals(Z=z, z0s=z0s.to_numpy(), **kwargs).iloc[0]
        assert row["status"] == 2
        assert row["z_cf_z0"] == pytest.approx(ref["z_cf_z0"], rel=1e-6)


def test_linear_constraints_must_match_b_and_the_columns():
    Z, Y = _glm_data()
    kwargs = dict(Z=Z, Y=Y, family="binomial", link="logit", z0s=Z.iloc[[7]], prediction_threshold=0.8, output_csv="")
    with pytest.raises(ValueError, match="rows of A_x"):
        compute_counterfactuals(A_z=[[0.0, 1.0]], b=[3.0, 12.0], **kwargs)
    with pytest.raises(ValueError, match="Rows of A_x"):
        compute_counterfactuals(A_z=[[1.0], [1.0]], b=[3.0, 12.0], **kwargs)


def test_confidence_level_objective_requires_the_threshold():
    """With objective 'confidence_level', the prediction itself must reach the threshold (s >= 0)."""
    Z, Y = _glm_data()
    kwargs = dict(Z=Z, Y=Y, family="binomial", link="logit", z0s=Z.iloc[[7]], objective="confidence_level", output_csv="")
    reachable = compute_counterfactuals(prediction_threshold=0.6, distance_threshold=0.5, **kwargs).iloc[0]
    assert reachable["status"] == 2
    assert reachable["y"] >= 0.6 - 1e-6
    unreachable = compute_counterfactuals(prediction_threshold=0.99, distance_threshold=0.05, **kwargs).iloc[0]
    assert unreachable["status"] in (3, 4)


def test_plot_figures_off_by_default():
    import inspect
    assert inspect.signature(compute_counterfactuals).parameters["plot_figures"].default is False
