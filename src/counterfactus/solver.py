"""
solver.py
---------
Mixed-Integer Programming (MIP) solver for finding optimal counterfactual explanations.
It uses Gurobi to solve the optimization problem based on the trained predictive model
parameters (beta, gamma, knots, coeffs) and the selected distance metric.
It also enforces user-defined constraints like immutable features and boundaries,
and supports statistical guarantees via delta-method approximations.
"""

from __future__ import annotations

import numpy as np
import gurobipy as gp
from gurobipy import GRB
from dataclasses import dataclass
from typing import Dict, List, Optional
import rpy2.robjects as ro
from scipy.stats import norm
from math import comb


def _index_pieces(knots, coeffs, H_analytic, index_range, unbounded):
    """Pieces of eta and of the basis functions on [v_0, v_{K+1}] = index_range and, if unbounded,
    two half-lines on which they are continued linearly from v_0 and v_{K+1}."""
    v_lo, v_hi = index_range
    inner = [i for i in range(len(coeffs)) if knots[i] >= v_lo and knots[i + 1] <= v_hi]

    def tangent(c, v):
        value = sum(ck * v ** k for k, ck in enumerate(c))
        slope = sum(k * ck * v ** (k - 1) for k, ck in enumerate(c) if k > 0)
        return [value - slope * v, slope]

    def restrict(pieces):
        out = [pieces[i] for i in inner]
        if unbounded:
            out = [tangent(pieces[inner[0]], v_lo)] + out + [tangent(pieces[inner[-1]], v_hi)]
        return out

    new_knots = [knots[i] for i in inner] + [knots[inner[-1] + 1]]
    if unbounded:
        new_knots = [-np.inf] + new_knots + [np.inf]
    if H_analytic is not None:
        H_analytic = dict(H_analytic, H=[restrict(pieces) for pieces in H_analytic['H']])
    return new_knots, restrict(coeffs), H_analytic


def _poly_range(c, a, b):
    """Bounds of the polynomial sum_k c[k] t^k for t in [a, b]. On a bounded interval they are the
    extreme Bernstein coefficients, which enclose the polynomial there; on a half-line the polynomial
    must be linear. Widened by 1e-6 (relative) for rounding."""
    c = np.trim_zeros(np.asarray(c, dtype=float), 'b')
    if len(c) == 0:
        c = np.zeros(1)
    if len(c) == 1:
        lo = hi = c[0]
    elif np.isfinite(a) and np.isfinite(b):
        n = len(c) - 1
        # coefficients in s, with t = a + (b - a) s, s in [0, 1]
        q = [sum(c[j] * comb(j, k) * a ** (j - k) for j in range(k, n + 1)) * (b - a) ** k for k in range(n + 1)]
        bern = [sum(comb(j, k) / comb(n, k) * q[k] for k in range(j + 1)) for j in range(n + 1)]
        lo, hi = min(bern), max(bern)
    elif len(c) == 2 and (np.isfinite(a) or np.isfinite(b)):
        end = a if np.isfinite(a) else b
        value = c[0] + c[1] * end
        lo, hi = (value, np.inf) if (c[1] > 0) == np.isfinite(a) else (-np.inf, value)
    else:
        return -np.inf, np.inf
    tol = 1e-6 * (1 + max(abs(v) for v in (lo, hi) if np.isfinite(v)))
    return lo - tol, hi + tol


def _pieces_range(pieces, knots):
    """Bounds of a piecewise polynomial, each piece on its own interval [knots[i], knots[i+1]]."""
    ranges = [_poly_range(c, knots[i], knots[i + 1]) for i, c in enumerate(pieces)]
    return max(min(r[0] for r in ranges), -GRB.INFINITY), min(max(r[1] for r in ranges), GRB.INFINITY)


def GPLSIM_CE(beta, gamma, knots, coeffs, init_x, init_z, x0, z0, family, link, prediction_threshold, distance_threshold, distance_metric, max_l0, immutable_x, immutable_z, X_mins, X_maxs, Z_mins, Z_maxs, col_names_X, col_names_Z, var_types_X, var_types_Z, dropped_cats_X, dropped_cats_Z, objective, weights_x, bounds_x, weights_z, bounds_z, A_x, A_z, b, confidence_level, cov_factor, H_analytic, gurobi_verbose, gurobi_params, gurobi_log, index_extrapolation="none", index_range=None, **kwargs):
    """
    Core function to solve the counterfactual optimization problem using Gurobi.
    
    Arguments:
    beta           : list[float] or np.ndarray (Coefficients for X variables)
    gamma          : list[float] or np.ndarray (Coefficients for Z variables)
    knots          : list[float] (Spline knot boundaries)
    coeffs         : list[list[float]] (Polynomial coefficients for each piecewise spline segment)
    init_x         : list[float] (Warm start values for X)
    init_z         : list[float] (Warm start values for Z)
    x0             : list[float] (Original instance unnormalized X values)
    z0             : list[float] (Original instance unnormalized Z values)
    family         : str (R family name, e.g., "binomial")
    link           : str or None (R link name, e.g., "logit")
    prediction_threshold : float (Target prediction threshold)
    distance_threshold : float (Max allowable distance, or None)
    distance_metric: str ('default', 'gower', 'l1', 'l2', 'l0+l1')
    max_l0         : int or None (Maximum number of feature changes allowed)
    immutable_x    : list[bool] (Flags for which X features cannot be changed)
    immutable_z    : list[bool] (Flags for which Z features cannot be changed)
    X_mins         : list[float] (Minimum values of X for normalization)
    X_maxs         : list[float] (Maximum values of X for normalization)
    Z_mins         : list[float] (Minimum values of Z for normalization)
    Z_maxs         : list[float] (Maximum values of Z for normalization)
    col_names_X    : list[str] (Names of the X columns)
    col_names_Z    : list[str] (Names of the Z columns)
    var_types_X    : list[str] (Types: "binary", "integer", or "continuous")
    var_types_Z    : list[str] (Types: "binary", "integer", or "continuous")
    dropped_cats_X : list[str] (Names of the dropped one-hot categories for X)
    dropped_cats_Z : list[str] (Names of the dropped one-hot categories for Z)
    objective      : str ('prediction', 'robust_prediction', 'distance', 'l0', 'confidence_level')
    weights_x      : list[tuple[float, float]] (Negative and positive directional weights for X features)
    bounds_x       : list[tuple[float, float]] or list[None] (Custom lower/upper bounds for X)
    weights_z      : list[tuple[float, float]] (Negative and positive directional weights for Z features)
    bounds_z       : list[tuple[float, float]] or list[None] (Custom lower/upper bounds for Z)
    A_x            : list[list[float]] or None (Coefficients matrix for linear constraints on X, original scale)
    A_z            : list[list[float]] or None (Coefficients matrix for linear constraints on Z, original scale)
    b              : list[float] or None (RHS boundaries for linear constraints)
    confidence_level : float (Confidence level 1-alpha for robust constraints or objectives)
    cov_factor     : np.ndarray (Factor L of the sandwich covariance matrix of (alpha, beta, intercept, gamma), L L^T = Sigma)
    H_analytic     : dict (Analytical evaluations of the H function and its derivatives)
    gurobi_verbose : bool (Toggle for solver output)
    gurobi_params  : dict[str, any] or None (Additional parameters to pass to model.setParam)
    gurobi_log     : bool (Whether to write Gurobi logs to a file)
    index_extrapolation : str ('none': u in index_range; 'knots': u between the outermost knots;
                     'unbounded': u free, with eta continued linearly outside index_range)
    index_range    : tuple (v_0, v_{K+1}), the knots enclosing the index values of the training data
    
    Returns a dict with the Gurobi status and MIP gap, the counterfactual (x, z; None if no solution
    was found), and the values recomputed from it: cost (distance), prediction, l0 (number of changed
    features, a one-hot group counting once), theta, s_hat (delta-method standard error of theta;
    NaN if the covariance was not estimated), robust_theta, robust_prediction and confidence. The values of the
    corresponding MIP variables, which may have slack, are cost_model, l0_model, theta_model and
    y_sqrt_model.
    """
    if "inmutable_x" in kwargs:
        immutable_x = kwargs.pop("inmutable_x")
    if "inmutable_z" in kwargs:
        immutable_z = kwargs.pop("inmutable_z")

    n_x = len(beta)
    n_z = len(gamma)
    n=n_x+n_z

    if link is None:
        ro.r(f"._fam <- {family}()")
    else:
        ro.r(f"._fam <- {family}(link='{link}')")
    ref       = float(np.array(ro.r("._fam$linkinv(1)"))[0])
    ref2      = float(np.array(ro.r("._fam$linkinv(2)"))[0])
    increasing = ref2 > ref
    
    if prediction_threshold is not None:
        tau = float(np.array(ro.r(f"._fam$linkfun({prediction_threshold})"))[0])
    else:
        tau = None
        

    model = gp.Model('CE_GPLSIM')
    model.setParam("OutputFlag", 1 if gurobi_verbose else 0)
    model.setParam("NonConvex", 2)
    if gurobi_log:
        model.setParam("LogFile", "gurobi.log")
    for k, v in (gurobi_params or {}).items():
        model.setParam(k, v)

    gower_indices_x = []
    l2_indices_x = []

    x = []
    x_unnorm = []
    for j, col in enumerate(col_names_X):
        vt = var_types_X[j]
        if vt == "binary":
            xi=model.addVar(vtype=GRB.BINARY, name=f"x_{j}_{col}")
            yi=xi
            x.append(xi)
            x_unnorm.append(yi)
            if "__cat_" not in col:
                gower_indices_x.append(j)
        elif vt == "integer":
            yi = model.addVar(vtype=GRB.INTEGER, lb=-GRB.INFINITY, name=f"yx_{j}_{col}")
            xi = model.addVar(lb=-GRB.INFINITY, name=f"x_{j}_{col}")
            x.append(xi)
            x_unnorm.append(yi)
            model.addConstr(xi == (yi - X_mins[j]) / (X_maxs[j] - X_mins[j]))
            l2_indices_x.append(j)
        else:
            yi = model.addVar(lb=-GRB.INFINITY, name=f"yx_{j}_{col}")
            xi = model.addVar(lb=-GRB.INFINITY, name=f"x_{j}_{col}")
            x.append(xi)
            x_unnorm.append(yi)
            model.addConstr(xi == (yi - X_mins[j]) / (X_maxs[j] - X_mins[j]))
            l2_indices_x.append(j)
        if immutable_x[j]:
            model.addConstr(yi == x0[j])
        if bounds_x[j][0] is not None:
            model.addConstr(yi >= bounds_x[j][0])
        if bounds_x[j][1] is not None:
            model.addConstr(yi <= bounds_x[j][1])

    categorical_groups_x = {}
    categorical_groups_x0 = {}
    for j, cat in enumerate(dropped_cats_X):
        parts = cat.split("__cat_")
        if len(parts) == 2:
            prefix = parts[0]
            suffix = parts[1]
            if prefix not in categorical_groups_x:
                categorical_groups_x[prefix] = []
            if prefix not in categorical_groups_x0:
                categorical_groups_x0[prefix] = []
            for i, col in enumerate(col_names_X):
                if col.startswith(prefix + "__cat_"):
                    categorical_groups_x[prefix].append(x[i])
                    categorical_groups_x0[prefix].append(x0[i])
            x_drop = model.addVar(vtype=GRB.BINARY, name=f"xcat_{n_x+j}_{cat}")
            categorical_groups_x[prefix].append(x_drop)
            categorical_groups_x0[prefix].append(1 - np.sum(categorical_groups_x0[prefix]))
            model.addConstr(gp.quicksum(categorical_groups_x[prefix]) == 1)

    gower_indices_z = []
    l2_indices_z = []

    z = []
    z_unnorm = []
    for j, col in enumerate(col_names_Z):
        vt = var_types_Z[j]
        if vt == "binary":
            zi=model.addVar(vtype=GRB.BINARY, name=f"z_{j}_{col}")
            yi=zi
            z.append(zi)
            z_unnorm.append(yi)
            if "__cat_" not in col:
                gower_indices_z.append(j)
        elif vt == "integer":
            yi = model.addVar(vtype=GRB.INTEGER, lb=-GRB.INFINITY, name=f"yz_{j}_{col}")
            zi = model.addVar(lb=-GRB.INFINITY, name=f"z_{j}_{col}")
            z.append(zi)
            z_unnorm.append(yi)
            model.addConstr(zi == (yi - Z_mins[j]) / (Z_maxs[j] - Z_mins[j]))
            l2_indices_z.append(j)
        else:
            yi = model.addVar(lb=-GRB.INFINITY, name=f"yz_{j}_{col}")
            zi = model.addVar(lb=-GRB.INFINITY, name=f"z_{j}_{col}")
            z.append(zi)
            z_unnorm.append(yi)
            model.addConstr(zi == (yi - Z_mins[j]) / (Z_maxs[j] - Z_mins[j]))
            l2_indices_z.append(j)
        if immutable_z[j]:
            model.addConstr(yi == z0[j])
        if bounds_z[j][0] is not None:
            model.addConstr(yi >= bounds_z[j][0])
        if bounds_z[j][1] is not None:
            model.addConstr(yi <= bounds_z[j][1])

    categorical_groups_z = {}
    categorical_groups_z0 = {}
    for j, cat in enumerate(dropped_cats_Z):
        parts = cat.split("__cat_")
        if len(parts) == 2:
            prefix = parts[0]
            suffix = parts[1]
            if prefix not in categorical_groups_z:
                categorical_groups_z[prefix] = []
            if prefix not in categorical_groups_z0:
                categorical_groups_z0[prefix] = []
            for i, col in enumerate(col_names_Z):
                if col.startswith(prefix + "__cat_"):
                    categorical_groups_z[prefix].append(z[i])
                    categorical_groups_z0[prefix].append(z0[i])
            z_drop = model.addVar(vtype=GRB.BINARY, name=f"zcat_{n_z+j}_{cat}")
            categorical_groups_z[prefix].append(z_drop)
            categorical_groups_z0[prefix].append(1 - np.sum(categorical_groups_z0[prefix]))
            model.addConstr(gp.quicksum(categorical_groups_z[prefix]) == 1)

    model.update()

    for i in range(n_x):
        x_unnorm[i].start = float(init_x[i])

    for i in range(n_z):
        z_unnorm[i].start = float(init_z[i])

    # Linear constraints A_x x + A_z z <= b, on the original (unnormalized) scale of the variables
    if A_x is not None and A_z is not None and b is not None:
        for row_x, row_z, rhs in zip(A_x, A_z, b):
            model.addConstr(gp.quicksum(cx * vx for cx, vx in zip(row_x, x_unnorm)) + gp.quicksum(cz * vz for cz, vz in zip(row_z, z_unnorm)) <= rhs)

    distance = model.addVar(lb=0, name="distance")

    if n_x>0:
        if index_extrapolation != "knots":
            knots, coeffs, H_analytic = _index_pieces(knots, coeffs, H_analytic, index_range, index_extrapolation == "unbounded")
        u = model.addVar(lb=max(knots[0], -GRB.INFINITY), ub=min(knots[-1], GRB.INFINITY), name="u")
        model.addConstr(u == gp.quicksum(beta[i] * x[i] for i in range(len(x))), name="def_u")
        # Binary piece-selector
        P  = len(knots)-1
        w  = model.addVars(P, vtype=GRB.BINARY, name="w")
        model.addConstr(w.sum() == 1, name="one_piece")
        
        # Quadrification: u_k = u^k (k = 2, ..., degree - 1), and the degree term is written as u * u_{degree-1}
        degree = max(len(c) for c in coeffs) - 1
        u_pow = [1.0, u]
        for k in range(2, degree):
            u_k = model.addVar(lb=-GRB.INFINITY, name=f"u{k}")
            model.addConstr(u_k == u_pow[k - 1] * u, name=f"def_u{k}")
            u_pow.append(u_k)

        def poly_u(cs):
            if len(cs) - 1 > degree:
                raise ValueError(f"A polynomial piece of degree {len(cs) - 1} exceeds the spline degree {degree}.")
            if len(cs) == 0:
                return 0.0
            expr = cs[0]
            for k in range(1, len(cs)):
                expr = expr + (cs[k] * u_pow[k] if k < degree else cs[k] * u * u_pow[k - 1])
            return expr

        eta_lb, eta_ub = _pieces_range(coeffs, knots)
        eta = model.addVar(lb=eta_lb, ub=eta_ub, name="eta")

        for i in range(P):
            if knots[i] > -np.inf:
                model.addGenConstrIndicator(w[i], True, u >= knots[i],   name=f"u_lb_{i}")
            if knots[i+1] < np.inf:
                model.addGenConstrIndicator(w[i], True, u <= knots[i+1], name=f"u_ub_{i}")

            ui = model.addVar(lb=-GRB.INFINITY, name=f"u_nl_{i}")

            model.addConstr(ui == poly_u(coeffs[i]), name=f"poly_{i}")

            model.addGenConstrIndicator(w[i], True, eta - ui == 0, name=f"eta_on_{i}")
    else:
        eta = coeffs[0][0]
    
    theta = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name="theta")
    model.addConstr(theta == eta + gp.quicksum(gamma[i]*z[i] for i in range(n_z)), name="def_theta")
    
    # Delta method auxiliary variables.
    # V is the gradient of the linear predictor theta = eta(beta^T x) + intercept + gamma^T z with
    # respect to the parameters, in the order of the covariance matrix: (alpha, beta, intercept, gamma),
    #   V = (H(u), eta'(u) x, 1, z),  u = beta^T x,  eta(u) = intercept + H(u)^T alpha.
    # beta is only a parameter (and only has a block in the covariance) for a GPLSIM (2+ columns of X);
    # in a GAM (1 column), beta = 1 is fixed. Var(theta) = V^T Sigma V = ||L^T V||^2, with Sigma = L L^T.
    robust_block = confidence_level > 0.5 or objective == 'confidence_level'
    if robust_block:
        Z_alpha = norm.ppf(confidence_level) if confidence_level > 0.5 else 0.0
        has_smooth = n_x > 0
        has_beta_block = n_x > 1
        if has_smooth:
            l_alpha = len(H_analytic['alpha'])
            if len(H_analytic['H']) != l_alpha:
                raise ValueError(f"H_analytic has {len(H_analytic['H'])} basis functions but {l_alpha} coefficients.")
            if any(len(pieces) != P for pieces in H_analytic['H']):
                raise ValueError(f"The basis functions in H_analytic do not have the {P} pieces of the spline.")
        else:
            l_alpha = 0

        # 1. v_alpha: H(u)
        v_alpha_vars = []
        for j in range(l_alpha):
            h_lb, h_ub = _pieces_range(H_analytic['H'][j], knots)
            v_alpha_j = model.addVar(lb=h_lb, ub=h_ub, name=f"v_alpha_{j}")
            v_alpha_vars.append(v_alpha_j)

            for i in range(P):
                hij = model.addVar(lb=-GRB.INFINITY, name=f"h_{j}_{i}")
                model.addConstr(hij == poly_u(H_analytic['H'][j][i]), name=f"poly_h_{j}_{i}")
                model.addGenConstrIndicator(w[i], True, v_alpha_j - hij == 0, name=f"sel_h_{j}_{i}")

        # 2. v_beta: eta'(u) * x (GPLSIM only)
        v_beta_vars = []
        if has_beta_block:
            ep_lb, ep_ub = _pieces_range([[k * ck for k, ck in enumerate(c) if k > 0] for c in coeffs], knots)
            eta_prime = model.addVar(lb=ep_lb, ub=ep_ub, name="eta_prime")
            for i in range(P):
                epi = model.addVar(lb=-GRB.INFINITY, name=f"eta_prime_{i}")
                coeffs_i = coeffs[i]
                deriv_coeffs = [k * c for k, c in enumerate(coeffs_i) if k > 0]
                model.addConstr(epi == poly_u(deriv_coeffs), name=f"poly_ep_{i}")
                model.addGenConstrIndicator(w[i], True, eta_prime - epi == 0, name=f"sel_ep_{i}")

            for k in range(n_x):
                v_beta_k = model.addVar(lb=-GRB.INFINITY, name=f"v_beta_{k}")
                model.addConstr(v_beta_k == eta_prime * x[k], name=f"bilin_v_beta_{k}")
                v_beta_vars.append(v_beta_k)

        # 3. v_gamma: (1, z) for (intercept, gamma)
        v_gamma_0 = model.addVar(lb=1.0, ub=1.0, name="v_gamma_0")
        v_gamma_vars = [v_gamma_0] + z

        # Assemble V vector
        V_vars = v_alpha_vars + v_beta_vars + v_gamma_vars

        # 4. W = L^T V, so that V^T Sigma V = ||W||^2
        L = np.asarray(cov_factor, dtype=float)
        if L.ndim != 2 or L.shape[0] != len(V_vars):
            raise ValueError(
                f"The covariance factor has shape {L.shape}, but the gradient V has {len(V_vars)} entries "
                f"(alpha: {len(v_alpha_vars)}, beta: {len(v_beta_vars)}, intercept and gamma: {len(v_gamma_vars)})."
            )

        W_vars = []
        for i in range(L.shape[1]):
            w_i = model.addVar(lb=-GRB.INFINITY, name=f"W_{i}")
            expr = gp.quicksum(L[j, i] * V_vars[j] for j in range(L.shape[0]))
            model.addConstr(w_i == expr, name=f"def_W_{i}")
            W_vars.append(w_i)

        y_sqrt = model.addVar(lb=0, name="y_sqrt")
        model.addQConstr(y_sqrt * y_sqrt >= gp.quicksum(w_i * w_i for w_i in W_vars), name="socp_y_sqrt")

    # L0 modeling (1 unit changes for categorical variables)
    s_x_vars = []
    cat_indices_x = set()
    for prefix in categorical_groups_x:
        for i, col in enumerate(col_names_X):
            if col.startswith(prefix + "__cat_"):
                cat_indices_x.add(i)

    for i in range(n_x):
        if i not in cat_indices_x:
            s_i = model.addVar(vtype=GRB.BINARY, name=f"s_x_{i}")
            model.addGenConstrIndicator(s_i, 0, x_unnorm[i] == x0[i])
            s_x_vars.append(s_i)

    for prefix in categorical_groups_x:
        s_cat = model.addVar(vtype=GRB.BINARY, name=f"s_xcat_{prefix}")
        s_x_vars.append(s_cat)
        group_vars = categorical_groups_x[prefix]
        group_x0 = categorical_groups_x0[prefix]
        aux_match = model.addVar(lb=0, ub=1, name=f"aux_match_x_{prefix}")
        model.addConstr(aux_match == gp.quicksum(v0 * v for v0, v in zip(group_x0, group_vars)))
        model.addGenConstrIndicator(s_cat, 0, aux_match == 1.0)

    s_z_vars = []
    cat_indices_z = set()
    for prefix in categorical_groups_z:
        for i, col in enumerate(col_names_Z):
            if col.startswith(prefix + "__cat_"):
                cat_indices_z.add(i)

    for i in range(n_z):
        if i not in cat_indices_z:
            s_i = model.addVar(vtype=GRB.BINARY, name=f"s_z_{i}")
            model.addGenConstrIndicator(s_i, 0, z_unnorm[i] == z0[i])
            s_z_vars.append(s_i)

    for prefix in categorical_groups_z:
        s_cat = model.addVar(vtype=GRB.BINARY, name=f"s_zcat_{prefix}")
        s_z_vars.append(s_cat)
        group_vars = categorical_groups_z[prefix]
        group_z0 = categorical_groups_z0[prefix]
        aux_match = model.addVar(lb=0, ub=1, name=f"aux_match_z_{prefix}")
        model.addConstr(aux_match == gp.quicksum(v0 * v for v0, v in zip(group_z0, group_vars)))
        model.addGenConstrIndicator(s_cat, 0, aux_match == 1.0)

    # Columns of each one-hot group and (w_down, w_up) weights of its reference (dropped) category,
    # taken as the mean of the weights of the group's dummies
    group_idxs_x = {prefix: [i for i, col in enumerate(col_names_X) if col.startswith(prefix + "__cat_")] for prefix in categorical_groups_x}
    group_idxs_z = {prefix: [i for i, col in enumerate(col_names_Z) if col.startswith(prefix + "__cat_")] for prefix in categorical_groups_z}
    ref_weights_x = {prefix: (float(np.mean([weights_x[i][0] for i in idxs])), float(np.mean([weights_x[i][1] for i in idxs]))) for prefix, idxs in group_idxs_x.items()}
    ref_weights_z = {prefix: (float(np.mean([weights_z[i][0] for i in idxs])), float(np.mean([weights_z[i][1] for i in idxs]))) for prefix, idxs in group_idxs_z.items()}

    l0 = model.addVar(lb=0, name="l0")
    model.addConstr(l0 == gp.quicksum(s_x_vars) + gp.quicksum(s_z_vars))
    if max_l0 is not None:
        model.addConstr(l0 <= max_l0)
    
    if distance_metric in ['default', 'gower']:
        # Continuous variable modeling
        cont_dist = model.addVar(lb=0, name="cont_dist")
        p_x = model.addVars(len(l2_indices_x), lb=0, name="px")
        p_z = model.addVars(len(l2_indices_z), lb=0, name="pz")
        q_x = model.addVars(len(l2_indices_x), lb=0, name="qx")
        q_z = model.addVars(len(l2_indices_z), lb=0, name="qz")
        
        for i,j in enumerate(l2_indices_x):
            model.addConstr(x_unnorm[j]-x0[j] == p_x[i]-q_x[i])
        for i,j in enumerate(l2_indices_z):
            model.addConstr(z_unnorm[j]-z0[j] == p_z[i]-q_z[i])
            
        if distance_metric == 'default':
            model.addConstr(cont_dist*cont_dist >= gp.quicksum(weights_x[j][1]*p_x[i]*p_x[i] for i,j in enumerate(l2_indices_x))+gp.quicksum(weights_x[j][0]*q_x[i]*q_x[i] for i,j in enumerate(l2_indices_x)) +
            gp.quicksum(weights_z[j][1]*p_z[i]*p_z[i] for i,j in enumerate(l2_indices_z))+gp.quicksum(weights_z[j][0]*q_z[i]*q_z[i] for i,j in enumerate(l2_indices_z)))
        else: # 'gower' uses normalized L1 for continuous variables
            model.addConstr(cont_dist == gp.quicksum(weights_x[j][1]*p_x[i]/(X_maxs[j]-X_mins[j] if X_maxs[j]!=X_mins[j] else 1.0) + weights_x[j][0]*q_x[i]/(X_maxs[j]-X_mins[j] if X_maxs[j]!=X_mins[j] else 1.0) for i,j in enumerate(l2_indices_x)) +
            gp.quicksum(weights_z[j][1]*p_z[i]/(Z_maxs[j]-Z_mins[j] if Z_maxs[j]!=Z_mins[j] else 1.0) + weights_z[j][0]*q_z[i]/(Z_maxs[j]-Z_mins[j] if Z_maxs[j]!=Z_mins[j] else 1.0) for i,j in enumerate(l2_indices_z)))

        # Gower modelling for binary/categorical
        gower = model.addVar(lb=0, name="gower")
        gower_terms = []

        for j in gower_indices_x:
            gower_terms.append((1-x0[j]) * weights_x[j][1] * x[j] + x0[j]*weights_x[j][0]*(1-x[j]))

        for j in gower_indices_z:
            gower_terms.append((1-z0[j]) * weights_z[j][1] * z[j] + z0[j]*weights_z[j][0]*(1-z[j]))

        for j, cat in enumerate(dropped_cats_X):
            prefix = cat.split("__cat_")[0]
            group_vars = categorical_groups_x[prefix]
            group_x0 = categorical_groups_x0[prefix]
            
            idxs = [i for i, col in enumerate(col_names_X) if col.startswith(prefix + "__cat_")]
            w_eff = np.mean([0.5 * (weights_x[i][1] + weights_x[i][0]) for i in idxs])
            
            gower_terms.append(w_eff * (1 - gp.quicksum(v0 * v for v0, v in zip(group_x0, group_vars))))

        for j, cat in enumerate(dropped_cats_Z):
            prefix = cat.split("__cat_")[0]
            group_vars = categorical_groups_z[prefix]
            group_z0 = categorical_groups_z0[prefix]
            
            idxs = [i for i, col in enumerate(col_names_Z) if col.startswith(prefix + "__cat_")]
            w_eff = np.mean([0.5 * (weights_z[i][1] + weights_z[i][0]) for i in idxs])
            
            gower_terms.append(w_eff * (1 - gp.quicksum(v0 * v for v0, v in zip(group_z0, group_vars))))

        model.addConstr(gower == gp.quicksum(gower_terms))

        # Definition of distance
        model.addConstr(distance == cont_dist + gower, name="def_distance")
        
    elif distance_metric in ['l1', 'l2', 'l0+l1']:
        p_x = model.addVars(n_x, lb=0, name="px")
        q_x = model.addVars(n_x, lb=0, name="qx")
        p_z = model.addVars(n_z, lb=0, name="pz")
        q_z = model.addVars(n_z, lb=0, name="qz")
        
        for i in range(n_x):
            model.addConstr(x_unnorm[i]-x0[i] == p_x[i]-q_x[i])
        for i in range(n_z):
            model.addConstr(z_unnorm[i]-z0[i] == p_z[i]-q_z[i])
            
        if distance_metric in ['l1', 'l2']:
            # One-hot groups: the dummies of the group and its reference category (the binary x_drop /
            # z_drop variable) enter with half weight, so that every change of category costs the
            # same, whether or not it involves the reference category (2 of these binaries change).
            half_x = [0.5 if i in cat_indices_x else 1.0 for i in range(n_x)]
            half_z = [0.5 if i in cat_indices_z else 1.0 for i in range(n_z)]
            ref_terms = []
            for groups, groups0, ref_w in ((categorical_groups_x, categorical_groups_x0, ref_weights_x),
                                           (categorical_groups_z, categorical_groups_z0, ref_weights_z)):
                for prefix in groups:
                    r, r0 = groups[prefix][-1], groups0[prefix][-1]
                    w_down, w_up = ref_w[prefix]
                    # |change| of a binary variable (equal to its square)
                    ref_terms.append(0.5 * (w_up * (1 - r0) * r + w_down * r0 * (1 - r)))
            power = 1 if distance_metric == 'l1' else 2
            def term(w, p_i, q_i, f):
                return f * (w[1] * p_i + w[0] * q_i) if power == 1 else f * (w[1] * p_i * p_i + w[0] * q_i * q_i)
            total = (gp.quicksum(term(weights_x[i], p_x[i], q_x[i], half_x[i]) for i in range(n_x)) +
                     gp.quicksum(term(weights_z[i], p_z[i], q_z[i], half_z[i]) for i in range(n_z)) +
                     gp.quicksum(ref_terms))
            if distance_metric == 'l1':
                model.addConstr(distance == total, name="def_distance_l1")
            else:
                model.addConstr(distance * distance >= total, name="def_distance_l2")
        elif distance_metric == 'l0+l1':
            l1 = model.addVar(lb=0, name="l1")
            model.addConstr(l1 == gp.quicksum(weights_x[i][1]*p_x[i] + weights_x[i][0]*q_x[i] for i in range(n_x)) +
                                  gp.quicksum(weights_z[i][1]*p_z[i] + weights_z[i][0]*q_z[i] for i in range(n_z)), name="def_distance_l1")
            
            l0_indep = model.addVar(lb=0, name="l0_indep")
            s_x_indep = model.addVars(n_x, vtype=GRB.BINARY, name="s_indep_x")
            s_z_indep = model.addVars(n_z, vtype=GRB.BINARY, name="s_indep_z")
            for i in range(n_x):
                model.addGenConstrIndicator(s_x_indep[i], 0, x_unnorm[i] == x0[i])
            for i in range(n_z):
                model.addGenConstrIndicator(s_z_indep[i], 0, z_unnorm[i] == z0[i])
            model.addConstr(l0_indep == s_x_indep.sum() + s_z_indep.sum(), name="def_l0_indep")
            
            model.addConstr(distance == l0_indep + l1, name="def_distance_l0_l1")
    else:
        raise ValueError(f"Unknown distance_metric: {distance_metric}")
    
    # Constraints
    if distance_threshold is not None:
        model.addConstr(distance <= distance_threshold, name="max_distance")
        
    if tau is not None:
        if increasing:
            if confidence_level > 0.5:
                model.addConstr(theta - Z_alpha * y_sqrt >= tau, name="robust_pred_req")
            else:
                model.addConstr(theta >= tau, name="pred_req")
        else:
            if confidence_level > 0.5:
                model.addConstr(theta + Z_alpha * y_sqrt <= tau, name="robust_pred_req")
            else:
                model.addConstr(theta <= tau, name="pred_req")
                
    # Objectives
    if objective == 'prediction':
        if increasing:
            model.setObjective(theta, GRB.MAXIMIZE)
        else:
            model.setObjective(theta, GRB.MINIMIZE)
    elif objective == 'robust_prediction':
        if confidence_level < 0.5:
            raise ValueError("robust_prediction objective requires confidence_level >= 0.5")
        if confidence_level > 0.5:
            robust_obj = theta - Z_alpha * y_sqrt if increasing else theta + Z_alpha * y_sqrt
        else:
            # z_{0.5} = 0: the robust prediction is the prediction
            robust_obj = theta
        model.setObjective(robust_obj, GRB.MAXIMIZE if increasing else GRB.MINIMIZE)
    elif objective == 'distance':
        model.setObjective(distance, GRB.MINIMIZE)
    elif objective == 'l0':
        model.setObjective(l0, GRB.MINIMIZE)
    elif objective == 'confidence_level':
        if tau is None:
            raise ValueError("confidence_level objective requires a prediction_threshold")
        obj_var = model.addVar(lb=-GRB.INFINITY, name="obj_var")
        if increasing:
            model.addConstr(obj_var * y_sqrt <= theta - tau, name="obj_constr")
        else:
            model.addConstr(obj_var * y_sqrt <= tau - theta, name="obj_constr")
        model.setObjective(obj_var, GRB.MAXIMIZE)
    else:
        raise ValueError(f"Unknown objective: {objective}")

    # Solve
    model.optimize()

    mipgap = None
    try:
        if model.IsMIP:
            mipgap = model.MIPGap
    except AttributeError:
        pass

    if model.Status == GRB.OPTIMAL:
        pass # just to keep the structure clear
    elif model.SolCount > 0:
        print(f"  -> No optimal solution found (Status: {model.Status}), but a sub-optimal solution is available.")
    else:
        print(f"Optimization terminated with status {model.Status}. No solution found.")
        return {"status": model.Status, "mipgap": float('inf'), "x": None, "z": None}

    x_vals = [var.X for var in x_unnorm]
    z_vals = [var.X for var in z_unnorm]

    # ------------------------------------------------------------------
    # Reported values, recomputed from the counterfactual (x_vals, z_vals) itself. The auxiliary
    # variables of the MIP may have slack (y_sqrt >= ||L^T V||, l0 >= number of changes, the
    # distance >= its value under the 'default' and 'l2' distances): their values are returned
    # separately (*_model), so that any difference can be seen.
    # ------------------------------------------------------------------
    def as_solved(v, vt):
        return float(round(v)) if vt in ("binary", "integer") else float(v)

    x_s = [as_solved(v, var_types_X[j]) for j, v in enumerate(x_vals)]
    z_s = [as_solved(v, var_types_Z[j]) for j, v in enumerate(z_vals)]
    # Normalized values, as in the MIP (binary variables are not normalized)
    x_n = [x_s[j] if var_types_X[j] == "binary" else (x_s[j] - X_mins[j]) / (X_maxs[j] - X_mins[j]) for j in range(n_x)]
    z_n = [z_s[j] if var_types_Z[j] == "binary" else (z_s[j] - Z_mins[j]) / (Z_maxs[j] - Z_mins[j]) for j in range(n_z)]

    def poly(c, t):
        return sum(ck * t ** k for k, ck in enumerate(c))

    if n_x > 0:
        u_val = float(np.dot(beta, x_n))
        piece = int(np.clip(np.searchsorted(knots, u_val, side="right") - 1, 0, P - 1))
        eta_val = poly(coeffs[piece], u_val)
    else:
        eta_val = coeffs[0][0]
    theta_val = float(eta_val + np.dot(gamma, z_n)) if n_z > 0 else float(eta_val)

    def linkinv(t):
        return float(np.array(ro.r(f"._fam$linkinv({float(t)!r})"))[0])
    pred_val = linkinv(theta_val)

    def std_theta(L, l_alpha):
        V = []
        if n_x > 0:
            V += [poly(H_analytic['H'][j][piece], u_val) for j in range(l_alpha)]
            if n_x > 1:
                eta_prime_val = sum(k * ck * u_val ** (k - 1) for k, ck in enumerate(coeffs[piece]) if k > 0)
                V += [eta_prime_val * xv for xv in x_n]
        V += [1.0] + list(z_n)
        return float(np.linalg.norm(L.T @ np.asarray(V)))

    def confidence(s):
        if s > 1e-10:
            z_val = (theta_val - tau) / s if increasing else (tau - theta_val) / s
            return float(norm.cdf(z_val))
        return 1.0 if (theta_val >= tau if increasing else theta_val <= tau) else 0.0

    if robust_block:
        s_hat = std_theta(L, l_alpha)
        robust_theta = theta_val - Z_alpha * s_hat if increasing else theta_val + Z_alpha * s_hat
        robust_pred_val = linkinv(robust_theta)
        confidence_val = confidence(s_hat) if tau is not None else np.nan
        y_sqrt_model = y_sqrt.X
    else:
        if cov_factor is not None:
            s_hat = std_theta(np.asarray(cov_factor, dtype=float), len(H_analytic['alpha']) if n_x > 0 else 0)
        else:
            s_hat = np.nan
        robust_theta = theta_val
        robust_pred_val = pred_val
        confidence_val = confidence(s_hat) if tau is not None and cov_factor is not None else np.nan
        y_sqrt_model = None

    # Changes with respect to the factual instance
    def changed(v, v0, vt):
        return v != v0 if vt in ("binary", "integer") else not np.isclose(v, v0, rtol=1e-6, atol=1e-6)

    def group_values(vals, idxs):
        dummies = [vals[i] for i in idxs]
        return dummies + [1.0 - sum(dummies)]       # the reference category last

    l0_val = 0
    l0_indep_val = 0
    for vals, vals0, types, cat_idx, groups0, idxs_of in ((x_s, x0, var_types_X, cat_indices_x, categorical_groups_x0, group_idxs_x),
                                                         (z_s, z0, var_types_Z, cat_indices_z, categorical_groups_z0, group_idxs_z)):
        for j in range(len(vals)):
            if changed(vals[j], vals0[j], types[j]):
                l0_indep_val += 1
                if j not in cat_idx:
                    l0_val += 1
        for prefix, idxs in idxs_of.items():
            if group_values(vals, idxs) != list(groups0[prefix]):
                l0_val += 1

    # Distance, with the same formula as in the MIP
    def directional(v, v0):
        return max(v - v0, 0.0), max(v0 - v, 0.0)

    if distance_metric in ['default', 'gower']:
        cont = 0.0
        for vals, vals0, w, l2_idx, mins, maxs in ((x_s, x0, weights_x, l2_indices_x, X_mins, X_maxs),
                                                    (z_s, z0, weights_z, l2_indices_z, Z_mins, Z_maxs)):
            for j in l2_idx:
                p_j, q_j = directional(vals[j], vals0[j])
                if distance_metric == 'default':
                    cont += w[j][1] * p_j ** 2 + w[j][0] * q_j ** 2
                else:
                    rng = maxs[j] - mins[j] if maxs[j] != mins[j] else 1.0
                    cont += (w[j][1] * p_j + w[j][0] * q_j) / rng
        if distance_metric == 'default':
            cont = np.sqrt(cont)
        gower_val = 0.0
        for vals, vals0, w, g_idx, groups0, idxs_of in ((x_s, x0, weights_x, gower_indices_x, categorical_groups_x0, group_idxs_x),
                                                        (z_s, z0, weights_z, gower_indices_z, categorical_groups_z0, group_idxs_z)):
            for j in g_idx:
                gower_val += (1 - vals0[j]) * w[j][1] * vals[j] + vals0[j] * w[j][0] * (1 - vals[j])
            for prefix, idxs in idxs_of.items():
                w_eff = np.mean([0.5 * (w[i][1] + w[i][0]) for i in idxs])
                gower_val += w_eff * (1 - float(np.dot(groups0[prefix], group_values(vals, idxs))))
        dist_val = float(cont + gower_val)
    elif distance_metric in ['l1', 'l2']:
        total = 0.0
        for vals, vals0, w, cat_idx, groups0, idxs_of, ref_w in ((x_s, x0, weights_x, cat_indices_x, categorical_groups_x0, group_idxs_x, ref_weights_x),
                                                                 (z_s, z0, weights_z, cat_indices_z, categorical_groups_z0, group_idxs_z, ref_weights_z)):
            for j in range(len(vals)):
                p_j, q_j = directional(vals[j], vals0[j])
                f = 0.5 if j in cat_idx else 1.0
                total += f * (w[j][1] * p_j ** power + w[j][0] * q_j ** power)
            for prefix, idxs in idxs_of.items():
                r, r0 = group_values(vals, idxs)[-1], groups0[prefix][-1]
                w_down, w_up = ref_w[prefix]
                total += 0.5 * (w_up * (1 - r0) * r + w_down * r0 * (1 - r))
        dist_val = float(total if distance_metric == 'l1' else np.sqrt(total))
    else:  # 'l0+l1'
        l1_val = 0.0
        for vals, vals0, w in ((x_s, x0, weights_x), (z_s, z0, weights_z)):
            for j in range(len(vals)):
                p_j, q_j = directional(vals[j], vals0[j])
                l1_val += w[j][1] * p_j + w[j][0] * q_j
        dist_val = float(l0_indep_val + l1_val)

    return {
        "status": model.Status, "mipgap": mipgap, "x": x_vals, "z": z_vals,
        "cost": dist_val, "prediction": pred_val, "l0": l0_val, "theta": theta_val,
        "s_hat": s_hat, "robust_theta": robust_theta, "robust_prediction": robust_pred_val,
        "confidence": confidence_val,
        "cost_model": distance.X, "l0_model": l0.X, "theta_model": theta.X, "y_sqrt_model": y_sqrt_model,
    }
