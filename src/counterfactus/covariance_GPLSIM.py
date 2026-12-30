"""
covariance_GPLSIM.py
--------------------
Computes the sandwich covariance matrix for generalized partially linear single-index 
models (GPLSIM), as well as standard GAMs, GLMs, and constant models. 
It extracts analytical derivatives from the piecewise polynomial spline segments 
and computes the necessary gradients and Hessians to estimate the variance 
of the model parameters, which is later used to compute robust CEs.
"""

import numpy as np
import rpy2.robjects as ro
from scipy.stats import norm

def get_link_derivatives(family_name, link_name):
    if family_name == 'gaussian' and link_name == 'identity':
        def phi(eta): return eta
        def phi_prime(eta): return np.ones_like(eta)
        def phi_prime_prime(eta): return np.zeros_like(eta)
        def psi_prime(theta): return theta
        def psi_prime_prime(theta): return np.ones_like(theta)

    elif family_name == 'poisson' and link_name == 'log':
        def phi(eta): return eta
        def phi_prime(eta): return np.ones_like(eta)
        def phi_prime_prime(eta): return np.zeros_like(eta)
        def psi_prime(theta): return np.exp(theta)
        def psi_prime_prime(theta): return np.exp(theta)

    elif family_name == 'binomial' and link_name == 'logit':
        def phi(eta): return eta
        def phi_prime(eta): return np.ones_like(eta)
        def phi_prime_prime(eta): return np.zeros_like(eta)
        def psi_prime(theta): 
            return 1.0 / (1.0 + np.exp(-theta))
        def psi_prime_prime(theta): 
            p = 1.0 / (1.0 + np.exp(-theta))
            return p * (1.0 - p)

    elif family_name == 'binomial' and link_name == 'probit':
        def phi(eta): 
            mu = norm.cdf(eta)
            mu = np.clip(mu, 1e-15, 1 - 1e-15)
            return np.log(mu / (1 - mu))
        def phi_prime(eta): 
            mu = norm.cdf(eta)
            mu = np.clip(mu, 1e-15, 1 - 1e-15)
            pdf = norm.pdf(eta)
            return pdf / (mu * (1 - mu))
        def phi_prime_prime(eta): 
            mu = norm.cdf(eta)
            mu = np.clip(mu, 1e-15, 1 - 1e-15)
            pdf = norm.pdf(eta)
            term1 = -eta * pdf * mu * (1 - mu)
            term2 = (pdf**2) * (1 - 2 * mu)
            return (term1 - term2) / ((mu * (1 - mu))**2)
        def psi_prime(theta): 
            return 1.0 / (1.0 + np.exp(-theta))
        def psi_prime_prime(theta): 
            p = 1.0 / (1.0 + np.exp(-theta))
            return p * (1.0 - p)
    else:
        raise ValueError(f"Currently unsupported family/link combination for the computation of the sandwich formula: {family_name}/{link_name}")
        
    return phi, phi_prime, phi_prime_prime, psi_prime, psi_prime_prime

def _coef_blocks(names, n_z):
    """
    Split the coefficient names of the fitted R model (model_r) into its three blocks.

    mgcv::gam, gplsim and glm all order the coefficients as '(Intercept)', then the n_z linear
    coefficients of Z, then (gam/gplsim only) the smooth basis coefficients 's(...).1', 's(...).2', ...
    Raises if the names do not follow this layout.

    Returns the slices of the linear coefficients (gamma) and of the smooth coefficients (alpha).
    """
    names = [str(nm) for nm in names]
    ok = (len(names) >= 1 + n_z
          and names[0] == "(Intercept)"
          and not any(nm.startswith("s(") for nm in names[1:1 + n_z])
          and all(nm.startswith("s(") for nm in names[1 + n_z:]))
    if not ok:
        raise ValueError(
            "Unexpected coefficient layout of the fitted R model: expected '(Intercept)', "
            f"{n_z} linear coefficient(s), then the smooth basis 's(...)', got {names}."
        )
    return slice(1, 1 + n_z), slice(1 + n_z, len(names))

def model_coefficients(n_z):
    """
    Read the coefficients of the fitted R model (model_r) by name.

    Returns (intercept, gamma, alpha): the intercept, the n_z linear coefficients of Z and the
    smooth basis coefficients (empty for glm/constant models).
    """
    names = list(ro.r("names(model_r$coefficients)"))
    coefs = np.array(ro.r("model_r$coefficients"), dtype=np.float64, copy=True)
    sl_gamma, sl_alpha = _coef_blocks(names, n_z)
    return float(coefs[0]), coefs[sl_gamma], coefs[sl_alpha]

def _smooth_columns_of_lpmatrix(r_name, n_z):
    """Columns of the R lpmatrix `r_name` that belong to the smooth basis, checked by name."""
    lpmat = np.array(ro.r(r_name), dtype=np.float64, copy=True)
    names = list(ro.r(f"colnames({r_name})"))
    _, sl_alpha = _coef_blocks(names, n_z)
    return lpmat[:, sl_alpha]

def extract_H_and_derivatives(model_type, X, beta, n_z):
    """ Extract H, H', H'' evaluations on the single-index values for gplsim or gam """
    k = X.shape[0]
    si = X @ beta if model_type == 'gplsim' else X[:, 0]
    eps = 1e-5
    
    ro.globalenv['si_r'] = ro.FloatVector(si)
    ro.globalenv['si_plus_r'] = ro.FloatVector(si + eps)
    ro.globalenv['si_minus_r'] = ro.FloatVector(si - eps)
    
    if model_type == 'gplsim':
        z_cols = max(1, n_z)
        ro.globalenv['z_cols_r'] = ro.r('as.integer')(z_cols)
        ro.globalenv['n_p_r'] = ro.r('as.integer')(k)
        
        ro.r("lpmat <- predict(model_r, newdata=list(a=si_r, z=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
        ro.r("lpmat_plus <- predict(model_r, newdata=list(a=si_plus_r, z=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
        ro.r("lpmat_minus <- predict(model_r, newdata=list(a=si_minus_r, z=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
        
    elif model_type == 'gam':
        if n_z > 0:
            ro.globalenv['z_cols_r'] = ro.r('as.integer')(n_z)
            ro.globalenv['n_p_r'] = ro.r('as.integer')(k)
            ro.r("lpmat <- predict(model_r, newdata=list(x_sm_r=si_r, X_lin=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
            ro.r("lpmat_plus <- predict(model_r, newdata=list(x_sm_r=si_plus_r, X_lin=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
            ro.r("lpmat_minus <- predict(model_r, newdata=list(x_sm_r=si_minus_r, X_lin=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
        else:
            ro.r("lpmat <- predict(model_r, newdata=list(x_sm_r=si_r), type='lpmatrix')")
            ro.r("lpmat_plus <- predict(model_r, newdata=list(x_sm_r=si_plus_r), type='lpmatrix')")
            ro.r("lpmat_minus <- predict(model_r, newdata=list(x_sm_r=si_minus_r), type='lpmatrix')")
            
    H = _smooth_columns_of_lpmatrix("lpmat", n_z)
    H_plus = _smooth_columns_of_lpmatrix("lpmat_plus", n_z)
    H_minus = _smooth_columns_of_lpmatrix("lpmat_minus", n_z)
    
    H_prime = (H_plus - H_minus) / (2 * eps)
    H_prime_prime = (H_plus - 2 * H + H_minus) / (eps ** 2)
    
    return H, H_prime, H_prime_prime

def get_H_analytic(model_type, knots_r, n_z, degree=3, points=500):
    from .fit_GPLSIM import _fit_piecewise_from_grid
    
    vals = np.linspace(knots_r.min(), knots_r.max(), points)
    
    if model_type == 'gplsim':
        z_cols = max(1, n_z)
        ro.globalenv['z_cols_r'] = ro.r('as.integer')(z_cols)
        ro.globalenv['n_p_r'] = ro.r('as.integer')(points)
        ro.globalenv['si_r'] = ro.FloatVector(vals)
        
        ro.r("lpmat <- predict(model_r, newdata=list(a=si_r, z=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
        
    elif model_type == 'gam':
        ro.globalenv['si_r'] = ro.FloatVector(vals)
        if n_z > 0:
            ro.globalenv['z_cols_r'] = ro.r('as.integer')(n_z)
            ro.globalenv['n_p_r'] = ro.r('as.integer')(points)
            ro.r("lpmat <- predict(model_r, newdata=list(x_sm_r=si_r, X_lin=matrix(0, n_p_r, z_cols_r)), type='lpmatrix')")
        else:
            ro.r("lpmat <- predict(model_r, newdata=list(x_sm_r=si_r), type='lpmatrix')")

    H = _smooth_columns_of_lpmatrix("lpmat", n_z)
    l_alpha = H.shape[1]
    
    H_analytic = {'knots': knots_r.tolist(), 'H': [], 'H_prime': [], 'H_prime_prime': []}
    
    for j in range(l_alpha):
        _, coeffs_H = _fit_piecewise_from_grid(vals, H[:, j], knots_r, degree)
        H_analytic['H'].append(coeffs_H)
        
        coeffs_prime = [np.polyder(c[::-1])[::-1].tolist() for c in coeffs_H]
        coeffs_prime_prime = [np.polyder(c[::-1])[::-1].tolist() for c in coeffs_prime]
        
        H_analytic['H_prime'].append(coeffs_prime)
        H_analytic['H_prime_prime'].append(coeffs_prime_prime)

    intercept, _, alpha = model_coefficients(n_z)
    if len(alpha) != l_alpha:
        raise ValueError(f"The smooth has {l_alpha} basis functions but {len(alpha)} coefficients.")
    H_analytic['intercept'] = intercept
    H_analytic['alpha'] = alpha

    return H_analytic

def _unit_norm_chart(beta):
    """
    Local parametrization of the unit sphere around beta, used to handle the constraint ||beta||_2 = 1.

    If beta_1 != 0, it is the reparametrization of Yu et al. (2017, Appendix):
    beta = sgn * (1, zeta) / sqrt(1 + ||zeta||^2), with sgn = sign(beta_1) and zeta = beta[1:] / beta[0].
    Otherwise, an orthonormal basis of the tangent space at beta is used.

    Returns J = d beta / d zeta^T, of shape (d, d-1), and a function that maps a vector g of
    length d to sum_k g_k d^2 beta_k / (d zeta d zeta^T), of shape (d-1, d-1).
    """
    beta = np.asarray(beta, dtype=np.float64)
    d = beta.size
    if beta[0] != 0:
        sgn = np.sign(beta[0])
        zeta = beta[1:] / beta[0]
        s = 1.0 + zeta @ zeta
        e = np.concatenate([[1.0], zeta])
        E = np.vstack([np.zeros((1, d - 1)), np.eye(d - 1)])
        J = sgn * (E / np.sqrt(s) - np.outer(e, zeta) / s**1.5)

        def curvature(g):
            g = np.asarray(g, dtype=np.float64)
            ge = g @ e
            g_tail = g[1:]
            C = (-(np.outer(g_tail, zeta) + np.outer(zeta, g_tail) + ge * np.eye(d - 1)) / s**1.5
                 + 3.0 * ge * np.outer(zeta, zeta) / s**2.5)
            return sgn * C
    else:
        u_svd, _, _ = np.linalg.svd(np.eye(d) - np.outer(beta, beta))
        J = u_svd[:, :d - 1]

        def curvature(g):
            return -(np.asarray(g, dtype=np.float64) @ beta) * np.eye(d - 1)

    return J, curvature

def _sandwich_unit_norm_beta(hess_total, omega_meat, grad_mean, beta, l_alpha, k):
    """
    Sandwich covariance of (alpha, beta, gamma) under the constraint ||beta||_2 = 1, following
    Yu et al. (2017): the sandwich formula is applied to the unconstrained parameter
    (alpha, zeta, gamma), giving V_zeta, which is mapped back with the Jacobian J as J V_zeta J^T.
    That matrix is singular (rank n_params - 1): its null space is the radial direction of beta.

    Returns (J, V_zeta), with J of shape (n_params, n_params - 1) and V_zeta positive definite.

    hess_total : Hessian of the (per-observation) penalized log-likelihood w.r.t. (alpha, beta, gamma)
    omega_meat : average outer product of the per-observation estimating functions
    grad_mean  : average estimating function (gradient of the penalized log-likelihood)
    """
    d = len(beta)
    n_params = hess_total.shape[0]
    J_beta, curvature = _unit_norm_chart(beta)

    J = np.zeros((n_params, n_params - 1))
    J[:l_alpha, :l_alpha] = np.eye(l_alpha)
    J[l_alpha:l_alpha + d, l_alpha:l_alpha + d - 1] = J_beta
    J[l_alpha + d:, l_alpha + d - 1:] = np.eye(n_params - l_alpha - d)

    hess_red = J.T @ hess_total @ J
    hess_red[l_alpha:l_alpha + d - 1, l_alpha:l_alpha + d - 1] += curvature(grad_mean[l_alpha:l_alpha + d])
    meat_red = J.T @ omega_meat @ J

    hess_red_inv = np.linalg.inv(hess_red)
    sandwich_red = (1 / k) * hess_red_inv @ meat_red @ hess_red_inv.T
    return J, 0.5 * (sandwich_red + sandwich_red.T)

def compute_sandwich_covariance(model_type, X, Z, Y, beta, gamma, family_name, link_name, reparametrize_beta=True):
    """
    Sandwich covariance matrix of the parameters, for gplsim, gam, glm and constant models.

    The parameters are ordered as (alpha, beta, intercept, gamma): the smooth basis coefficients
    (gplsim/gam), the single-index direction (gplsim only), the intercept and the coefficients of Z.

    For gplsim, if reparametrize_beta is True (default), the constraint ||beta||_2 = 1 is taken into
    account as in Yu et al. (2017): the sandwich is computed for the unconstrained reparametrization
    and mapped back with the Jacobian, so the result is singular (rank n_params - 1). If False, the
    sandwich formula is applied directly to (alpha, beta, gamma), ignoring the constraint.

    See compute_sandwich_factor for the factor used by the solver.
    """
    J, S = _sandwich_parts(model_type, X, Z, Y, beta, gamma, family_name, link_name, reparametrize_beta)
    if J is None:
        return S
    cov = J @ S @ J.T
    return 0.5 * (cov + cov.T)

def compute_sandwich_factor(model_type, X, Z, Y, beta, gamma, family_name, link_name, reparametrize_beta=True):
    """
    Factor L of the sandwich covariance matrix, L @ L.T = compute_sandwich_covariance(...).

    This is what the delta-method constraint of the solver uses: for the gradient V of the linear
    predictor with respect to (alpha, beta, intercept, gamma), the estimated variance of the linear
    predictor is V^T Sigma V = ||L^T V||^2.

    For gplsim with reparametrize_beta=True, Sigma = J V_zeta J^T is singular, so L = J chol(V_zeta)
    has shape (n_params, n_params - 1). Otherwise L = chol(Sigma) is square. Raises
    numpy.linalg.LinAlgError if the matrix to factor is not numerically positive definite.
    """
    J, S = _sandwich_parts(model_type, X, Z, Y, beta, gamma, family_name, link_name, reparametrize_beta)
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError as err:
        eig = np.linalg.eigvalsh(S)
        raise np.linalg.LinAlgError(
            f"The sandwich covariance matrix ({model_type}) is not numerically positive definite "
            f"(eigenvalues from {eig[0]:.3e} to {eig[-1]:.3e}), so its Cholesky factor does not exist "
            "and the robust counterfactuals cannot be computed for this model."
        ) from err
    return L if J is None else J @ L

def _sandwich_parts(model_type, X, Z, Y, beta, gamma, family_name, link_name, reparametrize_beta=True):
    """
    Returns (J, S): the sandwich covariance is S if J is None, and J S J^T otherwise
    (gplsim with the constraint ||beta||_2 = 1). S is the matrix that must be positive definite.
    """
    k = len(Y)
    hess_total, omega_meat, grad_mean, l_alpha = _hessian_and_meat(
        model_type, X, Z, Y, beta, gamma, family_name, link_name)

    if model_type == 'gplsim' and reparametrize_beta:
        return _sandwich_unit_norm_beta(hess_total, omega_meat, grad_mean, beta, l_alpha, k)

    fisher_inv = np.linalg.inv(hess_total)
    sandwich_estimator = (1 / k) * fisher_inv @ omega_meat @ fisher_inv.T
    return None, 0.5 * (sandwich_estimator + sandwich_estimator.T)

def _hessian_and_meat(model_type, X, Z, Y, beta, gamma, family_name, link_name):
    """
    Hessian and meat of the sandwich, for the parameters (alpha, beta, intercept, gamma).

    Returns (hess_total, omega_meat, grad_mean, l_alpha): the Hessian of the average penalized
    log-likelihood, the average outer product of the per-observation estimating functions, the
    average estimating function and the number of smooth coefficients.
    """
    k = len(Y)
    
    has_alpha = model_type in ['gplsim', 'gam']
    has_beta = model_type == 'gplsim'
    
    if has_alpha:
        lambda_ = float(ro.r("model_r$sp")[0])
        D = np.array(ro.r("model_r$smooth[[1]]$S[[1]]"), dtype=np.float64, copy=True)
    else:
        lambda_ = 0.0
        D = None
    
    n_z = Z.shape[1] if Z is not None else 0
    intercept, gamma_r, alpha = model_coefficients(n_z)
    if not np.allclose(gamma_r, np.asarray(gamma, dtype=np.float64), rtol=1e-12, atol=0.0):
        raise ValueError(f"gamma {list(gamma)} does not match the coefficients of the fitted R model {list(gamma_r)}.")
    if has_alpha != (len(alpha) > 0):
        raise ValueError(f"Model type '{model_type}' does not match the fitted R model ({len(alpha)} smooth coefficients).")

    if Z is not None:
        Z_ext = np.column_stack([np.ones(k), np.array(Z, dtype=np.float64, copy=True)])
        gamma_ext = np.concatenate([[intercept], np.array(gamma, dtype=np.float64, copy=True)])
    else:
        Z_ext = np.ones((k, 1), dtype=np.float64)
        gamma_ext = np.array([intercept], dtype=np.float64)
        
    if has_alpha:
        H, H_prime, H_prime_prime = extract_H_and_derivatives(model_type, X, beta, n_z)
    else:
        H, H_prime, H_prime_prime = None, None, None
    
    phi, phi_prime, phi_prime_prime, psi_prime, psi_prime_prime = get_link_derivatives(family_name, link_name)
    
    l_alpha = len(alpha) if has_alpha else 0
    l_beta = len(beta) if has_beta else 0
    l_gamma = len(gamma_ext)
    
    n_params = l_alpha + l_beta + l_gamma
    omega_meat = np.zeros((n_params, n_params))
    grad_sum = np.zeros(n_params)

    hess_alpha_alpha = np.zeros((l_alpha, l_alpha))
    hess_alpha_beta = np.zeros((l_alpha, l_beta))
    hess_alpha_gamma = np.zeros((l_alpha, l_gamma))
    hess_beta_beta = np.zeros((l_beta, l_beta))
    hess_beta_gamma = np.zeros((l_beta, l_gamma))
    hess_gamma_gamma = np.zeros((l_gamma, l_gamma))
    
    if has_alpha:
        theta_all = np.dot(H, alpha) + np.dot(Z_ext, gamma_ext)
    else:
        theta_all = np.dot(Z_ext, gamma_ext)

    # The linear predictor rebuilt from (H, alpha, intercept, gamma) must be R's one: this checks
    # that every coefficient is paired with its own basis function / column.
    theta_r = np.array(ro.r("predict(model_r, type='link')"), dtype=np.float64).ravel()
    max_diff = np.max(np.abs(theta_all - theta_r))
    if max_diff > 1e-6 * max(1.0, np.max(np.abs(theta_r))):
        raise ValueError(f"The linear predictor rebuilt from the coefficients differs from R's by up to {max_diff:.3e}.")

    phi_all = phi(theta_all)
    phi_prime_all = phi_prime(theta_all)
    phi_prime_prime_all = phi_prime_prime(theta_all)
    psi_prime_all = psi_prime(phi_all)
    psi_prime_prime_all = psi_prime_prime(phi_all)
    
    for i in range(k):
        x_i = X[i, :] if X is not None else None
        z_i = Z_ext[i, :]
        y_i = Y[i]
        
        grad_alpha_i = H[i, :] if has_alpha else np.array([])
        
        if has_alpha and has_beta:
            hess_alpha_beta_i = np.outer(H_prime[i, :], x_i) 
            grad_beta_i = np.dot(alpha, H_prime[i, :]) * x_i  
            hess_beta_beta_i = np.dot(alpha, H_prime_prime[i, :]) * np.outer(x_i, x_i)
        else:
            grad_beta_i = np.array([])
        
        grad_gamma_i = z_i
        
        phi_i = phi_all[i]
        phi_prime_i = phi_prime_all[i]
        phi_prime_prime_i = phi_prime_prime_all[i]
        psi_prime_i = psi_prime_all[i]
        psi_prime_prime_i = psi_prime_prime_all[i]
        
        grad_L_alpha_i = (y_i - psi_prime_i) * phi_prime_i * grad_alpha_i
        if has_alpha:
            grad_L_alpha_i -= (lambda_ / k) * D @ alpha
            
        grad_L_beta_i = (y_i - psi_prime_i) * phi_prime_i * grad_beta_i
        grad_L_gamma_i = (y_i - psi_prime_i) * phi_prime_i * grad_gamma_i
        
        grad_i_parts = []
        if has_alpha: grad_i_parts.append(grad_L_alpha_i)
        if has_beta: grad_i_parts.append(grad_L_beta_i)
        grad_i_parts.append(grad_L_gamma_i)
        grad_i = np.concatenate(grad_i_parts)
        
        omega_meat += (1 / k) * np.outer(grad_i, grad_i)
        grad_sum += grad_i
        
        term1 = -psi_prime_prime_i * (phi_prime_i ** 2)
        term2 = (y_i - psi_prime_i) * phi_prime_prime_i
        term3 = (y_i - psi_prime_i) * phi_prime_i
        
        if has_alpha:
            hess_alpha_alpha += (1 / k) * (term1 * np.outer(grad_alpha_i, grad_alpha_i) + term2 * np.outer(grad_alpha_i, grad_alpha_i))
            hess_alpha_gamma += (1 / k) * (term1 * np.outer(grad_alpha_i, grad_gamma_i) + term2 * np.outer(grad_alpha_i, grad_gamma_i))
            if has_beta:
                hess_alpha_beta += (1 / k) * (term1 * np.outer(grad_alpha_i, grad_beta_i) + term2 * np.outer(grad_alpha_i, grad_beta_i) + term3 * hess_alpha_beta_i)
        
        if has_beta:
            hess_beta_beta += (1 / k) * (term1 * np.outer(grad_beta_i, grad_beta_i) + term2 * np.outer(grad_beta_i, grad_beta_i) + term3 * hess_beta_beta_i)
            hess_beta_gamma += (1 / k) * (term1 * np.outer(grad_beta_i, grad_gamma_i) + term2 * np.outer(grad_beta_i, grad_gamma_i))
            
        hess_gamma_gamma += (1 / k) * (term1 * np.outer(grad_gamma_i, grad_gamma_i) + term2 * np.outer(grad_gamma_i, grad_gamma_i))

    if has_alpha:
        hess_alpha_alpha -= (lambda_ / k) * D
    
    # Build block hessian dynamically
    blocks = []
    if has_alpha:
        row = [hess_alpha_alpha]
        if has_beta: row.append(hess_alpha_beta)
        row.append(hess_alpha_gamma)
        blocks.append(row)
        
    if has_beta:
        row = [hess_alpha_beta.T] if has_alpha else []
        row.append(hess_beta_beta)
        row.append(hess_beta_gamma)
        blocks.append(row)
        
    # Gamma row
    row = [hess_alpha_gamma.T] if has_alpha else []
    if has_beta: row.append(hess_beta_gamma.T)
    row.append(hess_gamma_gamma)
    blocks.append(row)
    
    hess_total = np.block(blocks)
    
    return hess_total, omega_meat, grad_sum / k, l_alpha
