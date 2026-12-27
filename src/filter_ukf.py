"""Nonlinear Gaussian quasi-filter: UKF (default) / EKF benchmark (req §9).

Exact irregular-time OU prediction, nonlinear observation h(S), diagonal
state-dependent observation covariance. Missing observations are
prediction-only steps. The accumulated Gaussian innovation nll is a
QUASI-likelihood, not the exact compound-Poisson likelihood.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular

try:
    from .observation import observation_cov, observation_mean
    from .ou_poisson import ou_transition, stationary_covariance, validate_params
except ImportError:
    from observation import observation_cov, observation_mean
    from ou_poisson import ou_transition, stationary_covariance, validate_params

_JITTER = 1e-10


def _psd(P: np.ndarray) -> np.ndarray:
    """Symmetrise; fast path is jittered Cholesky, eigh repair only on failure."""
    P = 0.5 * (P + P.T) + _JITTER * np.eye(len(P))
    try:
        np.linalg.cholesky(P)
        return P
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(P)
        return (V * np.clip(w, _JITTER, None)) @ V.T


def _sigma_points(x: np.ndarray, P: np.ndarray, alpha: float = 0.5):
    n = len(x)
    lam = alpha ** 2 * (n + 0.0) - n  # kappa = 0
    gamma = np.sqrt(n + lam)
    L = np.linalg.cholesky(_psd(P) + _JITTER * np.eye(n)) * gamma
    pts = np.vstack([x, x + L.T, x - L.T])  # rows: centre, +, -
    wm = np.full(2 * n + 1, 0.5 / (n + lam))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + (1.0 - alpha ** 2 + 2.0)
    return pts, wm, wc


def _run_one_day(y: np.ndarray, dt: np.ndarray, valid: np.ndarray,
                 params, m1, m2, r_d, c_delta, r_delta, method: str):
    """Filter a single symbol-day. y columns: [log_dt, D_hat]. Returns dict of arrays + nll."""
    n = len(y)
    mean0 = np.array([params["x_bar"], params["a_bar"]], dtype=float)
    x_filt, P_filt = mean0.copy(), _psd(stationary_covariance(params))
    out = {k: np.full(n, np.nan) for k in
           ("X_pred", "A_pred", "X_filt", "A_filt", "mu_D_pred", "mu_D_filt",
            "var_D_pred", "var_D_filt", "innov_logdt_z", "innov_D_z",
            "residual_D", "std_residual_D", "filter_nll",
            "P_pred_xx", "P_pred_xa", "P_pred_aa",
            "P_filt_xx", "P_filt_xa", "P_filt_aa")}
    nll = 0.0
    for i in range(n):
        dti = float(dt[i]) if np.isfinite(dt[i]) and dt[i] > 0 else 0.0
        if i == 0 or dti == 0.0:
            x_pred, P_pred = x_filt.copy(), _psd(P_filt)
        else:
            phi, mean_tr, Q = ou_transition(dti, params)
            x_pred = mean_tr + phi @ x_filt
            P_pred = _psd(phi @ P_filt @ phi.T + Q)
        out["X_pred"][i], out["A_pred"][i] = x_pred
        out["P_pred_xx"][i], out["P_pred_xa"][i], out["P_pred_aa"][i] = (
            P_pred[0, 0], P_pred[0, 1], P_pred[1, 1])
        mu_pred_obs = observation_mean(x_pred, dti if dti > 0 else 1.0, m1, c_delta)
        out["mu_D_pred"][i] = mu_pred_obs[1]
        R_pred = observation_cov(x_pred[1], dti if dti > 0 else 1.0, m2, r_d, r_delta)
        out["var_D_pred"][i] = R_pred[1, 1]

        if not valid[i] or dti == 0.0:
            x_filt, P_filt = x_pred, P_pred
            out["X_filt"][i], out["A_filt"][i] = x_filt
            out["P_filt_xx"][i], out["P_filt_xa"][i], out["P_filt_aa"][i] = (
                P_filt[0, 0], P_filt[0, 1], P_filt[1, 1])
            mu_f = observation_mean(x_filt, dti if dti > 0 else 1.0, m1, c_delta)
            out["mu_D_filt"][i] = mu_f[1]
            out["var_D_filt"][i] = observation_cov(x_filt[1], dti if dti > 0 else 1.0, m2, r_d, r_delta)[1, 1]
            continue

        if method == "ekf":
            H = np.array([[0.0, -1.0],
                          [dti * m1 * np.exp(np.clip(x_pred[1], -50, 50)) * 0.5 / np.cosh(x_pred[0] / 2.0) ** 2,
                           mu_pred_obs[1]]])
            S = _psd(H @ P_pred @ H.T + R_pred)
            Pxy = P_pred @ H.T
            y_mean = mu_pred_obs
        else:  # UKF (vectorised sigma-point observations)
            pts, wm, wc = _sigma_points(x_pred, P_pred)
            exp_a = np.exp(np.clip(pts[:, 1], -50, 50))
            Y = np.column_stack([c_delta - pts[:, 1],
                                 dti * m1 * exp_a * np.tanh(pts[:, 0] / 2.0)])
            y_mean = wm @ Y
            dY = Y - y_mean
            dX = pts - x_pred
            S = (dY * wc[:, None]).T @ dY
            var_d_mean = float(np.mean(dti * m2 * exp_a + r_d))
            S = _psd(S + np.diag([r_delta, var_d_mean]))
            Pxy = (dX * wc[:, None]).T @ dY

        innov = y[i] - y_mean
        try:
            L_chol = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return None, np.inf
        logdet = 2.0 * float(np.sum(np.log(np.diag(L_chol))))
        S_inv_innov = cho_solve((L_chol, True), innov)
        K = cho_solve((L_chol, True), Pxy.T).T  # Pxy @ S^{-1} via one factorisation
        x_filt = x_pred + K @ innov
        P_filt = _psd(P_pred - K @ S @ K.T)
        row_nll = 0.5 * (2.0 * np.log(2.0 * np.pi) + logdet + float(innov @ S_inv_innov))
        nll += row_nll
        z = solve_triangular(L_chol, innov, lower=True)  # whitened innovation L^{-1} v
        out["innov_logdt_z"][i], out["innov_D_z"][i] = z[0], z[1]
        out["filter_nll"][i] = row_nll
        out["X_filt"][i], out["A_filt"][i] = x_filt
        out["P_filt_xx"][i], out["P_filt_xa"][i], out["P_filt_aa"][i] = (
            P_filt[0, 0], P_filt[0, 1], P_filt[1, 1])
        mu_f = observation_mean(x_filt, dti, m1, c_delta)
        out["mu_D_filt"][i] = mu_f[1]
        var_f = observation_cov(x_filt[1], dti, m2, r_d, r_delta)[1, 1]
        out["var_D_filt"][i] = var_f
        resid = y[i, 1] - mu_f[1]
        out["residual_D"][i] = resid
        out["std_residual_D"][i] = resid / np.sqrt(var_f)
    return out, float(nll)


def filter_frame(frame: pd.DataFrame, params: dict, m1: float, m2: float,
                 r_d: float = 0.0, c_delta: float = 0.0, r_delta: float = 0.1,
                 method: str = "ukf", reset_daily: bool = True):
    """Filter a model frame (sorted by symbol/day/bucket_start inside).

    Returns (result_df, total_quasi_nll). With reset_daily=True each
    symbol-day restarts at the stationary distribution (locked choice).
    """
    validate_params(params)
    if method not in {"ukf", "ekf"}:
        raise ValueError("method must be 'ukf' or 'ekf'")
    df = frame.copy()
    df["day"] = pd.to_datetime(df["day"]).dt.date
    df = df.sort_values(["symbol", "day", "bucket_start"], kind="stable").reset_index(drop=True)
    y_all = np.column_stack([pd.to_numeric(df["log_dt"], errors="coerce").to_numpy(float),
                             pd.to_numeric(df["D_hat"], errors="coerce").to_numpy(float)])
    dt_all = pd.to_numeric(df["dt"], errors="coerce").to_numpy(float)
    valid_all = np.isfinite(y_all).all(axis=1) & np.isfinite(dt_all) & (dt_all > 0)

    keys = ("X_pred", "A_pred", "X_filt", "A_filt", "mu_D_pred", "mu_D_filt",
            "var_D_pred", "var_D_filt", "innov_logdt_z", "innov_D_z",
            "residual_D", "std_residual_D", "filter_nll",
            "P_pred_xx", "P_pred_xa", "P_pred_aa",
            "P_filt_xx", "P_filt_xa", "P_filt_aa")
    cols = {k: np.full(len(df), np.nan) for k in keys}
    total_nll = 0.0
    groups = [("all", np.arange(len(df)))] if not reset_daily else \
        list(df.groupby(["symbol", "day"], sort=False, observed=True).groups.items())
    for _, idx in groups:
        idx = np.asarray(sorted(idx))
        out, nll = _run_one_day(y_all[idx], dt_all[idx], valid_all[idx],
                                params, m1, m2, r_d, c_delta, r_delta, method)
        if out is None:
            return df, np.inf
        total_nll += nll
        for k in keys:
            cols[k][idx] = out[k]
    for k, v in cols.items():
        df[k] = v
    df["logdt_pred"] = c_delta - df["A_pred"]
    df["logdt_filt"] = c_delta - df["A_filt"]
    return df, float(total_nll)
