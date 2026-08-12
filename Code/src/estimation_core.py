#!/usr/bin/env python3
from __future__ import annotations

import math

import numpy as np
import pandas as pd


MONTHS = list(range(4, 10))
STENCIL_ORDER = ["nw", "n", "ne", "w", "c", "e", "sw", "s", "se"]


def demean_by_group(y: np.ndarray, groups: np.ndarray, max_iter: int = 20) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    one_dim = arr.ndim == 1
    if one_dim:
        arr = arr[:, None]
    res = arr.copy()
    G = np.asarray(groups)
    if G.ndim == 1:
        G = G[:, None]
    for _ in range(max_iter):
        old = res.copy()
        for j in range(G.shape[1]):
            labels, inv = np.unique(G[:, j], return_inverse=True)
            sums = np.zeros((len(labels), res.shape[1]))
            counts = np.bincount(inv).astype(float)
            np.add.at(sums, inv, res)
            means = sums / counts[:, None]
            for start in range(0, len(res), 8192):
                stop = min(start + 8192, len(res))
                res[start:stop] -= means[inv[start:stop]]
        if np.linalg.norm(res - old) / (np.linalg.norm(old) + 1e-12) < 1e-10:
            break
    return res[:, 0] if one_dim else res


def field_columns() -> list[str]:
    heat = [f"heat30_{pos}_m{month:02d}" for month in MONTHS for pos in STENCIL_ORDER]
    ppt = [f"pptin_{pos}_m{month:02d}" for month in MONTHS for pos in STENCIL_ORDER]
    return heat + ppt


def residualize(panel: pd.DataFrame, cols: list[str], fe: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if fe == "county_year":
        groups = panel[["county_fips", "year"]].astype(str).to_numpy()
    elif fe == "county_stateyear":
        g = panel[["county_fips"]].astype(str).copy()
        g["state_year"] = panel["state_fips"].astype(str) + "_" + panel["year"].astype(str)
        groups = g.to_numpy()
    else:
        raise ValueError(fe)
    y = demean_by_group(panel["log_yield"].to_numpy(float), groups)
    s_raw = demean_by_group(panel[cols].to_numpy(float), groups)
    sd = s_raw.std(axis=0, ddof=1)
    valid = np.isfinite(sd) & (sd > 1e-10)
    return y, s_raw[:, valid], sd[valid], valid


def estimate_supported(y: np.ndarray, s_raw: np.ndarray, cutoff: float) -> dict[str, object]:
    s_mean = s_raw.mean(axis=0)
    s_sd = s_raw.std(axis=0, ddof=1)
    if np.any(~np.isfinite(s_sd)) or np.any(s_sd <= 1e-10):
        raise ValueError("field column has zero residual variation in this sample")
    z = (s_raw - s_mean) / s_sd
    _, singular_values, vt = np.linalg.svd(z, full_matrices=False)
    ratios = singular_values / singular_values[0]
    rank = int(max(1, np.sum(ratios >= cutoff)))
    basis = vt[:rank].T
    x = z @ basis
    theta = np.linalg.lstsq(x, y, rcond=None)[0]
    gamma_z = basis @ theta
    gamma_raw = gamma_z / s_sd
    resid = y - z @ gamma_z
    return {
        "gamma_raw": gamma_raw,
        "gamma_z": gamma_z,
        "resid": resid,
        "singular_values": singular_values,
        "ratios": ratios,
        "vt": vt,
        "rank": rank,
        "s_sd": s_sd,
    }


def policy_directions(cols: list[str]) -> dict[str, np.ndarray]:
    idx = {name: j for j, name in enumerate(cols)}
    out: dict[str, np.ndarray] = {}
    d = np.zeros(len(cols))
    for month in [7, 8]:
        d[idx[f"heat30_c_m{month:02d}"]] = 1.0
    out["center_jul_aug_heat_plus_1c"] = d
    d = np.zeros(len(cols))
    for month in [7, 8]:
        for pos in STENCIL_ORDER:
            d[idx[f"heat30_{pos}_m{month:02d}"]] = 1.0
    out["stencil_jul_aug_heat_plus_1c"] = d
    d = np.zeros(len(cols))
    for month in [7, 8]:
        for pos in ["nw", "n", "ne", "w", "e", "sw", "s", "se"]:
            d[idx[f"heat30_{pos}_m{month:02d}"]] = 1.0
    out["nearby_without_center_jul_aug_heat_plus_1c"] = d
    d = np.zeros(len(cols))
    for month in [7, 8]:
        for pos in ["w", "nw", "sw"]:
            d[idx[f"heat30_{pos}_m{month:02d}"]] = 1.0
    out["western_neighbor_jul_aug_heat_plus_1c"] = d
    d = np.zeros(len(cols))
    for month in MONTHS:
        d[idx[f"pptin_c_m{month:02d}"]] = 1.0 / len(MONTHS)
    out["center_growing_precip_plus_1in"] = d
    return out


def scalar_weights(cols: list[str]) -> dict[str, np.ndarray]:
    idx = {name: j for j, name in enumerate(cols)}
    out: dict[str, np.ndarray] = {}
    w = np.zeros(len(cols))
    for month in [7, 8]:
        w[idx[f"heat30_c_m{month:02d}"]] = 0.5
    out["center_jul_aug_heat"] = w
    w = np.zeros(len(cols))
    for month in MONTHS:
        w[idx[f"heat30_c_m{month:02d}"]] = 1.0 / len(MONTHS)
    out["center_growing_heat"] = w
    w = np.zeros(len(cols))
    for month in MONTHS:
        w[idx[f"pptin_c_m{month:02d}"]] = 1.0
    out["center_growing_precip"] = w
    return out


def project_share(vt: np.ndarray, rank: int, sd: np.ndarray, d_raw: np.ndarray) -> tuple[float, np.ndarray]:
    d_z = d_raw / sd
    basis = vt[:rank].T
    proj_z = basis @ (basis.T @ d_z)
    share = float(np.linalg.norm(proj_z) / (np.linalg.norm(d_z) + 1e-12))
    return share, proj_z * sd


def scalar_effect(y: np.ndarray, s_raw: np.ndarray, w_raw: np.ndarray, d_raw: np.ndarray) -> tuple[float, float]:
    x = s_raw @ w_raw
    x = x - x.mean()
    denom = float(x @ x)
    if denom <= 0:
        return math.nan, math.nan
    beta = float(x @ y / denom)
    return beta * float(w_raw @ d_raw), beta
