#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import null_space


def build_context(
    panel: pd.DataFrame,
    controls: np.ndarray,
    score_columns: list[str],
    direction: np.ndarray,
    *,
    core,
    fe_groups: Callable,
    fit_score_model: Callable,
    target_loading: Callable,
    fe: str = "county_stateyear",
    trends: bool = False,
    residualize_with_trends: Callable | None = None,
) -> dict[str, object]:
    controls = np.asarray(controls, dtype=float)
    if controls.ndim == 1:
        controls = controls[:, None]
    if controls.size == 0:
        controls = np.empty((len(panel), 0))
    matrix = np.column_stack(
        [panel["log_yield"].to_numpy(float), panel[score_columns].to_numpy(float), controls]
    )
    if not np.isfinite(matrix).all():
        raise ValueError("The inference matrix contains missing or nonfinite values.")
    if trends:
        if residualize_with_trends is None:
            raise ValueError("Trend residualizer is required for a trend specification.")
        residual = residualize_with_trends(matrix, panel)
    else:
        residual = core.demean_by_group(matrix, fe_groups(panel, fe), max_iter=80)
    k_scores = len(score_columns)
    y_fe = residual[:, 0]
    scores_fe = residual[:, 1 : 1 + k_scores]
    controls_fe = residual[:, 1 + k_scores :]
    if controls_fe.shape[1]:
        control_sd = controls_fe.std(axis=0, ddof=1)
        controls_fe = controls_fe[:, np.isfinite(control_sd) & (control_sd > 1e-10)]
    combined = np.column_stack([y_fe, scores_fe])
    if controls_fe.shape[1]:
        combined -= controls_fe @ np.linalg.lstsq(controls_fe, combined, rcond=None)[0]
    fit = fit_score_model(combined[:, 0], combined[:, 1:], adjustment_rank=controls_fe.shape[1])
    loading, support_ratio = target_loading(fit, direction)
    score_design = np.asarray(fit["design"], dtype=float)
    x = np.column_stack([controls_fe, score_design])
    beta = np.linalg.lstsq(x, y_fe, rcond=None)[0]
    residual_model = y_fe - x @ beta
    contrast = np.r_[np.zeros(controls_fe.shape[1]), loading]
    inverse_xx = np.linalg.inv(x.T @ x)
    estimate = float(contrast @ beta)
    if not np.allclose(residual_model, np.asarray(fit["residual"]), atol=2e-10, rtol=2e-10):
        raise AssertionError("Full and FWL residuals do not agree.")
    return {
        "panel": panel,
        "fit": fit,
        "x": x,
        "y": y_fe,
        "beta": beta,
        "residual": residual_model,
        "contrast": contrast,
        "inverse_xx": inverse_xx,
        "estimate": estimate,
        "support_ratio": float(np.clip(support_ratio, 0.0, 1.0)),
        "control_rank": int(controls_fe.shape[1]),
        "score_rank": int(fit["rank"]),
        "model_rank_after_fe": int(x.shape[1]),
    }


def absorbed_fe_rank(panel: pd.DataFrame, fe: str = "county_stateyear") -> int:
    if fe == "county_year":
        left = pd.Categorical(panel["county_fips"].astype(str))
        right = pd.Categorical(panel["year"].astype(str))
    elif fe == "county_stateyear":
        left = pd.Categorical(panel["county_fips"].astype(str))
        right = pd.Categorical(panel["state_fips"].astype(str) + "_" + panel["year"].astype(str))
    else:
        raise ValueError(fe)
    n_left = len(left.categories)
    n_right = len(right.categories)
    parent = np.arange(n_left + n_right)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(first: int, second: int) -> None:
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    for first, second in zip(left.codes, right.codes):
        union(int(first), n_left + int(second))
    components = len({find(index) for index in range(len(parent))})
    return int(n_left + n_right - components)


def cr1s_result(context: dict[str, object], clusters: np.ndarray, *, full_fe_rank: int = 0) -> dict[str, float]:
    x = np.asarray(context["x"], dtype=float)
    residual = np.asarray(context["residual"], dtype=float)
    contrast = np.asarray(context["contrast"], dtype=float)
    inverse_xx = np.asarray(context["inverse_xx"], dtype=float)
    labels = np.unique(clusters)
    scores = np.column_stack([x[clusters == label].T @ residual[clusters == label] for label in labels])
    n = len(x)
    p = x.shape[1] + int(full_fe_rank)
    groups = len(labels)
    correction = (groups / (groups - 1.0)) * ((n - 1.0) / (n - p))
    covariance = inverse_xx @ (correction * scores @ scores.T) @ inverse_xx
    standard_error = math.sqrt(max(float(contrast @ covariance @ contrast), 0.0))
    critical = float(stats.t.ppf(0.975, groups - 1))
    estimate = float(context["estimate"])
    t_stat = estimate / standard_error
    return {
        "se": standard_error,
        "df": float(groups - 1),
        "p_value": float(2 * stats.t.sf(abs(t_stat), groups - 1)),
        "ci_low": estimate - critical * standard_error,
        "ci_high": estimate + critical * standard_error,
        "correction": float(correction),
        "parameter_count": int(p),
    }


def _cr2_adjust_apply(x_cluster: np.ndarray, inverse_cholesky: np.ndarray, value: np.ndarray) -> np.ndarray:
    low_rank = x_cluster @ inverse_cholesky
    eigenvalues, eigenvectors = np.linalg.eigh(low_rank.T @ low_rank)
    keep = eigenvalues > 1e-12
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]
    if eigenvalues.size == 0:
        return np.asarray(value, dtype=float)
    if float(np.max(eigenvalues)) >= 1.0 - 1e-10:
        raise np.linalg.LinAlgError("A cluster leverage eigenvalue is numerically one.")
    factors = ((1.0 - eigenvalues) ** -0.5 - 1.0) / eigenvalues
    value_array = np.asarray(value, dtype=float)
    return value_array + low_rank @ eigenvectors @ (
        factors[:, None] * (eigenvectors.T @ (low_rank.T @ value_array))
        if value_array.ndim == 2
        else factors * (eigenvectors.T @ (low_rank.T @ value_array))
    )


def cr2_satterthwaite(context: dict[str, object], clusters: np.ndarray) -> dict[str, float]:
    x = np.asarray(context["x"], dtype=float)
    residual = np.asarray(context["residual"], dtype=float)
    contrast = np.asarray(context["contrast"], dtype=float)
    inverse_xx = np.asarray(context["inverse_xx"], dtype=float)
    inverse_cholesky = np.linalg.cholesky(inverse_xx)
    labels = np.unique(clusters)
    adjusted_scores = []
    g_norms = []
    h_rows = []
    maximum_cluster_leverage_eigenvalue = 0.0
    minimum_leave_one_cluster_rank = x.shape[1]
    inverse_contrast = inverse_xx @ contrast
    for label in labels:
        mask = clusters == label
        x_cluster = x[mask]
        residual_cluster = residual[mask]
        low_rank = x_cluster @ inverse_cholesky
        leverage_eigenvalues = np.linalg.eigvalsh(low_rank.T @ low_rank)
        if leverage_eigenvalues.size:
            maximum_cluster_leverage_eigenvalue = max(
                maximum_cluster_leverage_eigenvalue,
                float(np.max(leverage_eigenvalues)),
            )
        leave_one_rank = int(np.linalg.matrix_rank(x[~mask]))
        minimum_leave_one_cluster_rank = min(minimum_leave_one_cluster_rank, leave_one_rank)
        if leave_one_rank != x.shape[1]:
            raise np.linalg.LinAlgError("The absorbed design loses rank after deleting a cluster.")
        adjusted_residual = _cr2_adjust_apply(x_cluster, inverse_cholesky, residual_cluster)
        adjusted_scores.append(x_cluster.T @ adjusted_residual)
        g_vector = _cr2_adjust_apply(x_cluster, inverse_cholesky, x_cluster @ inverse_contrast)
        g_norms.append(float(g_vector @ g_vector))
        h_rows.append(g_vector @ x_cluster @ inverse_cholesky)
    score_matrix = np.column_stack(adjusted_scores)
    covariance = inverse_xx @ (score_matrix @ score_matrix.T) @ inverse_xx
    standard_error = math.sqrt(max(float(contrast @ covariance @ contrast), 0.0))
    h_matrix = np.vstack(h_rows)
    p_matrix = np.diag(g_norms) - h_matrix @ h_matrix.T
    p_matrix = (p_matrix + p_matrix.T) / 2.0
    denominator = float(np.sum(p_matrix * p_matrix))
    degrees_freedom = float(np.trace(p_matrix) ** 2 / denominator)
    estimate = float(context["estimate"])
    t_stat = estimate / standard_error
    critical = float(stats.t.ppf(0.975, degrees_freedom))
    return {
        "se": standard_error,
        "df": degrees_freedom,
        "p_value": float(2 * stats.t.sf(abs(t_stat), degrees_freedom)),
        "ci_low": estimate - critical * standard_error,
        "ci_high": estimate + critical * standard_error,
        "t_stat": t_stat,
        "minimum_p_eigenvalue": float(np.min(np.linalg.eigvalsh(p_matrix))),
        "maximum_cluster_leverage_eigenvalue": maximum_cluster_leverage_eigenvalue,
        "minimum_cluster_leverage_margin": 1.0 - maximum_cluster_leverage_eigenvalue,
        "minimum_leave_one_cluster_rank": minimum_leave_one_cluster_rank,
        "model_rank_after_fe": x.shape[1],
    }


def cluster_jackknife_result(estimate: float, leave_one_estimates: np.ndarray) -> dict[str, float]:
    values = np.asarray(leave_one_estimates, dtype=float)
    groups = len(values)
    center = float(np.mean(values))
    variance = float((groups - 1.0) / groups * np.sum((values - center) ** 2))
    standard_error = math.sqrt(max(variance, 0.0))
    critical = float(stats.t.ppf(0.975, groups - 1))
    t_stat = estimate / standard_error
    return {
        "se": standard_error,
        "df": float(groups - 1),
        "p_value": float(2 * stats.t.sf(abs(t_stat), groups - 1)),
        "ci_low": estimate - critical * standard_error,
        "ci_high": estimate + critical * standard_error,
        "leave_one_mean": center,
        "leave_one_minimum": float(np.min(values)),
        "leave_one_maximum": float(np.max(values)),
    }


def _target_reparameterization(x: np.ndarray, contrast: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(contrast))
    first = contrast / norm
    nuisance = null_space(first[None, :])
    return np.ascontiguousarray(np.column_stack([x @ first / norm, x @ nuisance]), dtype=float)


def wild_cluster_restricted(
    context: dict[str, object],
    clusters: np.ndarray,
    *,
    draws: int = 9999,
    seed: int = 2026073601,
) -> pd.DataFrame:
    x_original = np.asarray(context["x"], dtype=float)
    y = np.asarray(context["y"], dtype=float)
    contrast = np.asarray(context["contrast"], dtype=float)
    x = _target_reparameterization(x_original, contrast)
    labels, cluster_codes = np.unique(clusters, return_inverse=True)
    groups = len(labels)
    n, k = x.shape
    xtx = x.T @ x
    inverse_xx = np.linalg.inv(xtx)
    xty = x.T @ y
    beta = inverse_xx @ xty
    residual = y - x @ beta
    xgxg = []
    xgy = []
    for group in range(groups):
        mask = cluster_codes == group
        x_group = x[mask]
        y_group = y[mask]
        xgxg.append(x_group.T @ x_group)
        xgy.append(x_group.T @ y_group)
    x1 = x[:, 1:]
    x1tx1 = x1.T @ x1
    x1ty = x1.T @ y
    restricted_jackknife_scores = []
    for group in range(groups):
        mask = cluster_codes == group
        x_group = x[mask]
        x1_group = x1[mask]
        y_group = y[mask]
        beta_nuisance = np.linalg.pinv(x1tx1 - x1_group.T @ x1_group) @ (x1ty - x1_group.T @ y_group)
        restricted_jackknife_scores.append(x_group.T @ (y_group - x1_group @ beta_nuisance))
    score_matrix = np.column_stack(restricted_jackknife_scores)
    rng = np.random.default_rng(seed)
    weights = rng.choice(np.array([-1.0, 1.0]), size=(groups, draws), replace=True)
    test_row = np.r_[1.0, np.zeros(k - 1)]
    cluster_contrasts = test_row @ inverse_xx @ score_matrix
    numerator = cluster_contrasts @ weights
    h_matrix = np.empty((groups, groups))
    for first_group in range(groups):
        for second_group in range(groups):
            h_matrix[first_group, second_group] = (
                test_row
                @ inverse_xx
                @ xgxg[first_group]
                @ inverse_xx
                @ score_matrix[:, second_group]
            )
    z_values = cluster_contrasts[:, None] * weights - h_matrix @ weights
    crv1_scale = groups / (groups - 1.0)
    denominator_31 = crv1_scale * np.sum(z_values * z_values, axis=0)
    t_boot_31 = numerator / np.sqrt(denominator_31)
    unrestricted_scores = np.column_stack(
        [x[cluster_codes == group].T @ residual[cluster_codes == group] for group in range(groups)]
    )
    crv1_covariance = inverse_xx @ (crv1_scale * unrestricted_scores @ unrestricted_scores.T) @ inverse_xx
    se_31 = math.sqrt(max(float(crv1_covariance[0, 0]), 0.0))
    t_obs_31 = float(beta[0] / se_31)
    total_scores = score_matrix @ weights
    delta_full = inverse_xx @ total_scores
    denominator_33 = np.zeros(draws)
    beta_leave = []
    for group in range(groups):
        inverse_leave = np.linalg.pinv(xtx - xgxg[group])
        delta_leave = inverse_leave @ (total_scores - score_matrix[:, group, None] * weights[group])
        denominator_33 += (delta_leave[0] - delta_full[0]) ** 2
        beta_leave.append(inverse_leave @ (xty - xgy[group]))
    crv3_scale = (groups - 1.0) / groups
    denominator_33 *= crv3_scale
    t_boot_33 = numerator / np.sqrt(denominator_33)
    beta_leave_array = np.vstack(beta_leave)
    se_33 = math.sqrt(float(crv3_scale * np.sum((beta_leave_array[:, 0] - beta[0]) ** 2)))
    t_obs_33 = float(beta[0] / se_33)
    rows = []
    for method, observed, bootstrap, standard_error in [
        ("WCR31", t_obs_31, t_boot_31, se_31),
        ("WCR33", t_obs_33, t_boot_33, se_33),
    ]:
        finite = np.isfinite(bootstrap)
        if not np.all(finite):
            raise FloatingPointError(
                f"{method} produced {int((~finite).sum())} nonfinite bootstrap draws."
            )
        values = bootstrap
        p_value = float((1 + np.sum(np.abs(values) >= abs(observed))) / (len(values) + 1.0))
        rows.append(
            {
                "method": method,
                "se": standard_error,
                "t_stat": observed,
                "p_value": p_value,
                "draws": int(len(values)),
                "seed": int(seed),
                "failed_draws": int(draws - len(values)),
                "t_boot_p025": float(np.percentile(values, 2.5)),
                "t_boot_p975": float(np.percentile(values, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def spatiotemporal_hac(
    context: dict[str, object],
    clusters_panel: pd.DataFrame,
    centroids_path: Path,
    spatial_cutoffs: tuple[int, ...] = (250, 500, 750),
    temporal_lags: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    panel = clusters_panel
    x = np.asarray(context["x"], dtype=float)
    residual = np.asarray(context["residual"], dtype=float)
    contrast = np.asarray(context["contrast"], dtype=float)
    inverse_xx = np.asarray(context["inverse_xx"], dtype=float)
    estimate = float(context["estimate"])
    influence = (x @ (inverse_xx @ contrast)) * residual
    centroids = pd.read_csv(centroids_path, dtype={"county_fips": str})
    counties = np.array(sorted(panel["county_fips"].astype(str).unique()))
    centroid_rows = centroids.set_index("county_fips").loc[counties]
    latitude = np.deg2rad(centroid_rows["lat"].to_numpy(float))
    longitude = np.deg2rad(centroid_rows["lon"].to_numpy(float))
    delta_latitude = latitude[:, None] - latitude[None, :]
    delta_longitude = longitude[:, None] - longitude[None, :]
    haversine = (
        np.sin(delta_latitude / 2.0) ** 2
        + np.cos(latitude[:, None]) * np.cos(latitude[None, :]) * np.sin(delta_longitude / 2.0) ** 2
    )
    distance = 12742.0 * np.arcsin(np.sqrt(np.minimum(haversine, 1.0)))
    years = np.array(sorted(panel["year"].unique()))
    county_index = {county: index for index, county in enumerate(counties)}
    year_index = {year: index for index, year in enumerate(years)}
    influence_grid = np.zeros((len(counties), len(years)))
    for county, year, value in zip(panel["county_fips"].astype(str), panel["year"], influence):
        influence_grid[county_index[county], year_index[year]] += value
    year_distance = np.abs(years[:, None] - years[None, :])
    rows = []
    for spatial_cutoff in spatial_cutoffs:
        spatial_weights = np.maximum(0.0, 1.0 - distance / spatial_cutoff)
        spatial_weights[distance >= spatial_cutoff] = 0.0
        covariance_by_year = influence_grid.T @ spatial_weights @ influence_grid
        for temporal_lag in temporal_lags:
            temporal_weights = np.maximum(0.0, 1.0 - year_distance / (temporal_lag + 1.0))
            temporal_weights[year_distance > temporal_lag] = 0.0
            variance = float(np.sum(covariance_by_year * temporal_weights))
            standard_error = math.sqrt(max(variance, 0.0))
            rows.append(
                {
                    "method": "Spatiotemporal HAC",
                    "spatial_cutoff_km": int(spatial_cutoff),
                    "temporal_lag_years": int(temporal_lag),
                    "estimate": estimate,
                    "se": standard_error,
                    "ci_low": estimate - 1.96 * standard_error,
                    "ci_high": estimate + 1.96 * standard_error,
                }
            )
    return pd.DataFrame(rows)


def _group_loading_shares(loadings: np.ndarray, labels: pd.Series) -> tuple[float, float, float]:
    frame = pd.DataFrame(
        {
            "group": labels.astype(str).to_numpy(),
            "loading_sq": np.asarray(loadings, dtype=float) ** 2,
        }
    )
    shares = (
        frame.groupby("group", sort=False)["loading_sq"]
        .sum()
        .sort_values(ascending=False)
        .to_numpy(float)
    )
    total = float(np.sum(shares))
    if total <= 0:
        return 0.0, 0.0, 0.0
    shares /= total
    return (
        float(shares[0]),
        float(np.sum(shares[: min(3, len(shares))])),
        float(np.sum(shares[: min(5, len(shares))])),
    )


def target_scale_diagnostics(
    context: dict[str, object],
    panel: pd.DataFrame,
    score_columns: list[str],
    first_month: int,
    second_month: int,
    *,
    control_name: str,
    core,
    fe_groups: Callable,
) -> dict[str, float | int]:
    first_name = f"so_outside_ring_m{first_month:02d}"
    second_name = f"so_outside_ring_m{second_month:02d}"
    target_sum = panel[first_name].to_numpy(float) + panel[second_name].to_numpy(float)
    target_difference = panel[first_name].to_numpy(float) - panel[second_name].to_numpy(float)
    nuisance_columns = [name for name in score_columns if name not in {first_name, second_name}]
    nuisance = np.column_stack(
        [target_difference, panel[nuisance_columns].to_numpy(float), panel[control_name].to_numpy(float)]
    )
    matrix = np.column_stack([target_sum, nuisance])
    residual = core.demean_by_group(matrix, fe_groups(panel, "county_stateyear"), max_iter=80)
    residual_target = residual[:, 0]
    residual_nuisance = residual[:, 1:]
    residual_target -= residual_nuisance @ np.linalg.lstsq(residual_nuisance, residual_target, rcond=None)[0]
    estimate = float(context["estimate"])
    conditional_sd = float(np.std(residual_target, ddof=1))
    conditional_iqr = float(np.percentile(residual_target, 75) - np.percentile(residual_target, 25))
    conditional_p90_p10 = float(np.percentile(residual_target, 90) - np.percentile(residual_target, 10))
    information = np.asarray(context["x"]) @ (
        np.asarray(context["inverse_xx"]) @ np.asarray(context["contrast"])
    )
    information_share = information**2 / np.sum(information**2)
    state_largest, state_top3, state_top5 = _group_loading_shares(
        information, panel["state_fips"]
    )
    county_largest, county_top3, county_top5 = _group_loading_shares(
        information, panel["county_fips"]
    )
    positive = target_sum > 0
    raw_sum_sd = float(np.std(target_sum, ddof=1))
    raw_average_sd = float(np.std(target_sum / 2.0, ddof=1))
    conditional_average = residual_target / 2.0
    county_scale = pd.DataFrame(
        {
            "county_fips": panel["county_fips"].astype(str).to_numpy(),
            "raw_average": target_sum / 2.0,
            "conditional_average": conditional_average,
        }
    )
    county_scale = county_scale.groupby("county_fips", sort=False).agg(
        observations=("raw_average", "size"),
        raw_average_sd=("raw_average", "std"),
        conditional_average_sd=("conditional_average", "std"),
    )
    county_scale = county_scale.dropna(
        subset=["raw_average_sd", "conditional_average_sd"]
    )
    if county_scale.empty:
        raise ValueError("County-specific scale diagnostics require at least two observations per county.")
    median_county_raw_sd = float(county_scale["raw_average_sd"].median())
    median_county_conditional_sd = float(county_scale["conditional_average_sd"].median())
    return {
        "raw_sum_sd": raw_sum_sd,
        "raw_average_sd": raw_average_sd,
        "raw_one_sd_percent": float(100 * (np.exp(estimate * raw_sum_sd) - 1.0)),
        "county_scale_count": int(len(county_scale)),
        "median_county_observations": float(county_scale["observations"].median()),
        "median_county_raw_average_sd": median_county_raw_sd,
        "median_county_raw_sd_percent": float(
            100 * (np.exp(2.0 * estimate * median_county_raw_sd) - 1.0)
        ),
        "median_county_conditional_average_sd": median_county_conditional_sd,
        "median_county_conditional_sd_percent": float(
            100 * (np.exp(2.0 * estimate * median_county_conditional_sd) - 1.0)
        ),
        "positive_share": float(np.mean(positive)),
        "positive_states": int(panel.loc[positive, "state_fips"].nunique()),
        "positive_years": int(panel.loc[positive, "year"].nunique()),
        "conditional_sum_sd": conditional_sd,
        "conditional_sum_iqr": conditional_iqr,
        "conditional_sum_p90_p10": conditional_p90_p10,
        "conditional_average_sd": conditional_sd / 2.0,
        "conditional_average_max": float(np.max(conditional_average)),
        "conditional_average_min": float(np.min(conditional_average)),
        "conditional_average_ge_one_count": int(np.sum(conditional_average >= 1.0)),
        "conditional_average_ge_one_share": float(np.mean(conditional_average >= 1.0)),
        "conditional_one_sd_log": estimate * conditional_sd,
        "conditional_one_sd_percent": float(100 * (np.exp(estimate * conditional_sd) - 1.0)),
        "conditional_iqr_percent": float(100 * (np.exp(estimate * conditional_iqr) - 1.0)),
        "conditional_p90_p10_percent": float(100 * (np.exp(estimate * conditional_p90_p10) - 1.0)),
        "headline_residual_sd_units": float(1.0 / conditional_sd),
        "one_c_average_conditional_sd_units": float(2.0 / conditional_sd),
        "one_c_average_percent": float(100 * (np.exp(2.0 * estimate) - 1.0)),
        "largest_information_share": float(np.max(information_share)),
        "top10_information_share": float(np.sum(np.sort(information_share)[-10:])),
        "largest_state_information_share": state_largest,
        "top3_state_information_share": state_top3,
        "top5_state_information_share": state_top5,
        "largest_county_information_share": county_largest,
        "top3_county_information_share": county_top3,
        "top5_county_information_share": county_top5,
        "plus_half_each_percent": float(100 * (np.exp(estimate) - 1.0)),
        "plus_one_each_percent": float(100 * (np.exp(2.0 * estimate) - 1.0)),
    }


def validate_cr2_adjustment(seed: int = 2026073602) -> float:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(18, 5))
    x /= 8.0
    inverse_xx = np.linalg.inv(np.eye(5) + x.T @ x)
    inverse_cholesky = np.linalg.cholesky(inverse_xx)
    value = rng.normal(size=18)
    low_rank = _cr2_adjust_apply(x, inverse_cholesky, value)
    hat = x @ inverse_xx @ x.T
    eigenvalues, eigenvectors = np.linalg.eigh(np.eye(len(x)) - hat)
    direct = eigenvectors @ ((eigenvalues ** -0.5) * (eigenvectors.T @ value))
    error = float(np.max(np.abs(low_rank - direct)))
    if error > 2e-10:
        raise AssertionError(f"CR2 low-rank adjustment failed its direct check: {error}")
    return error
