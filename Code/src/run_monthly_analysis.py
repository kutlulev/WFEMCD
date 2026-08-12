#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans

MONTHS = list(range(4, 10))
PATTERNS = ["outside_ring", "border_vs_interior", "west_minus_east", "south_minus_north"]
BASELINE_MULTIPLIER_SEED = 2026072801


SCORE_COLUMNS = [f"so_{p}_m{m:02d}" for m in MONTHS for p in PATTERNS]


def find_replication_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "replication"
        if (candidate / "Cleaned_Data" / "processed").is_dir():
            return candidate
        if (parent / "Cleaned_Data" / "processed").is_dir():
            return parent
    raise FileNotFoundError("Could not locate the replication package root.")


REPLICATION_ROOT = find_replication_root()
PROCESSED = REPLICATION_ROOT / "Cleaned_Data" / "processed"
INTERMEDIATE = REPLICATION_ROOT / "Cleaned_Data" / "intermediate"
OUTPUT = REPLICATION_ROOT / "Work" / "Monthly"
sys.path.insert(0, str(REPLICATION_ROOT / "Code" / "src"))
import estimation_core as core  # noqa: E402
import inference_tools as tools  # noqa: E402


def read_processed(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / name, dtype={"county_fips": str, "state_fips": str})


def merge_area_heat(panel: pd.DataFrame) -> pd.DataFrame:
    area = read_processed("corn_prism_area_overlap_panel.csv")
    heat = [f"overlap_heat30_m{m:02d}" for m in MONTHS]
    precip = [f"overlap_pptin_m{m:02d}" for m in MONTHS]
    work = panel.merge(area[["county_fips", "year", *heat, *precip]], on=["county_fips", "year"], how="inner")
    work["area_heat_jul_aug"] = work[["overlap_heat30_m07", "overlap_heat30_m08"]].mean(axis=1)
    work["area_growing_precip"] = work[precip].sum(axis=1)
    return work.sort_values(["county_fips", "year"]).reset_index(drop=True)


def target(pattern: str, months: list[int], weights: list[float] | None = None) -> np.ndarray:
    weights = weights or [1.0 / len(months)] * len(months)
    index = {name: j for j, name in enumerate(SCORE_COLUMNS)}
    direction = np.zeros(len(SCORE_COLUMNS))
    for month, weight in zip(months, weights):
        direction[index[f"so_{pattern}_m{month:02d}"]] = weight
    return direction


def fe_groups(panel: pd.DataFrame, fe: str) -> np.ndarray:
    groups = panel[["county_fips"]].astype(str).copy()
    if fe == "county_stateyear":
        groups["time"] = panel["state_fips"].astype(str) + "_" + panel["year"].astype(str)
    elif fe == "county_year":
        groups["time"] = panel["year"].astype(str)
    else:
        raise ValueError(fe)
    return groups.to_numpy()


def residualize_with_trends(matrix: np.ndarray, panel: pd.DataFrame) -> np.ndarray:
    groups = fe_groups(panel, "county_stateyear")
    county = panel["county_fips"].astype(str).to_numpy()
    years = panel["year"].to_numpy(float)
    labels, inverse = np.unique(county, return_inverse=True)
    centered_year = years.copy()
    for j in range(len(labels)):
        mask = inverse == j
        centered_year[mask] = years[mask] - years[mask].mean()
    residual = matrix.copy()
    for _ in range(80):
        previous = residual.copy()
        residual = core.demean_by_group(residual, groups, max_iter=5)
        for j in range(len(labels)):
            mask = inverse == j
            time = centered_year[mask]
            denominator = float(time @ time)
            if denominator > 1e-12:
                slope = (time[:, None] * residual[mask]).sum(axis=0) / denominator
                residual[mask] -= time[:, None] * slope
        if np.linalg.norm(residual - previous) / (np.linalg.norm(previous) + 1e-12) < 1e-9:
            break
    return residual


def partial_design(panel: pd.DataFrame, controls: np.ndarray, fe: str = "county_stateyear", trends: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    controls = np.asarray(controls, dtype=float)
    if controls.ndim == 1:
        controls = controls[:, None]
    if controls.size == 0:
        controls = np.empty((len(panel), 0))
    matrix = np.column_stack([panel["log_yield"].to_numpy(float), panel[SCORE_COLUMNS].to_numpy(float), controls])
    if not np.isfinite(matrix).all():
        raise ValueError("The estimation matrix contains missing or nonfinite values.")
    residual = residualize_with_trends(matrix, panel) if trends else core.demean_by_group(matrix, fe_groups(panel, fe), max_iter=80)
    y = residual[:, 0]
    scores = residual[:, 1 : 1 + len(SCORE_COLUMNS)]
    c = residual[:, 1 + len(SCORE_COLUMNS) :]
    if c.shape[1]:
        sd = c.std(axis=0, ddof=1)
        c = c[:, np.isfinite(sd) & (sd > 1e-10)]
        if c.shape[1]:
            combined = np.column_stack([y, scores])
            coefficient = np.linalg.lstsq(c, combined, rcond=None)[0]
            combined -= c @ coefficient
            y, scores = combined[:, 0], combined[:, 1:]
    return y, scores, int(c.shape[1])


def fit_score_model(y: np.ndarray, scores: np.ndarray, adjustment_rank: int = 0) -> dict[str, object]:
    sd = scores.std(axis=0, ddof=1)
    if np.any(~np.isfinite(sd) | (sd <= 1e-10)):
        raise ValueError("A requested monthly score has no residual variation.")
    standardized = scores / sd
    _, singular_values, vt = np.linalg.svd(standardized, full_matrices=False)
    tolerance = singular_values[0] * max(standardized.shape) * np.finfo(float).eps
    rank = int(np.sum(singular_values > tolerance))
    basis = vt[:rank].T
    design = standardized @ basis
    coefficient = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficient
    return {"sd": sd, "singular_values": singular_values, "ratios": singular_values / singular_values[0], "rank": rank, "basis": basis, "design": design, "coefficient": coefficient, "residual": residual, "inverse_xx": np.linalg.inv(design.T @ design), "adjustment_rank": int(adjustment_rank), "tolerance": float(tolerance), "vt": vt}


def target_loading(fit: dict[str, object], direction: np.ndarray) -> tuple[np.ndarray, float]:
    standardized_target = direction / np.asarray(fit["sd"], dtype=float)
    basis = np.asarray(fit["basis"], dtype=float)
    projected = basis @ (basis.T @ standardized_target)
    ratio = float(np.clip(np.linalg.norm(projected) / max(np.linalg.norm(standardized_target), 1e-15), 0.0, 1.0))
    return basis.T @ standardized_target, ratio


def cluster_components(fit: dict[str, object], clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    design = np.asarray(fit["design"], dtype=float)
    residual = np.asarray(fit["residual"], dtype=float)
    labels = np.array(sorted(pd.Series(clusters).astype(str).unique()))
    score_matrix = np.column_stack([design[clusters == label].T @ residual[clusters == label] for label in labels])
    n, k, g = design.shape[0], design.shape[1], len(labels)
    parameter_count = k + int(fit.get("adjustment_rank", 0))
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - parameter_count)) if g > 1 and n > parameter_count else 1.0
    meat = correction * score_matrix @ score_matrix.T
    return score_matrix, meat, correction


def summarize_direction(fit: dict[str, object], direction: np.ndarray, clusters: np.ndarray, reps: int, seed: int) -> dict[str, float | int]:
    loading, support_ratio = target_loading(fit, direction)
    coefficient = np.asarray(fit["coefficient"], dtype=float)
    inverse_xx = np.asarray(fit["inverse_xx"], dtype=float)
    estimate = float(loading @ coefficient)
    score_matrix, meat, correction = cluster_components(fit, clusters)
    variance = float(loading @ inverse_xx @ meat @ inverse_xx @ loading)
    cluster_se = math.sqrt(max(variance, 0.0))
    groups = score_matrix.shape[1]
    t_stat = estimate / cluster_se if cluster_se > 0 else math.nan
    cluster_p = float(2 * stats.t.sf(abs(t_stat), df=groups - 1)) if np.isfinite(t_stat) else math.nan
    critical = float(stats.t.ppf(0.975, df=groups - 1))
    rng = np.random.default_rng(seed)
    multipliers = rng.choice(np.array([-1.0, 1.0]), size=(groups, reps), replace=True)
    perturbation = math.sqrt(correction) * loading @ inverse_xx @ score_matrix @ multipliers
    draws = estimate + perturbation
    multiplier_p = float((1 + np.sum(np.abs(perturbation) >= abs(estimate))) / (reps + 1.0))
    return {"estimate": estimate, "percent_effect": float(100 * (np.exp(estimate) - 1)), "cluster_se": cluster_se, "cluster_ci_low": estimate - critical * cluster_se, "cluster_ci_high": estimate + critical * cluster_se, "cluster_p": cluster_p, "multiplier_se": float(np.std(draws, ddof=1)), "multiplier_ci_low": float(np.percentile(draws, 2.5)), "multiplier_ci_high": float(np.percentile(draws, 97.5)), "multiplier_p": multiplier_p, "support_ratio": support_ratio, "support_ratio_squared": support_ratio**2, "rank": int(fit["rank"]), "field_dim": len(direction), "multiplier_reps": reps, "multiplier_seed": seed, "multiplier_failures": 0}


def evaluate(panel: pd.DataFrame, controls: np.ndarray, direction: np.ndarray, reps: int, seed: int, fe: str = "county_stateyear", trends: bool = False) -> tuple[dict[str, float | int], dict[str, object]]:
    y, scores, adjustment_rank = partial_design(panel, controls, fe=fe, trends=trends)
    fit = fit_score_model(y, scores, adjustment_rank=adjustment_rank)
    result = summarize_direction(fit, direction, panel["state_fips"].astype(str).to_numpy(), reps, seed)
    result.update({"n_obs": len(panel), "n_counties": panel["county_fips"].nunique(), "n_states": panel["state_fips"].nunique()})
    return result, fit


def restricted_cubic_spline(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    knots = np.asarray(knots, dtype=float)
    scale = max((knots[-1] - knots[0]) ** 2, 1e-12)
    columns = [x]
    for j in range(len(knots) - 2):
        first = np.maximum(x - knots[j], 0) ** 3
        penultimate = np.maximum(x - knots[-2], 0) ** 3
        last = np.maximum(x - knots[-1], 0) ** 3
        term = first - (knots[-1] - knots[j]) / (knots[-1] - knots[-2]) * penultimate + (knots[-2] - knots[j]) / (knots[-1] - knots[-2]) * last
        columns.append(term / scale)
    return np.column_stack(columns)


def spline_controls(panel: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, dict[str, list[float]]]:
    matrices, record = [], {}
    quantiles = np.array([0.05, 0.275, 0.50, 0.725, 0.95])
    for name in names:
        values = panel[name].to_numpy(float)
        positive = values[values > 0]
        knots = np.unique(np.quantile(positive, quantiles))
        if len(knots) < 5:
            knots = np.unique(np.quantile(values, quantiles))
        matrices.append(np.column_stack([restricted_cubic_spline(values, knots), (values > 0).astype(float)]))
        record[name] = [float(v) for v in knots]
    return np.column_stack(matrices), record


def year_interactions(panel: pd.DataFrame, names: list[str]) -> np.ndarray:
    years = sorted(panel["year"].astype(int).unique())
    columns = []
    for name in names:
        values = panel[name].to_numpy(float)
        values -= values.mean()
        for year in years[1:]:
            columns.append(values * (panel["year"].to_numpy(int) == year))
    return np.column_stack(columns)


def retain_cluster_supported_controls(
    panel: pd.DataFrame,
    controls: np.ndarray,
    labels: list[str],
    tolerance: float = 1e-8,
) -> tuple[np.ndarray, list[str], list[str]]:
    controls = np.asarray(controls, dtype=float)
    residual = core.demean_by_group(controls, fe_groups(panel, "county_stateyear"), max_iter=80)
    overall_norm = np.linalg.norm(residual, axis=0)
    clusters = panel["state_fips"].astype(str).to_numpy()
    support_count = np.zeros(controls.shape[1], dtype=int)
    for cluster in np.unique(clusters):
        cluster_norm = np.linalg.norm(residual[clusters == cluster], axis=0)
        relative_norm = np.divide(
            cluster_norm,
            overall_norm,
            out=np.zeros_like(overall_norm),
            where=overall_norm > 0,
        )
        support_count += relative_norm > tolerance
    keep = (overall_norm > 1e-10) & (support_count >= 2)
    retained = [label for label, use in zip(labels, keep) if use]
    omitted = [label for label, use in zip(labels, keep) if not use]
    return controls[:, keep], retained, omitted


def n4(value: float) -> str:
    return "" if not np.isfinite(value) else f"{float(value):.4f}"


def n3(value: float) -> str:
    return "" if not np.isfinite(value) else f"{float(value):.3f}"


def p3(value: float) -> str:
    if not np.isfinite(value):
        return ""
    return "$<0.001$" if float(value) < 0.001 else f"{float(value):.3f}"


def significance_marker(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.10:
        return "+"
    return ""


def estimate_with_marker(estimate: float, p_value: float) -> str:
    marker = significance_marker(p_value)
    value = n4(estimate)
    return value if not marker else "$" + value + "^{" + marker + "}$"


ROW_END = r" \\"

def ni(value: int | float) -> str:
    return str(int(value))


def write_tex(path: Path, header: list[str], rows: list[list[str]], layout: str, footer_lines: list[str] | None = None) -> None:
    lines = [f"\\begin{{tabular}}{{{layout}}}", "\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    if footer_lines:
        lines.extend(footer_lines)
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")



def write_panel_tex(
    path: Path,
    header: list[str],
    panels: list[tuple[str, list[list[str]]]],
    layout: str,
    footer_lines: list[str] | None = None,
) -> None:
    lines = [f"\\begin{{tabular}}{{{layout}}}", "\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    columns = len(header)
    for panel_index, (panel, rows) in enumerate(panels):
        if panel_index:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\textit{{{panel}}}}}" + r" \\")
        lines.extend(" & ".join(row) + r" \\" for row in rows)
    if footer_lines:
        lines.extend(footer_lines)
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")

def fit_conditional_model(
    panel: pd.DataFrame,
    months: list[int],
) -> dict[str, object]:
    global SCORE_COLUMNS
    saved_columns = list(SCORE_COLUMNS)
    try:
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in months for pattern in PATTERNS]
        controls = panel[["area_heat_jul_aug"]].to_numpy(float)
        y, scores, adjustment_rank = partial_design(panel, controls)
        fit = fit_score_model(y, scores, adjustment_rank=adjustment_rank)
    finally:
        SCORE_COLUMNS = saved_columns
    return fit

def flexible_table(
    panel: pd.DataFrame,
    reps: int,
    crop: str,
    months: list[int],
) -> tuple[pd.DataFrame, dict[str, object]]:
    global SCORE_COLUMNS
    saved_columns = list(SCORE_COLUMNS)
    try:
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in months for pattern in PATTERNS]
        avg = panel["area_heat_jul_aug"].to_numpy(float)
        july = panel["overlap_heat30_m07"].to_numpy(float)
        august = panel["overlap_heat30_m08"].to_numpy(float)
        spline_avg, knots_avg = spline_controls(panel, ["area_heat_jul_aug"])
        spline_sep, knots_sep = spline_controls(panel, ["overlap_heat30_m07", "overlap_heat30_m08"])
        specs = [
            ("linear_average", "Linear county July--August heat", avg[:, None]),
            ("linear_separate", "Separate linear July and August heat", np.column_stack([july, august])),
            ("cubic_average", "Cubic polynomial in county July--August heat", np.column_stack([avg, avg**2, avg**3])),
            ("cubic_separate", "Separate cubic polynomials in July and August heat", np.column_stack([july, july**2, july**3, august, august**2, august**3])),
            ("spline_average", "Restricted cubic spline plus positive-heat indicator", spline_avg),
            ("spline_separate", "Separate splines plus month-specific positive-heat indicators", spline_sep),
            ("spline_separate_interaction", "Separate splines, positive-heat indicators, and July--August interaction", np.column_stack([spline_sep, july * august])),
        ]
        rows = []
        for j, (variant, label, controls) in enumerate(specs):
            if variant == "linear_average":
                seed = BASELINE_MULTIPLIER_SEED if crop == "Corn" else 2026073402
            else:
                seed = 2026072801 + j + (100 if crop == "Soybean" else 0)
            row, _ = evaluate(panel, controls, target("outside_ring", [7, 8]), reps, seed)
            row.update({"crop": crop, "variant": variant, "label": label})
            rows.append(row)
        table = pd.DataFrame(rows)
    finally:
        SCORE_COLUMNS = saved_columns
    return table, {"average": knots_avg, "separate": knots_sep}


def write_flexible_comparison_table(table: pd.DataFrame) -> None:
    labels = {
        "linear_average": "Linear average",
        "linear_separate": "Separate monthly linear terms",
        "cubic_average": "Cubic average",
        "cubic_separate": "Separate monthly cubics",
        "spline_average": "Spline average",
        "spline_separate": "Separate monthly splines",
        "spline_separate_interaction": "Separate monthly splines plus interaction",
    }
    indexed = table.set_index(["crop", "variant"])
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Corn} & \multicolumn{2}{c}{Soybean} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"County-heat control & $\widehat{\tau}_{\rm avg}$ & s.e. & $\widehat{\tau}_{\rm avg}$ & s.e. \\",
        r"\midrule",
    ]
    for variant, label in labels.items():
        corn = indexed.loc[("Corn", variant)]
        soybean = indexed.loc[("Soybean", variant)]
        lines.append(
            f"{label} & {estimate_with_marker(corn['estimate'], corn['cluster_p'])} & ({n4(corn['cluster_se'])}) "
            f"& {estimate_with_marker(soybean['estimate'], soybean['cluster_p'])} & ({n4(soybean['cluster_se'])})" + ROW_END
        )
    corn_baseline = indexed.loc[("Corn", "linear_average")]
    soybean_baseline = indexed.loc[("Soybean", "linear_average")]
    lines.extend([
        r"\midrule",
        f"Full pattern-month score block & 24 scores & & 20 scores &" + ROW_END,
        r"County fixed effects & Yes & & Yes &" + ROW_END,
        r"State-year fixed effects & Yes & & Yes &" + ROW_END,
        f"Observations & {int(corn_baseline['n_obs']):,} & & {int(soybean_baseline['n_obs']):,} &" + ROW_END,
        f"Counties & {int(corn_baseline['n_counties']):,} & & {int(soybean_baseline['n_counties']):,} &" + ROW_END,
        f"States & {ni(corn_baseline['n_states'])} & & {ni(soybean_baseline['n_states'])} &" + ROW_END,
        f"Support ratio & {n3(corn_baseline['support_ratio'])} & & {n3(soybean_baseline['support_ratio'])} &" + ROW_END,
        f"Retained score rank & {ni(corn_baseline['rank'])} & & {ni(soybean_baseline['rank'])} &" + ROW_END,
        r"\bottomrule", r"\end{tabular}", ""
    ])
    (OUTPUT / "table_flexible_scalar_controls.tex").write_text("\n".join(lines), encoding="utf-8")

def robustness_table(corn: pd.DataFrame, soybean: pd.DataFrame, reps: int) -> pd.DataFrame:
    global SCORE_COLUMNS
    rows = []
    saved_columns = list(SCORE_COLUMNS)
    try:
        for crop, base_panel, months, base_seed in [
            ("Corn", corn, list(range(4, 10)), 2026072901),
            ("Soybean", soybean, list(range(5, 10)), 2026074901),
        ]:
            SCORE_COLUMNS = [
                f"so_{pattern}_m{month:02d}"
                for month in months
                for pattern in PATTERNS
            ]
            drop = base_panel.loc[base_panel["year"] != 2012].copy().reset_index(drop=True)
            specifications: list[tuple[str, str, pd.DataFrame, np.ndarray, str, bool]] = [
                ("baseline", "County and state-year fixed effects", base_panel, base_panel[["area_heat_jul_aug"]].to_numpy(float), "county_stateyear", False),
                ("county_year", "County and year fixed effects", base_panel, base_panel[["area_heat_jul_aug"]].to_numpy(float), "county_year", False),
                ("drop_2012", "Exclude 2012", drop, drop[["area_heat_jul_aug"]].to_numpy(float), "county_stateyear", False),
                ("county_trends", "Add county-specific linear trends", base_panel, base_panel[["area_heat_jul_aug"]].to_numpy(float), "county_stateyear", True),
                ("heat_precip", "Add growing-season precipitation", base_panel, base_panel[["area_heat_jul_aug", "area_growing_precip"]].to_numpy(float), "county_stateyear", False),
            ]
            for index, (variant, label, panel, controls, fixed_effects, trends) in enumerate(specifications):
                seed = BASELINE_MULTIPLIER_SEED + (1000 if crop == "Soybean" else 0) if variant == "baseline" else base_seed + index
                row, _ = evaluate(
                    panel,
                    controls,
                    target("outside_ring", [7, 8]),
                    reps,
                    seed,
                    fe=fixed_effects,
                    trends=trends,
                )
                row.update({"crop": crop, "variant": variant, "label": label})
                rows.append(row)
    finally:
        SCORE_COLUMNS = saved_columns

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "conditional_monthly_robustness.csv", index=False)
    indexed = table.set_index(["crop", "variant"])
    labels = {
        "baseline": "County and state-year fixed effects",
        "county_year": "County and year fixed effects",
        "drop_2012": "Exclude 2012",
        "county_trends": "Add county-specific linear trends",
        "heat_precip": "Add growing-season precipitation",
    }
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Corn} & \multicolumn{3}{c}{Soybean} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Specification & $\widehat{\tau}_{\rm avg}$ & s.e. & N & $\widehat{\tau}_{\rm avg}$ & s.e. & N \\",
        r"\midrule",
    ]
    for variant, label in labels.items():
        corn_row = indexed.loc[("Corn", variant)]
        soybean_row = indexed.loc[("Soybean", variant)]
        lines.append(
            f"{label} & {estimate_with_marker(corn_row['estimate'], corn_row['cluster_p'])} & ({n4(corn_row['cluster_se'])}) & {int(corn_row['n_obs']):,} "
            f"& {estimate_with_marker(soybean_row['estimate'], soybean_row['cluster_p'])} & ({n4(soybean_row['cluster_se'])}) & {int(soybean_row['n_obs']):,}" + ROW_END
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (OUTPUT / "table_conditional_monthly_robustness.tex").write_text("\n".join(lines), encoding="utf-8")
    return table


def agronomic_control_table(reps: int) -> pd.DataFrame:
    global SCORE_COLUMNS
    specifications = [
        {
            "crop": "Corn",
            "file": "corn_nass_mechanism_panel.csv",
            "months": list(range(4, 10)),
            "controls": [
                "baseline_corn_intensity",
                "baseline_jul_aug_heat",
                "baseline_growing_precip",
                "baseline_yield",
                "corn_irrigated_any",
                "corn_irrig_share",
                "soil_aws0150wta_muacres_weighted",
                "soil_aws0150wta_missing",
            ],
            "seed": 2026072906,
        },
        {
            "crop": "Soybean",
            "file": "soybean_nass_control_panel.csv",
            "months": list(range(5, 10)),
            "controls": [
                "baseline_soybean_intensity",
                "baseline_jul_aug_heat",
                "baseline_growing_precip",
                "baseline_soybean_yield",
                "baseline_soybean_yield_missing",
                "soybean_irrigated_any",
                "soybean_irrig_share",
                "soil_aws0150wta_muacres_weighted",
                "soil_aws0150wta_missing",
            ],
            "seed": 2026073906,
        },
    ]
    saved_columns = list(SCORE_COLUMNS)
    rows = []
    try:
        for specification in specifications:
            SCORE_COLUMNS = [
                f"so_{pattern}_m{month:02d}"
                for month in specification["months"]
                for pattern in PATTERNS
            ]
            panel = merge_area_heat(read_processed(specification["file"]))
            panel = panel.loc[panel["year"] >= 2005].copy().reset_index(drop=True)
            interaction_years = sorted(panel["year"].astype(int).unique())[1:]
            control_labels = ["area_heat_jul_aug"] + [
                f"{name} x {year}"
                for name in specification["controls"]
                for year in interaction_years
            ]
            raw_controls = np.column_stack(
                [
                    panel["area_heat_jul_aug"].to_numpy(float),
                    year_interactions(panel, specification["controls"]),
                ]
            )
            controls, retained_controls, omitted_controls = retain_cluster_supported_controls(
                panel,
                raw_controls,
                control_labels,
            )
            row, _ = evaluate(
                panel,
                controls,
                target("outside_ring", [7, 8]),
                reps,
                specification["seed"],
            )
            row.update(
                {
                    "crop": specification["crop"],
                    "sample_start": 2005,
                    "sample_end": 2024,
                    "score_count": len(SCORE_COLUMNS),
                    "raw_control_count": len(control_labels),
                    "retained_control_count": len(retained_controls),
                    "omitted_control_count": len(omitted_controls),
                    "omitted_controls": " | ".join(omitted_controls),
                }
            )
            rows.append(row)
    finally:
        SCORE_COLUMNS = saved_columns
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "crop_agronomic_controls.csv", index=False)
    indexed = table.set_index("crop")
    corn = indexed.loc["Corn"]
    soybean = indexed.loc["Soybean"]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Corn} & \multicolumn{2}{c}{Soybean}" + ROW_END,
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Contrast & Estimate & s.e. & Estimate & s.e." + ROW_END,
        r"\midrule",
        f"Average of July and August slopes, $\\tau_{{\\rm avg}}$ & {estimate_with_marker(corn['estimate'], corn['cluster_p'])} & ({n4(corn['cluster_se'])}) "
        f"& {estimate_with_marker(soybean['estimate'], soybean['cluster_p'])} & ({n4(soybean['cluster_se'])})" + ROW_END,
        r"\midrule",
        r"County-area July--August heat & Yes & & Yes &" + ROW_END,
        f"Full pattern-month score block & {ni(corn['score_count'])} scores & & {ni(soybean['score_count'])} scores &" + ROW_END,
        r"Agronomic variables $\times$ year indicators & Yes & & Yes &" + ROW_END,
        r"County fixed effects & Yes & & Yes &" + ROW_END,
        r"State-year fixed effects & Yes & & Yes &" + ROW_END,
        r"Sample years & 2005--2024 & & 2005--2024 &" + ROW_END,
        f"Observations & {int(corn['n_obs']):,} & & {int(soybean['n_obs']):,} &" + ROW_END,
        f"Counties & {int(corn['n_counties']):,} & & {int(soybean['n_counties']):,} &" + ROW_END,
        f"States & {ni(corn['n_states'])} & & {ni(soybean['n_states'])} &" + ROW_END,
        f"Support ratio & {n3(corn['support_ratio'])} & & {n3(soybean['support_ratio'])} &" + ROW_END,
        f"Retained score rank & {ni(corn['rank'])} & & {ni(soybean['rank'])} &" + ROW_END,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (OUTPUT / "table_crop_agronomic_controls.tex").write_text("\n".join(lines), encoding="utf-8")
    return table

def leave_one_table(corn: pd.DataFrame, soybean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    global SCORE_COLUMNS
    rows = []
    saved_columns = list(SCORE_COLUMNS)
    try:
        for crop, panel, months in [
            ("Corn", corn, list(range(4, 10))),
            ("Soybean", soybean, list(range(5, 10))),
        ]:
            SCORE_COLUMNS = [
                f"so_{pattern}_m{month:02d}"
                for month in months
                for pattern in PATTERNS
            ]
            direction = target("outside_ring", [7, 8])
            for diagnostic, column, values in [
                ("Leave one state", "state_fips", sorted(panel["state_fips"].astype(str).unique())),
                ("Leave one year", "year", sorted(panel["year"].astype(int).unique())),
            ]:
                for value in values:
                    sample = panel.loc[~panel[column].astype(str).eq(str(value))].copy().reset_index(drop=True)
                    y, scores, adjustment_rank = partial_design(sample, sample[["area_heat_jul_aug"]].to_numpy(float))
                    fit = fit_score_model(y, scores, adjustment_rank=adjustment_rank)
                    loading, ratio = target_loading(fit, direction)
                    rows.append(
                        {
                            "crop": crop,
                            "diagnostic": diagnostic,
                            "omitted": value,
                            "estimate": float(loading @ np.asarray(fit["coefficient"])),
                            "support_ratio": ratio,
                            "rank": int(fit["rank"]),
                        }
                    )
    finally:
        SCORE_COLUMNS = saved_columns

    detail = pd.DataFrame(rows)
    detail.to_csv(OUTPUT / "conditional_leave_one_detail.csv", index=False)
    summary_rows = []
    for (crop, diagnostic), group in detail.groupby(["crop", "diagnostic"], sort=False):
        estimates = group["estimate"].to_numpy(float)
        summary_rows.append(
            {
                "crop": crop,
                "diagnostic": diagnostic,
                "checks": len(estimates),
                "minimum": float(np.min(estimates)),
                "p10": float(np.percentile(estimates, 10)),
                "median": float(np.median(estimates)),
                "p90": float(np.percentile(estimates, 90)),
                "maximum": float(np.max(estimates)),
                "negative": int(np.sum(estimates < 0)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "conditional_leave_one_summary.csv", index=False)
    panels = []
    for panel_label, crop in [("Panel A: Corn", "Corn"), ("Panel B: Soybean", "Soybean")]:
        crop_rows = summary.loc[summary["crop"].eq(crop)]
        tex_rows = [
            [record["diagnostic"], ni(record["checks"]), n4(record["minimum"]), n4(record["p10"]), n4(record["median"]), n4(record["p90"]), n4(record["maximum"]), ni(record["negative"])]
            for record in crop_rows.to_dict("records")
        ]
        panels.append((panel_label, tex_rows))
    write_panel_tex(
        OUTPUT / "table_conditional_leave_one.tex",
        ["Diagnostic", "Checks", "Min.", "P10", "Median", "P90", "Max.", "Negative"],
        panels,
        "@{}lrrrrrrr@{}",
    )
    return detail, summary


def spatial_table(
    corn: pd.DataFrame,
    corn_context: dict[str, object],
    soybean: pd.DataFrame,
    soybean_context: dict[str, object],
    reps: int,
) -> pd.DataFrame:
    centroids = pd.read_csv(INTERMEDIATE / "county_centroids_for_spatial_inference.csv", dtype={"county_fips": str})
    rows = []
    for crop, panel, context, seed_offset in [
        ("Corn", corn, corn_context, 0),
        ("Soybean", soybean, soybean_context, 1000),
    ]:
        design = np.asarray(context["x"], dtype=float)
        residual = np.asarray(context["residual"], dtype=float)
        inverse_xx = np.asarray(context["inverse_xx"], dtype=float)
        contrast = np.asarray(context["contrast"], dtype=float)
        estimate = float(context["estimate"])
        clusters = panel["state_fips"].astype(str).to_numpy()
        cr1s = tools.cr1s_result(context, clusters)
        standard_error = float(cr1s["se"])
        rows.append(
            {
                "crop": crop,
                "method": "CR1S state-cluster sandwich",
                "parameter": "",
                "estimate": estimate,
                "se": standard_error,
                "ci_low": float(cr1s["ci_low"]),
                "ci_high": float(cr1s["ci_high"]),
                "reps": 0,
            }
        )
        counties = np.array(sorted(panel["county_fips"].astype(str).unique()))
        centroid_rows = centroids.set_index("county_fips").loc[counties]
        latitude = np.deg2rad(centroid_rows["lat"].to_numpy(float))
        longitude = np.deg2rad(centroid_rows["lon"].to_numpy(float))
        delta_latitude = latitude[:, None] - latitude[None, :]
        delta_longitude = longitude[:, None] - longitude[None, :]
        haversine = (
            np.sin(delta_latitude / 2) ** 2
            + np.cos(latitude[:, None]) * np.cos(latitude[None, :]) * np.sin(delta_longitude / 2) ** 2
        )
        distance = 6371 * 2 * np.arcsin(np.sqrt(np.minimum(haversine, 1)))
        county_position = {county: index for index, county in enumerate(counties)}
        observation_position = panel["county_fips"].astype(str).map(county_position).to_numpy()
        score = design * residual[:, None]
        for cutoff in [100.0, 250.0, 500.0]:
            weights = np.maximum(0, 1 - distance / cutoff)
            weights[distance > cutoff] = 0
            meat = np.zeros((design.shape[1], design.shape[1]))
            for year in sorted(panel["year"].unique()):
                mask = panel["year"].to_numpy() == year
                positions = observation_position[mask]
                year_scores = score[mask]
                meat += year_scores.T @ weights[np.ix_(positions, positions)] @ year_scores
            standard_error = math.sqrt(max(float(contrast @ inverse_xx @ meat @ inverse_xx @ contrast), 0))
            rows.append(
                {
                    "crop": crop,
                    "method": "Within-year Conley spatial HAC",
                    "parameter": int(cutoff),
                    "estimate": estimate,
                    "se": standard_error,
                    "ci_low": estimate - 1.96 * standard_error,
                    "ci_high": estimate + 1.96 * standard_error,
                    "reps": 0,
                }
            )
        coordinates = centroid_rows[["lon", "lat"]].to_numpy(float)
        for blocks in [16, 25, 36]:
            assignment = KMeans(n_clusters=blocks, random_state=20260732 + blocks + seed_offset, n_init=20).fit_predict(coordinates)
            block_map = {county: int(assignment[index]) for index, county in enumerate(counties)}
            observation_blocks = panel["county_fips"].astype(str).map(block_map).to_numpy()
            block_labels = np.array(sorted(np.unique(observation_blocks)))
            block_scores = np.column_stack(
                [design[observation_blocks == label].T @ residual[observation_blocks == label] for label in block_labels]
            )
            rng = np.random.default_rng(2026073300 + blocks + seed_offset)
            multipliers = rng.choice(np.array([-1.0, 1.0]), size=(len(block_labels), reps), replace=True)
            draws = estimate + contrast @ inverse_xx @ block_scores @ multipliers
            rows.append(
                {
                    "crop": crop,
                    "method": "Spatial-block multiplier",
                    "parameter": blocks,
                    "estimate": estimate,
                    "se": float(np.std(draws, ddof=1)),
                    "ci_low": float(np.percentile(draws, 2.5)),
                    "ci_high": float(np.percentile(draws, 97.5)),
                    "reps": reps,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "conditional_spatial_inference.csv", index=False)
    panels = []
    for panel_label, crop in [("Panel A: Corn", "Corn"), ("Panel B: Soybean", "Soybean")]:
        crop_rows = table.loc[table["crop"].eq(crop)]
        tex_rows = [
            [record["method"], str(record["parameter"]), n4(record["estimate"]), n4(record["se"]), f"[{n4(record['ci_low'])}, {n4(record['ci_high'])}]", "--" if int(record["reps"]) == 0 else ni(record["reps"])]
            for record in crop_rows.to_dict("records")
        ]
        panels.append((panel_label, tex_rows))
    write_panel_tex(
        OUTPUT / "table_conditional_spatial_inference.tex",
        ["Method", "Distance/blocks", r"$\widehat{\tau}_{\rm avg}$", "s.e.", "95\\% CI", "Draws"],
        panels,
        "@{}>{\\raggedright\\arraybackslash}p{0.34\\textwidth}rrrrr@{}",
    )
    return table


def crop_table(corn: pd.DataFrame, soybean: pd.DataFrame, reps: int) -> pd.DataFrame:
    global SCORE_COLUMNS
    baseline_columns = list(SCORE_COLUMNS)
    rows = []
    corn_row, _ = evaluate(corn, corn[["area_heat_jul_aug"]].to_numpy(float), target("outside_ring", [7, 8]), reps, BASELINE_MULTIPLIER_SEED)
    corn_row.update({"crop": "Corn", "score_months": "April--September"})
    rows.append(corn_row)
    try:
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in range(5, 10) for pattern in PATTERNS]
        soybean_row, _ = evaluate(soybean, soybean[["area_heat_jul_aug"]].to_numpy(float), target("outside_ring", [7, 8]), reps, 2026073402)
        soybean_row.update({"crop": "Soybean", "score_months": "May--September"})
        rows.append(soybean_row)
    finally:
        SCORE_COLUMNS = baseline_columns
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "conditional_crop_replication.csv", index=False)
    return table


def context_for_months(panel: pd.DataFrame, months: list[int], control_name: str, target_months: list[int] | None = None) -> dict[str, object]:
    global SCORE_COLUMNS
    saved_columns = list(SCORE_COLUMNS)
    try:
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in months for pattern in PATTERNS]
        direction = target("outside_ring", target_months or [7, 8])
        context = tools.build_context(
            panel,
            panel[[control_name]].to_numpy(float),
            SCORE_COLUMNS,
            direction,
            core=core,
            fe_groups=fe_groups,
            fit_score_model=fit_score_model,
            target_loading=target_loading,
        )
        context["score_columns"] = list(SCORE_COLUMNS)
        context["direction"] = direction.copy()
        return context
    finally:
        SCORE_COLUMNS = saved_columns


def leave_one_estimates(
    panel: pd.DataFrame,
    months: list[int],
    control_name: str,
    target_months: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    global SCORE_COLUMNS
    saved_columns = list(SCORE_COLUMNS)
    records = []
    try:
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in months for pattern in PATTERNS]
        direction = target("outside_ring", target_months or [7, 8])
        for diagnostic, column, values in [
            ("State", "state_fips", sorted(panel["state_fips"].astype(str).unique())),
            ("Year", "year", sorted(panel["year"].astype(int).unique())),
        ]:
            for value in values:
                sample = panel.loc[~panel[column].astype(str).eq(str(value))].copy().reset_index(drop=True)
                result, _ = evaluate(sample, sample[[control_name]].to_numpy(float), direction, 999, 2026073603)
                records.append(
                    {
                        "diagnostic": diagnostic,
                        "omitted": value,
                        "estimate": result["estimate"],
                        "rank": result["rank"],
                        "support_ratio": result["support_ratio"],
                    }
                )
    finally:
        SCORE_COLUMNS = saved_columns
    detail = pd.DataFrame(records)
    summary = {
        diagnostic: group["estimate"].to_numpy(float)
        for diagnostic, group in detail.groupby("diagnostic", sort=False)
    }
    return detail, summary


def inference_table(corn: pd.DataFrame, soybean: pd.DataFrame, draws: int) -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    contexts = {
        "Corn": context_for_months(corn, list(range(4, 10)), "area_heat_jul_aug"),
        "Soybean": context_for_months(soybean, list(range(5, 10)), "area_heat_jul_aug"),
    }
    panels = {"Corn": corn, "Soybean": soybean}
    month_sets = {"Corn": list(range(4, 10)), "Soybean": list(range(5, 10))}
    rows = []
    wild_frames = []
    leverage_rows = []
    for crop in ["Corn", "Soybean"]:
        panel = panels[crop]
        if int(panel.groupby("county_fips")["state_fips"].nunique().max()) != 1:
            raise ValueError(f"County fixed effects are not nested within state clusters for {crop}.")
        context = contexts[crop]
        clusters = panel["state_fips"].astype(str).to_numpy()
        estimate = float(context["estimate"])
        fe_rank = tools.absorbed_fe_rank(panel)
        cr1_absorbed = tools.cr1s_result(context, clusters)
        cr1_complete = tools.cr1s_result(context, clusters, full_fe_rank=fe_rank)
        cr2 = tools.cr2_satterthwaite(context, clusters)
        leverage_rows.append({
            "crop": crop,
            "maximum_state_leverage_eigenvalue": cr2["maximum_cluster_leverage_eigenvalue"],
            "distance_from_one": cr2["minimum_cluster_leverage_margin"],
            "minimum_leave_one_state_rank": cr2["minimum_leave_one_cluster_rank"],
            "model_rank_after_fixed_effects": cr2["model_rank_after_fe"],
        })
        detail, leave_one = leave_one_estimates(panel, month_sets[crop], "area_heat_jul_aug")
        detail.to_csv(OUTPUT / f"{crop.lower()}_leave_one_inference_detail.csv", index=False)
        jackknife = tools.cluster_jackknife_result(estimate, leave_one["State"])
        wild = tools.wild_cluster_restricted(context, clusters, draws=draws, seed=2026073601 + (crop == "Soybean"))
        wild.insert(0, "crop", crop)
        wild_frames.append(wild)
        for method, result, note in [
            ("CR1S, absorbed-model rank", cr1_absorbed, "Counts the heat control and retained score coordinates after fixed-effect absorption"),
            ("CR1S, complete dummy rank", cr1_complete, "Sensitivity that counts the absorbed fixed-effect rank"),
            ("CR2 with Satterthwaite df", cr2, "Leverage-adjusted finite-cluster sensitivity"),
            ("Leave-one-state jackknife", jackknife, "State deletion variance centered at the mean delete-one estimate"),
        ]:
            rows.append(
                {
                    "crop": crop,
                    "method": method,
                    "estimate": estimate,
                    "se": result["se"],
                    "df": result["df"],
                    "p_value": result["p_value"],
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "note": note,
                }
            )
        for record in wild.to_dict("records"):
            rows.append(
                {
                    "crop": crop,
                    "method": f"Null-imposed {record['method']} bootstrap-t",
                    "estimate": estimate,
                    "se": record["se"],
                    "df": math.nan,
                    "p_value": record["p_value"],
                    "ci_low": math.nan,
                    "ci_high": math.nan,
                    "note": f"{record['draws']} fixed Rademacher draws; p-value only",
                }
            )
    table = pd.DataFrame(rows)
    wild_table = pd.concat(wild_frames, ignore_index=True)
    leverage_table = pd.DataFrame(leverage_rows)
    table.to_csv(OUTPUT / "conditional_inference.csv", index=False)
    wild_table.to_csv(OUTPUT / "wild_cluster_bootstrap.csv", index=False)
    leverage_table.to_csv(OUTPUT / "cr2_leverage_diagnostics.csv", index=False)
    indexed = table.set_index(["crop", "method"])
    method_order = list(table.loc[table["crop"].eq("Corn"), "method"])
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Corn} & \multicolumn{2}{c}{Soybean} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Inference method & s.e. & $p$-value & s.e. & $p$-value \\", r"\midrule"
    ]
    for method in method_order:
        corn = indexed.loc[("Corn", method)]
        soybean = indexed.loc[("Soybean", method)]
        lines.append(f"{method} & {n4(corn['se'])} & {p3(corn['p_value'])} & {n4(soybean['se'])} & {p3(soybean['p_value'])}" + ROW_END)
    leverage = leverage_table.set_index("crop")
    lines.extend([
        r"\midrule",
        f"Coefficient $\\widehat{{\\tau}}_{{\\rm avg}}$ & {n4(indexed.iloc[0]['estimate'])} & & {n4(indexed.loc[('Soybean', method_order[0]), 'estimate'])} &" + ROW_END,
        f"Maximum state leverage eigenvalue & {leverage.loc['Corn', 'maximum_state_leverage_eigenvalue']:.4f} & & {leverage.loc['Soybean', 'maximum_state_leverage_eigenvalue']:.4f} &" + ROW_END,
        f"Minimum leave-one-state rank & {int(leverage.loc['Corn', 'minimum_leave_one_state_rank'])}/{int(leverage.loc['Corn', 'model_rank_after_fixed_effects'])} & & {int(leverage.loc['Soybean', 'minimum_leave_one_state_rank'])}/{int(leverage.loc['Soybean', 'model_rank_after_fixed_effects'])} &" + ROW_END,
        r"\bottomrule", r"\end{tabular}", ""
    ])
    (OUTPUT / "table_conditional_inference.tex").write_text("\n".join(lines), encoding="utf-8")
    return table, contexts["Corn"], contexts["Soybean"]

def crop_month_components(corn: pd.DataFrame, soybean: pd.DataFrame) -> pd.DataFrame:
    specifications = [
        ("Corn", corn, list(range(4, 10))),
        ("Soybean", soybean, list(range(5, 10))),
    ]
    rows = []
    for crop, panel, months in specifications:
        if int(panel.groupby("county_fips")["state_fips"].nunique().max()) != 1:
            raise ValueError(f"County fixed effects are not nested within state clusters for {crop}.")
        clusters = panel["state_fips"].astype(str).to_numpy()
        for month in [7, 8]:
            context = context_for_months(
                panel,
                months,
                "area_heat_jul_aug",
                [month],
            )
            cr1s = tools.cr1s_result(context, clusters)
            cr2 = tools.cr2_satterthwaite(context, clusters)
            rows.append(
                {
                    "crop": crop,
                    "month": "July" if month == 7 else "August",
                    "estimate": context["estimate"],
                    "percent_effect": float(100 * (np.exp(context["estimate"]) - 1)),
                    "cr1s_se": cr1s["se"],
                    "cr1s_p_value": cr1s["p_value"],
                    "cr2_se": cr2["se"],
                    "cr2_df": cr2["df"],
                    "cr2_p_value": cr2["p_value"],
                    "cr2_ci_low": cr2["ci_low"],
                    "cr2_ci_high": cr2["ci_high"],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "crop_month_components.csv", index=False)
    return table


def write_crop_comparison_table(crops: pd.DataFrame, inference: pd.DataFrame, components: pd.DataFrame) -> None:
    cr1s = inference.loc[inference["method"].eq("CR1S, absorbed-model rank")].set_index("crop")
    crop_rows = crops.set_index("crop")
    component_rows = components.set_index(["crop", "month"])
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Corn} & \multicolumn{2}{c}{Soybean} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Contrast & Estimate & s.e. & Estimate & s.e. \\",
        r"\midrule",
    ]
    for label, month in [(r"Average of July and August slopes, $\tau_{\rm avg}$", None), ("July", "July"), ("August", "August")]:
        if month is None:
            corn_est, soy_est = crop_rows.loc["Corn", "estimate"], crop_rows.loc["Soybean", "estimate"]
            corn_se, soy_se = cr1s.loc["Corn", "se"], cr1s.loc["Soybean", "se"]
            corn_p, soy_p = cr1s.loc["Corn", "p_value"], cr1s.loc["Soybean", "p_value"]
        else:
            corn_est, soy_est = component_rows.loc[("Corn", month), "estimate"], component_rows.loc[("Soybean", month), "estimate"]
            corn_se, soy_se = component_rows.loc[("Corn", month), "cr1s_se"], component_rows.loc[("Soybean", month), "cr1s_se"]
            corn_p, soy_p = component_rows.loc[("Corn", month), "cr1s_p_value"], component_rows.loc[("Soybean", month), "cr1s_p_value"]
        lines.append(
            f"{label} & {estimate_with_marker(corn_est, corn_p)} & ({n4(corn_se)}) "
            f"& {estimate_with_marker(soy_est, soy_p)} & ({n4(soy_se)})" + ROW_END
        )
    lines.extend([
        r"\midrule",
        r"County-area July--August heat & Yes & & Yes & \\",
        r"Full pattern-month score block & 24 scores & & 20 scores & \\",
        r"County fixed effects & Yes & & Yes & \\",
        r"State-year fixed effects & Yes & & Yes & \\",
        f"Observations & {int(crop_rows.loc['Corn', 'n_obs']):,} & & {int(crop_rows.loc['Soybean', 'n_obs']):,} &" + ROW_END,
        f"Counties & {int(crop_rows.loc['Corn', 'n_counties']):,} & & {int(crop_rows.loc['Soybean', 'n_counties']):,} &" + ROW_END,
        f"States & {int(crop_rows.loc['Corn', 'n_states'])} & & {int(crop_rows.loc['Soybean', 'n_states'])} &" + ROW_END,
        f"Support ratio & {n3(crop_rows.loc['Corn', 'support_ratio'])} & & {n3(crop_rows.loc['Soybean', 'support_ratio'])} &" + ROW_END,
        f"Retained score rank & {int(crop_rows.loc['Corn', 'rank'])} & & {int(crop_rows.loc['Soybean', 'rank'])} &" + ROW_END,
        r"\bottomrule", r"\end{tabular}", ""
    ])
    (OUTPUT / "table_conditional_crops.tex").write_text("\n".join(lines), encoding="utf-8")

def soybean_rank_tables(soybean: pd.DataFrame, draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    global SCORE_COLUMNS
    saved_columns = list(SCORE_COLUMNS)
    try:
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in range(4, 10) for pattern in PATTERNS]
        direction = target("outside_ring", [7, 8])
        full_result, full_fit = evaluate(soybean, soybean[["area_heat_jul_aug"]].to_numpy(float), direction, draws, 2026073701)
        singular_values = np.asarray(full_fit["singular_values"], dtype=float)
        ratios = singular_values / singular_values[0]
        spectrum = pd.DataFrame(
            {
                "index": np.arange(1, len(singular_values) + 1),
                "singular_value": singular_values,
                "ratio_to_first": ratios,
                "retained": singular_values > float(full_fit["tolerance"]),
                "numerical_tolerance": float(full_fit["tolerance"]),
            }
        )
        spectrum.to_csv(OUTPUT / "soybean_singular_value_spectrum.csv", index=False)
        standardized_target = direction / np.asarray(full_fit["sd"], dtype=float)
        null_vectors = np.asarray(full_fit["vt"], dtype=float)[int(full_fit["rank"]) :]
        null_records = []
        for null_index, vector in enumerate(null_vectors, start=1):
            for coordinate, loading_value in sorted(zip(SCORE_COLUMNS, vector), key=lambda item: abs(item[1]), reverse=True):
                null_records.append(
                    {
                        "null_vector": null_index,
                        "coordinate": coordinate,
                        "loading": float(loading_value),
                        "target_inner_product": float(vector @ standardized_target),
                    }
                )
        pd.DataFrame(null_records).to_csv(OUTPUT / "soybean_null_vectors.csv", index=False)
        y, score_residual, adjustment_rank = partial_design(soybean, soybean[["area_heat_jul_aug"]].to_numpy(float))
        score_sd = score_residual.std(axis=0, ddof=1)
        standardized_scores = score_residual / score_sd
        q_target = direction / score_sd
        scale = singular_values[0] ** 2
        sensitivity_rows = [
            {
                "specification": "24-score numerical-rank pseudoinverse",
                "estimate": full_result["estimate"],
                "rank": full_result["rank"],
                "support_ratio": full_result["support_ratio"],
                "penalty_ratio": 0.0,
            }
        ]
        for penalty_ratio in [1e-12, 1e-10, 1e-8, 1e-6]:
            gamma = np.linalg.solve(
                standardized_scores.T @ standardized_scores + penalty_ratio * scale * np.eye(standardized_scores.shape[1]),
                standardized_scores.T @ y,
            )
            sensitivity_rows.append(
                {
                    "specification": "24-score ridge sensitivity",
                    "estimate": float(q_target @ gamma),
                    "rank": full_result["rank"],
                    "support_ratio": full_result["support_ratio"],
                    "penalty_ratio": penalty_ratio,
                }
            )
        SCORE_COLUMNS = [f"so_{pattern}_m{month:02d}" for month in range(5, 10) for pattern in PATTERNS]
        revised_result, _ = evaluate(soybean, soybean[["area_heat_jul_aug"]].to_numpy(float), target("outside_ring", [7, 8]), draws, 2026073702)
        sensitivity_rows.append(
            {
                "specification": "20-score May--September full-rank model",
                "estimate": revised_result["estimate"],
                "rank": revised_result["rank"],
                "support_ratio": revised_result["support_ratio"],
                "penalty_ratio": 0.0,
            }
        )
        sensitivity = pd.DataFrame(sensitivity_rows)
        sensitivity.to_csv(OUTPUT / "soybean_rank_sensitivity.csv", index=False)
        april_columns = [f"so_{pattern}_m04" for pattern in PATTERNS]
        raw_april_nonzero = soybean[april_columns].abs().max(axis=1) > 1e-12
        adjusted_april = score_residual[:, : len(PATTERNS)]
        adjusted_april_nonzero = np.max(np.abs(adjusted_april), axis=1) > 1e-12
        adjusted_april_singular_values = np.linalg.svd(adjusted_april, compute_uv=False)
        adjusted_april_rank = int(np.sum(adjusted_april_singular_values > 1e-12))
        april_support = pd.DataFrame(
            [
                {
                    "object": "Raw April score block nonzero",
                    "observations": int(raw_april_nonzero.sum()),
                    "counties": int(soybean.loc[raw_april_nonzero, "county_fips"].nunique()),
                    "states": int(soybean.loc[raw_april_nonzero, "state_fips"].nunique()),
                    "years": int(soybean.loc[raw_april_nonzero, "year"].nunique()),
                    "rank": math.nan,
                },
                {
                    "object": "Adjusted April score block numerically nonzero",
                    "observations": int(adjusted_april_nonzero.sum()),
                    "counties": int(soybean.loc[adjusted_april_nonzero, "county_fips"].nunique()),
                    "states": int(soybean.loc[adjusted_april_nonzero, "state_fips"].nunique()),
                    "years": int(soybean.loc[adjusted_april_nonzero, "year"].nunique()),
                    "rank": adjusted_april_rank,
                },
            ]
        )
        april_support.to_csv(OUTPUT / "soybean_april_support.csv", index=False)
        pd.DataFrame(
            {
                "index": np.arange(1, len(adjusted_april_singular_values) + 1),
                "singular_value": adjusted_april_singular_values,
            }
        ).to_csv(OUTPUT / "soybean_april_adjusted_singular_values.csv", index=False)
        selected = spectrum.loc[spectrum["index"].isin([1, 21, 22, 23, 24])].copy()
        raw_row = april_support.iloc[0]
        adjusted_row = april_support.iloc[1]
        selected["raw_april_nonzero_observations"] = int(raw_row["observations"])
        selected["raw_april_nonzero_counties"] = int(raw_row["counties"])
        selected["raw_april_nonzero_states"] = int(raw_row["states"])
        selected["raw_april_nonzero_years"] = int(raw_row["years"])
        selected["adjusted_april_nonzero_observations"] = int(adjusted_row["observations"])
        selected["adjusted_april_rank"] = adjusted_april_rank
        selected["maximum_target_null_loading"] = float(np.max(np.abs(null_vectors @ standardized_target))) if len(null_vectors) else 0.0
        selected.to_csv(OUTPUT / "soybean_rank_diagnostic_selected.csv", index=False)
        support_tex_rows = []
        for record in april_support.to_dict("records"):
            rank_text = "" if not np.isfinite(record["rank"]) else ni(record["rank"])
            support_tex_rows.append([record["object"], ni(record["observations"]), ni(record["counties"]), ni(record["states"]), ni(record["years"]), rank_text])
        write_tex(
            OUTPUT / "table_soybean_april_support.tex",
            ["Object", "Observations", "Counties", "States", "Years", "Rank"],
            support_tex_rows,
            "@{}lrrrrr@{}",
        )
        tex_rows = [[ni(r["index"]), f"{r['singular_value']:.4e}", f"{r['ratio_to_first']:.4e}", "Yes" if r["retained"] else "No", f"{r['numerical_tolerance']:.4e}"] for r in selected.to_dict("records")]
        write_tex(OUTPUT / "table_soybean_rank_diagnostic.tex", ["Index", "Singular value", "Ratio to first", "Retained", "Tolerance"], tex_rows, "@{}rrrrr@{}")
        tex_sensitivity = [[r["specification"], f"{r['penalty_ratio']:.0e}" if r["penalty_ratio"] else "", n4(r["estimate"]), ni(r["rank"]), n3(r["support_ratio"])] for r in sensitivity.to_dict("records")]
        write_tex(OUTPUT / "table_soybean_rank_sensitivity.tex", ["Specification", "Penalty ratio", "Estimate", "Unpenalized design rank", "Support"], tex_sensitivity, "@{}>{\\raggedright\\arraybackslash}p{0.48\\textwidth}rrrr@{}")
        return selected, sensitivity
    finally:
        SCORE_COLUMNS = saved_columns


def crop_scale_table(corn: pd.DataFrame, soybean: pd.DataFrame, corn_context: dict[str, object], soybean_context: dict[str, object]) -> pd.DataFrame:
    records = []
    for crop, panel, context in [
        ("Corn", corn, corn_context),
        ("Soybean", soybean, soybean_context),
    ]:
        diagnostics = tools.target_scale_diagnostics(
            context,
            panel,
            list(context["score_columns"]),
            7,
            8,
            control_name="area_heat_jul_aug",
            core=core,
            fe_groups=fe_groups,
        )
        records.append({"crop": crop, "estimate": context["estimate"], **diagnostics})
    table = pd.DataFrame(records)[["crop", "one_c_average_percent", "median_county_raw_average_sd", "median_county_raw_sd_percent"]]
    table.to_csv(OUTPUT / "crop_target_scale.csv", index=False)
    tex_rows = [
        [
            r["crop"],
            f"{r['one_c_average_percent']:.2f}",
            n4(r["median_county_raw_average_sd"]),
            f"{r['median_county_raw_sd_percent']:.2f}",
        ]
        for r in table.to_dict("records")
    ]
    write_tex(
        OUTPUT / "table_crop_target_scale.tex",
        ["Crop", r"Common +1$^\circ$C in both months (\%)", "Median within-county s.d. ($^\\circ$C)", "Change at median s.d. (\\%)"],
        tex_rows,
        "@{}lrrr@{}",
    )
    return table


def spatiotemporal_table(
    corn: pd.DataFrame,
    corn_context: dict[str, object],
    soybean: pd.DataFrame,
    soybean_context: dict[str, object],
) -> pd.DataFrame:
    frames = []
    for crop, panel, context in [
        ("Corn", corn, corn_context),
        ("Soybean", soybean, soybean_context),
    ]:
        crop_table = tools.spatiotemporal_hac(
            context,
            panel,
            INTERMEDIATE / "county_centroids_for_spatial_inference.csv",
        )
        crop_table.insert(0, "crop", crop)
        frames.append(crop_table)
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(OUTPUT / "spatiotemporal_hac.csv", index=False)
    panels = []
    for panel_label, crop in [("Panel A: Corn", "Corn"), ("Panel B: Soybean", "Soybean")]:
        crop_rows = table.loc[table["crop"].eq(crop)]
        tex_rows = [
            [ni(record["spatial_cutoff_km"]), ni(record["temporal_lag_years"]), n4(record["estimate"]), n4(record["se"]), f"[{n4(record['ci_low'])}, {n4(record['ci_high'])}]"]
            for record in crop_rows.to_dict("records")
        ]
        panels.append((panel_label, tex_rows))
    write_panel_tex(
        OUTPUT / "table_spatiotemporal_hac.tex",
        ["Spatial cutoff (km)", "Temporal lag (years)", r"$\widehat{\tau}_{\rm avg}$", "s.e.", "95\\% interval"],
        panels,
        "@{}rrrrr@{}",
    )
    return table


def generated_numbers(
    corn_panel: pd.DataFrame,
    flexible: pd.DataFrame,
    crops: pd.DataFrame,
    inference: pd.DataFrame,
    crop_scale: pd.DataFrame,
    agronomic_controls: pd.DataFrame,
) -> None:
    corn = flexible.loc[flexible["crop"].eq("Corn") & flexible["variant"].eq("linear_average")].iloc[0]
    soy = crops.loc[crops["crop"].eq("Soybean")].iloc[0]
    agronomic = agronomic_controls.set_index("crop")
    corn_mean_yield = float(pd.to_numeric(corn_panel["yield_bu_acre"], errors="coerce").mean())
    if not np.isfinite(corn_mean_yield) or corn_mean_yield <= 0:
        raise ValueError("Corn sample mean yield must be finite and positive.")
    values = {
        "HeldFixedTau": corn["estimate"],
        "SoybeanConditionalTau": soy["estimate"],
        "CornAgronomicTau": agronomic.loc["Corn", "estimate"],
        "CornAgronomicCrOneSe": agronomic.loc["Corn", "cluster_se"],
        "SoybeanAgronomicTau": agronomic.loc["Soybean", "estimate"],
        "SoybeanAgronomicCrOneSe": agronomic.loc["Soybean", "cluster_se"],
        "FinalMultiplierReps": corn["multiplier_reps"],
        "HeldFixedCrTwoCiLow": inference.loc[inference["crop"].eq("Corn") & inference["method"].eq("CR2 with Satterthwaite df"), "ci_low"].iloc[0],
        "HeldFixedCrTwoCiHigh": inference.loc[inference["crop"].eq("Corn") & inference["method"].eq("CR2 with Satterthwaite df"), "ci_high"].iloc[0],
        "CornOneCAveragePercent": abs(crop_scale.loc[crop_scale["crop"].eq("Corn"), "one_c_average_percent"].iloc[0]),
        "CornMedianCountyRawSd": crop_scale.loc[crop_scale["crop"].eq("Corn"), "median_county_raw_average_sd"].iloc[0],
        "CornMedianCountyRawSdPercent": abs(crop_scale.loc[crop_scale["crop"].eq("Corn"), "median_county_raw_sd_percent"].iloc[0]),
        "SoybeanOneCAveragePercent": abs(crop_scale.loc[crop_scale["crop"].eq("Soybean"), "one_c_average_percent"].iloc[0]),
        "SoybeanMedianCountyRawSd": crop_scale.loc[crop_scale["crop"].eq("Soybean"), "median_county_raw_average_sd"].iloc[0],
        "SoybeanMedianCountyRawSdPercent": abs(crop_scale.loc[crop_scale["crop"].eq("Soybean"), "median_county_raw_sd_percent"].iloc[0]),
    }
    lines = []
    for name, value in values.items():
        if name == "FinalMultiplierReps":
            rendered = str(int(value))
        elif "Percent" in name or name == "HeldFixedBushelsPerAcre":
            rendered = f"{float(value):.2f}"
        else:
            rendered = f"{float(value):.4f}"
        lines.append(f"\\newcommand{{\\{name}}}{{{rendered}}}")
    (OUTPUT / "generated_numbers_update.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def clear_generated_output(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    entries = sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True)
    for entry in entries:
        for attempt in range(20):
            try:
                if entry.is_dir():
                    entry.rmdir()
                else:
                    entry.unlink()
                break
            except FileNotFoundError:
                break
            except (PermissionError, OSError):
                if attempt == 19:
                    raise
                import time
                time.sleep(0.25)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multiplier-reps", type=int, default=9999)
    args = parser.parse_args()
    if args.multiplier_reps < 999:
        raise ValueError("Use at least 999 fixed multiplier draws.")
    clear_generated_output(OUTPUT)
    corn = merge_area_heat(read_processed("corn_prism_scalar_orthogonal_panel.csv"))
    soybean = merge_area_heat(read_processed("soybean_nass_control_panel.csv"))
    conditional_fit = fit_conditional_model(corn, list(range(4, 10)))
    soybean_conditional_fit = fit_conditional_model(soybean, list(range(5, 10)))
    for crop, fit in [("corn", conditional_fit), ("soybean", soybean_conditional_fit)]:
        singular_values = np.asarray(fit["singular_values"], dtype=float)
        pd.DataFrame(
            {
                "index": np.arange(1, len(singular_values) + 1),
                "singular_value": singular_values,
                "ratio_to_first": singular_values / singular_values[0],
                "retained": singular_values > float(fit["tolerance"]),
                "numerical_tolerance": float(fit["tolerance"]),
            }
        ).to_csv(OUTPUT / f"{crop}_conditional_singular_values.csv", index=False)
    corn_flexible, corn_knots = flexible_table(corn, args.multiplier_reps, "Corn", list(range(4, 10)))
    soybean_flexible, soybean_knots = flexible_table(soybean, args.multiplier_reps, "Soybean", list(range(5, 10)))
    flexible = pd.concat([corn_flexible, soybean_flexible], ignore_index=True)
    flexible.to_csv(OUTPUT / "flexible_scalar_controls.csv", index=False)
    write_flexible_comparison_table(flexible)
    knots = {"Corn": corn_knots, "Soybean": soybean_knots}
    robustness = robustness_table(corn, soybean, args.multiplier_reps)
    agronomic_controls = agronomic_control_table(args.multiplier_reps)
    crops = crop_table(corn, soybean, args.multiplier_reps)

    soybean_rank_tables(soybean, args.multiplier_reps)
    inference, corn_context, soybean_context = inference_table(corn, soybean, args.multiplier_reps)
    leave_one_table(corn, soybean)
    spatial_table(corn, corn_context, soybean, soybean_context, args.multiplier_reps)
    month_components = crop_month_components(corn, soybean)
    write_crop_comparison_table(crops, inference, month_components)
    crop_scale = crop_scale_table(corn, soybean, corn_context, soybean_context)
    spatiotemporal = spatiotemporal_table(corn, corn_context, soybean, soybean_context)
    cr2_validation_error = tools.validate_cr2_adjustment()
    generated_numbers(corn, flexible, crops, inference, crop_scale, agronomic_controls)
    manifest = pd.DataFrame([
        {"item": "replication_root", "value": "auto-detected from the script location"},
        {"item": "monthly_estimator", "value": "full-rank OLS or numerical-rank pseudoinverse"},
        {"item": "inference", "value": "CR1S sensitivities, CR2/Satterthwaite, cluster jackknife, restricted wild-cluster bootstrap-t, and spatiotemporal HAC"},
        {"item": "multiplier_reps", "value": args.multiplier_reps},
        {"item": "multiplier_failures", "value": 0},
        {"item": "spline_knots", "value": repr(knots)},
        {"item": "score_columns", "value": ",".join(SCORE_COLUMNS)},
        {"item": "corn_baseline_scores", "value": "four named patterns for April through September (24 coordinates)"},
        {"item": "soybean_baseline_scores", "value": "four named patterns for May through September (20 coordinates); sparse April nuisance block omitted"},
        {"item": "cr2_low_rank_direct_check_max_error", "value": cr2_validation_error},
        {"item": "crop_target_scale_rows", "value": len(crop_scale)},
        {"item": "spatiotemporal_hac_rows", "value": len(spatiotemporal)},
        {"item": "crop_month_component_rows", "value": len(month_components)},
        {"item": "crop_agronomic_control_rows", "value": len(agronomic_controls)},
    ])
    manifest.to_csv(OUTPUT / "revision_run_manifest.csv", index=False)
    summary = {
        "flexible_rows": len(flexible),
        "robustness_rows": len(robustness),
        "agronomic_control_rows": len(agronomic_controls),
        "corn_rows": len(corn),
        "soybean_rows": len(soybean),
        "multiplier_reps": args.multiplier_reps,
    }
    print(pd.Series(summary).to_string(), flush=True)


if __name__ == "__main__":
    main()
