#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy import stats

import estimation_core as core
import run_monthly_analysis as monthly


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "Cleaned_Data" / "processed"
INTERMEDIATE = ROOT / "Cleaned_Data" / "intermediate"
MONTHLY = ROOT / "Work" / "Monthly"
WORK = ROOT / "Work" / "Presentation"
PATTERNS = ["outside_ring", "border_vs_interior", "west_minus_east", "south_minus_north"]
PATTERN_LABELS = {
    "outside_ring": "Outside ring heat",
    "border_vs_interior": "County border heat",
    "west_minus_east": "West-minus-east heat",
    "south_minus_north": "South-minus-north heat",
}


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, **kwargs)


def fmt_number(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return ""
    number = float(value)
    if abs(number) >= 100:
        return f"{number:,.1f}"
    if abs(number) >= 10:
        return f"{number:,.2f}"
    return f"{number:,.{digits}f}"


def significance_marker(p_value: object) -> str:
    if p_value is None or pd.isna(p_value):
        return ""
    p = float(p_value)
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "+"
    return ""


def estimate_with_marker(estimate: object, p_value: object, digits: int = 4) -> str:
    marker = significance_marker(p_value)
    value = f"{float(estimate):.{digits}f}"
    return value if not marker else "$" + value + "^{" + marker + "}$"


def tex_escape(value: object) -> str:
    text = "" if value is None or pd.isna(value) else str(value)
    return (
        text.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def tex_label(value: object) -> str:
    return tex_escape(value)

def write_simple_tex(path: Path, rows: list[list[object]], header: list[str], layout: str) -> None:
    lines = [f"\\begin{{tabular}}{{{layout}}}", r"\toprule", " & ".join(header) + " \\\\ ", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(str(cell) for cell in row) + " \\\\ ")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def write_crop_panel_tex(
    path: Path,
    panels: list[tuple[str, list[list[object]]]],
    header: list[str],
    layout: str,
) -> None:
    lines = [f"\\begin{{tabular}}{{{layout}}}", r"\toprule", " & ".join(header) + " \\\\ ", r"\midrule"]
    columns = len(header)
    for panel_index, (panel, rows) in enumerate(panels):
        if panel_index:
            lines.append(r"\addlinespace")
        lines.append(f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\textit{{{tex_escape(panel)}}}}} \\\\ ")
        for row in rows:
            lines.append(" & ".join(str(cell) for cell in row) + " \\\\ ")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def cluster_scalar(panel: pd.DataFrame, exposure: np.ndarray, label: str) -> dict[str, object]:
    work = panel.copy()
    work["_exposure"] = exposure
    groups = monthly.fe_groups(work, "county_stateyear")
    residual = core.demean_by_group(work[["log_yield", "_exposure"]].to_numpy(float), groups)
    outcome, regressor = residual[:, 0], residual[:, 1]
    valid = np.isfinite(outcome) & np.isfinite(regressor)
    outcome, regressor = outcome[valid], regressor[valid]
    states = work.loc[valid, "state_fips"].astype(str).to_numpy()
    denominator = float(regressor @ regressor)
    estimate = float(regressor @ outcome / denominator)
    regression_residual = outcome - estimate * regressor
    meat = 0.0
    unique_states = np.unique(states)
    for state in unique_states:
        selected = states == state
        score = float(regressor[selected] @ regression_residual[selected])
        meat += score**2
    standard_error = math.sqrt((len(unique_states) / (len(unique_states) - 1)) * meat / denominator**2)
    return {
        "benchmark": label,
        "estimate": estimate,
        "standard_error": standard_error,
        "p_value": float(2 * stats.t.sf(abs(estimate / standard_error), df=len(unique_states) - 1)),
        "ci_low": estimate - 1.96 * standard_error,
        "ci_high": estimate + 1.96 * standard_error,
        "counties": int(work.loc[valid, "county_fips"].nunique()),
        "states": int(len(unique_states)),
    }


def build_scalar_benchmarks() -> None:
    stencil = read_csv(PROCESSED / "corn_prism_stencil_estimation_panel.csv", dtype={"county_fips": str, "state_fips": str})
    overlap = read_csv(PROCESSED / "corn_prism_area_overlap_panel.csv", dtype={"county_fips": str, "state_fips": str})
    soybean = read_csv(PROCESSED / "soybean_nass_control_panel.csv", dtype={"county_fips": str, "state_fips": str})
    keys = ["county_fips", "year"]
    outcome = soybean[["county_fips", "year", "state_fips", "log_yield"]]
    stencil_columns = [
        *[f"heat30_c_m{month:02d}" for month in core.MONTHS],
        *[f"pptin_c_m{month:02d}" for month in core.MONTHS],
    ]
    overlap_columns = [
        *[f"overlap_heat30_m{month:02d}" for month in core.MONTHS],
        *[f"overlap_pptin_m{month:02d}" for month in core.MONTHS],
    ]
    soybean_stencil = outcome.merge(stencil[[*keys, *stencil_columns]], on=keys, how="inner", validate="one_to_one")
    soybean_overlap = outcome.merge(overlap[[*keys, *overlap_columns]], on=keys, how="inner", validate="one_to_one")
    if len(soybean_stencil) != len(soybean) or len(soybean_overlap) != len(soybean):
        raise ValueError("Scalar weather fields do not cover the complete soybean analysis sample.")

    def crop_rows(crop: str, crop_stencil: pd.DataFrame, crop_overlap: pd.DataFrame) -> list[dict[str, object]]:
        rows = [
            cluster_scalar(crop_stencil, crop_stencil[[f"heat30_c_m{month:02d}" for month in [7, 8]]].mean(axis=1).to_numpy(), "Centroid July-August heat"),
            cluster_scalar(crop_stencil, crop_stencil[[f"heat30_c_m{month:02d}" for month in core.MONTHS]].mean(axis=1).to_numpy(), "Centroid growing-season heat"),
            cluster_scalar(crop_stencil, crop_stencil[[f"pptin_c_m{month:02d}" for month in core.MONTHS]].sum(axis=1).to_numpy(), "Centroid growing-season precipitation"),
            cluster_scalar(crop_overlap, crop_overlap[[f"overlap_heat30_m{month:02d}" for month in [7, 8]]].mean(axis=1).to_numpy(), "County polygon-overlap July-August heat"),
            cluster_scalar(crop_overlap, crop_overlap[[f"overlap_heat30_m{month:02d}" for month in core.MONTHS]].mean(axis=1).to_numpy(), "County polygon-overlap growing-season heat"),
            cluster_scalar(crop_overlap, crop_overlap[[f"overlap_pptin_m{month:02d}" for month in core.MONTHS]].sum(axis=1).to_numpy(), "County polygon-overlap growing-season precipitation"),
        ]
        for row in rows:
            row["crop"] = crop
        return rows

    rows = crop_rows("Corn", stencil, overlap) + crop_rows("Soybean", soybean_stencil, soybean_overlap)
    table = pd.DataFrame(rows)
    table.to_csv(WORK / "scalar_benchmarks.csv", index=False)
    indexed = table.set_index(["crop", "benchmark"])
    benchmark_groups = [
        ("Centroid measure", [("July--August heat", "Centroid July-August heat"), ("Growing-season heat", "Centroid growing-season heat"), ("Growing-season precipitation", "Centroid growing-season precipitation")]),
        ("County-area measure", [("July--August heat", "County polygon-overlap July-August heat"), ("Growing-season heat", "County polygon-overlap growing-season heat"), ("Growing-season precipitation", "County polygon-overlap growing-season precipitation")]),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Corn} & \multicolumn{2}{c}{Soybean} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Benchmark & Estimate & s.e. & Estimate & s.e. \\",
        r"\midrule",
    ]
    for group_index, (group, benchmarks) in enumerate(benchmark_groups):
        if group_index:
            lines.append(r"\addlinespace")
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{group}}}}}" + r" \\")
        for label, benchmark in benchmarks:
            corn_row = indexed.loc[("Corn", benchmark)]
            soy_row = indexed.loc[("Soybean", benchmark)]
            lines.append(
                f"{label} & {estimate_with_marker(corn_row['estimate'], corn_row['p_value'])} "
                f"& ({corn_row['standard_error']:.4f}) "
                f"& {estimate_with_marker(soy_row['estimate'], soy_row['p_value'])} "
                f"& ({soy_row['standard_error']:.4f})" + r" \\"
            )
    corn_counts = table.loc[table["crop"].eq("Corn")].iloc[0]
    soy_counts = table.loc[table["crop"].eq("Soybean")].iloc[0]
    lines.extend([
        r"\midrule",
        r"County fixed effects & \multicolumn{2}{c}{Yes} & \multicolumn{2}{c}{Yes} \\",
        r"State-year fixed effects & \multicolumn{2}{c}{Yes} & \multicolumn{2}{c}{Yes} \\",
        f"Observations & \\multicolumn{{2}}{{c}}{{{len(stencil):,}}} & \\multicolumn{{2}}{{c}}{{{len(soybean):,}}}" + r" \\",
        f"Counties & \\multicolumn{{2}}{{c}}{{{int(corn_counts['counties']):,}}} & \\multicolumn{{2}}{{c}}{{{int(soy_counts['counties']):,}}}" + r" \\",
        f"States & \\multicolumn{{2}}{{c}}{{{int(corn_counts['states'])}}} & \\multicolumn{{2}}{{c}}{{{int(soy_counts['states'])}}}" + r" \\",
        r"\bottomrule", r"\end{tabular}"
    ])
    (WORK / "tab_scalar_bench.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

def cluster_ols(outcome: np.ndarray, design: np.ndarray, states: np.ndarray, terms: list[str]) -> pd.DataFrame:
    coefficient = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ coefficient
    inverse = np.linalg.inv(design.T @ design)
    meat = np.zeros((design.shape[1], design.shape[1]))
    labels = np.unique(states.astype(str))
    for label in labels:
        selected = states.astype(str) == label
        score = design[selected].T @ residual[selected]
        meat += np.outer(score, score)
    n, k, groups = len(outcome), design.shape[1], len(labels)
    correction = (groups / (groups - 1.0)) * ((n - 1.0) / (n - k))
    standard_error = np.sqrt(np.diag(correction * inverse @ meat @ inverse))
    p_value = 2 * stats.t.sf(np.abs(coefficient / standard_error), df=groups - 1)
    return pd.DataFrame({"term": terms, "estimate": coefficient, "standard_error": standard_error, "p_value": p_value})


def build_bridge_regression() -> None:
    panels = {
        "Corn": monthly.merge_area_heat(monthly.read_processed("corn_prism_scalar_orthogonal_panel.csv")),
        "Soybean": monthly.merge_area_heat(monthly.read_processed("soybean_nass_control_panel.csv")),
    }
    specifications = [
        ("(1)", ["area_heat_jul_aug"], ["County-area July--August heat"]),
        ("(2)", ["area_heat_jul_aug", "outside_ring_jul_aug"], ["County-area July--August heat", "Outside-ring July--August heat"]),
        ("(3)", ["area_heat_jul_aug", "outside_ring_jul_aug", "area_growing_precip"], ["County-area July--August heat", "Outside-ring July--August heat", "Growing-season precipitation"]),
    ]
    records = []
    models_by_crop: dict[str, dict[str, pd.DataFrame]] = {}
    counts_by_crop: dict[str, dict[str, int]] = {}
    for crop, panel in panels.items():
        panel = panel.copy()
        panel["outside_ring_jul_aug"] = panel[["so_outside_ring_m07", "so_outside_ring_m08"]].mean(axis=1)
        models: dict[str, pd.DataFrame] = {}
        groups = monthly.fe_groups(panel, "county_stateyear")
        states = panel["state_fips"].astype(str).to_numpy()
        for name, columns, terms in specifications:
            residual = core.demean_by_group(panel[["log_yield", *columns]].to_numpy(float), groups)
            model = cluster_ols(residual[:, 0], residual[:, 1:], states, terms)
            model["model"] = name
            model["crop"] = crop
            models[name] = model.set_index("term")
            records.append(model)
        models_by_crop[crop] = models
        counts_by_crop[crop] = {
            "observations": len(panel),
            "counties": panel["county_fips"].nunique(),
            "states": panel["state_fips"].nunique(),
        }
    pd.concat(records, ignore_index=True).to_csv(WORK / "bridge_regression.csv", index=False)
    model_names = [name for name, _, _ in specifications]
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Corn} & \multicolumn{3}{c}{Soybean} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & (1) & (2) & (3) & (4) & (5) & (6) \\",
        r"\midrule",
    ]
    terms = ["County-area July--August heat", "Outside-ring July--August heat", "Growing-season precipitation"]
    for term in terms:
        coefficient_row = [term]
        standard_error_row = [""]
        for crop in ["Corn", "Soybean"]:
            for name in model_names:
                model = models_by_crop[crop][name]
                if term in model.index:
                    coefficient_row.append(estimate_with_marker(model.loc[term, "estimate"], model.loc[term, "p_value"]))
                    standard_error_row.append(f"({model.loc[term, 'standard_error']:.4f})")
                else:
                    coefficient_row.append("")
                    standard_error_row.append("")
        lines.extend([" & ".join(coefficient_row) + r" \\", " & ".join(standard_error_row) + r" \\"])
    corn_counts = counts_by_crop["Corn"]
    soybean_counts = counts_by_crop["Soybean"]
    lines.extend(
        [
            r"\midrule",
            r"County fixed effects & \multicolumn{3}{c}{Yes} & \multicolumn{3}{c}{Yes} \\",
            r"State-year fixed effects & \multicolumn{3}{c}{Yes} & \multicolumn{3}{c}{Yes} \\",
            f"Observations & \\multicolumn{{3}}{{c}}{{{corn_counts['observations']:,}}} & \\multicolumn{{3}}{{c}}{{{soybean_counts['observations']:,}}}" + r" \\",
            f"Counties & \\multicolumn{{3}}{{c}}{{{corn_counts['counties']:,}}} & \\multicolumn{{3}}{{c}}{{{soybean_counts['counties']:,}}}" + r" \\",
            f"States & \\multicolumn{{3}}{{c}}{{{corn_counts['states']}}} & \\multicolumn{{3}}{{c}}{{{soybean_counts['states']}}}" + r" \\",
        ]
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (WORK / "tab_bridge.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

def add_desc(rows: list[dict[str, object]], panel: str, variable: str, sample: str, values: pd.Series, unit: str) -> None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    rows.append(
        {
            "panel": panel,
            "variable": variable,
            "sample": sample,
            "n": int(len(numeric)),
            "mean": float(numeric.mean()) if len(numeric) else np.nan,
            "sd": float(numeric.std(ddof=1)) if len(numeric) > 1 else np.nan,
            "p10": float(numeric.quantile(0.10)) if len(numeric) else np.nan,
            "p90": float(numeric.quantile(0.90)) if len(numeric) else np.nan,
            "unit": unit,
        }
    )


def build_descriptive_tables() -> None:
    corn = read_csv(PROCESSED / "corn_prism_area_overlap_panel.csv", dtype={"county_fips": str, "state_fips": str})
    corn_scores = read_csv(PROCESSED / "corn_prism_scalar_orthogonal_panel.csv", dtype={"county_fips": str, "state_fips": str})
    soybean = read_csv(PROCESSED / "soybean_nass_control_panel.csv", dtype={"county_fips": str, "state_fips": str})
    soybean_weather = monthly.merge_area_heat(soybean)
    controls = read_csv(PROCESSED / "corn_nass_mechanism_panel.csv", dtype={"county_fips": str, "state_fips": str})
    rows: list[dict[str, object]] = []

    add_desc(rows, "A. Corn sample", "Yield", "Corn panel", corn["yield_bu_acre"], "bushels per acre")
    add_desc(rows, "A. Corn sample", "Log yield", "Corn panel", corn["log_yield"], "log yield")
    add_desc(rows, "A. Corn sample", "Baseline crop acreage intensity", "Corn controls", controls["baseline_corn_intensity"], "share")
    add_desc(rows, "A. Corn sample", "County-area July-August heat", "Corn panel", corn[["overlap_heat30_m07", "overlap_heat30_m08"]].mean(axis=1), "degrees Celsius")
    add_desc(rows, "A. Corn sample", "Outside-ring July heat", "Corn panel", corn_scores["so_outside_ring_m07"], "degrees Celsius")
    add_desc(rows, "A. Corn sample", "Outside-ring August heat", "Corn panel", corn_scores["so_outside_ring_m08"], "degrees Celsius")
    add_desc(rows, "A. Corn sample", "Outside-ring July-August average", "Corn panel", corn_scores[["so_outside_ring_m07", "so_outside_ring_m08"]].mean(axis=1), "degrees Celsius")
    add_desc(rows, "A. Corn sample", "County-area growing-season heat", "Corn panel", corn[[f"overlap_heat30_m{month:02d}" for month in range(4, 10)]].mean(axis=1), "degrees Celsius")
    add_desc(rows, "A. Corn sample", "County-area growing-season precipitation", "Corn panel", corn[[f"overlap_pptin_m{month:02d}" for month in range(4, 10)]].sum(axis=1), "inches")

    add_desc(rows, "B. Soybean sample", "Yield", "Soybean panel", soybean["yield_bu_acre"], "bushels per acre")
    add_desc(rows, "B. Soybean sample", "Log yield", "Soybean panel", soybean["log_yield"], "log yield")
    add_desc(rows, "B. Soybean sample", "Baseline crop acreage intensity", "Soybean controls", soybean["baseline_soybean_intensity"], "share")
    add_desc(rows, "B. Soybean sample", "County-area July-August heat", "Soybean panel", soybean_weather[["overlap_heat30_m07", "overlap_heat30_m08"]].mean(axis=1), "degrees Celsius")
    add_desc(rows, "B. Soybean sample", "Outside-ring July heat", "Soybean panel", soybean["so_outside_ring_m07"], "degrees Celsius")
    add_desc(rows, "B. Soybean sample", "Outside-ring August heat", "Soybean panel", soybean["so_outside_ring_m08"], "degrees Celsius")
    add_desc(rows, "B. Soybean sample", "Outside-ring July-August average", "Soybean panel", soybean[["so_outside_ring_m07", "so_outside_ring_m08"]].mean(axis=1), "degrees Celsius")
    add_desc(rows, "B. Soybean sample", "County-area growing-season heat", "Soybean panel", soybean_weather[[f"overlap_heat30_m{month:02d}" for month in range(4, 10)]].mean(axis=1), "degrees Celsius")
    add_desc(rows, "B. Soybean sample", "County-area growing-season precipitation", "Soybean panel", soybean_weather[[f"overlap_pptin_m{month:02d}" for month in range(4, 10)]].sum(axis=1), "inches")

    add_desc(rows, "A. Corn sample", "Soil water capacity", "Corn controls", controls["soil_aws0150wta_muacres_weighted"], "centimeters of water")
    add_desc(rows, "A. Corn sample", "Reported irrigation indicator", "Corn controls", controls["corn_irrigated_any"], "0 or 1")
    add_desc(rows, "A. Corn sample", "Reported irrigation share", "Corn controls", controls["corn_irrig_share"], "share")
    add_desc(rows, "A. Corn sample", "Baseline July-August heat", "Corn controls", controls["baseline_jul_aug_heat"], "degrees Celsius")
    add_desc(rows, "A. Corn sample", "Baseline growing-season precipitation", "Corn controls", controls["baseline_growing_precip"], "inches")
    add_desc(rows, "A. Corn sample", "Baseline yield", "Corn controls", controls["baseline_yield"], "bushels per acre")

    add_desc(rows, "B. Soybean sample", "Soil water capacity", "Soybean controls", soybean["soil_aws0150wta_muacres_weighted"], "centimeters of water")
    add_desc(rows, "B. Soybean sample", "Reported irrigation indicator", "Soybean controls", soybean["soybean_irrigated_any"], "0 or 1")
    add_desc(rows, "B. Soybean sample", "Reported irrigation share", "Soybean controls", soybean["soybean_irrig_share"], "share")
    add_desc(rows, "B. Soybean sample", "Baseline July-August heat", "Soybean controls", soybean["baseline_jul_aug_heat"], "degrees Celsius")
    add_desc(rows, "B. Soybean sample", "Baseline growing-season precipitation", "Soybean controls", soybean["baseline_growing_precip"], "inches")
    add_desc(rows, "B. Soybean sample", "Baseline yield", "Soybean controls", soybean["baseline_soybean_yield_raw"], "bushels per acre")

    description = pd.DataFrame(rows)
    description.to_csv(WORK / "descriptive_statistics.csv", index=False)

    core_specs = {
        "Panel A: Corn sample": [
            ("Yield", "Corn panel"),
            ("Baseline crop acreage intensity", "Corn controls"),
            ("County-area July-August heat", "Corn panel"),
            ("County-area growing-season precipitation", "Corn panel"),
            ("Soil water capacity", "Corn controls"),
            ("Reported irrigation indicator", "Corn controls"),
        ],
        "Panel B: Soybean sample": [
            ("Yield", "Soybean panel"),
            ("Baseline crop acreage intensity", "Soybean controls"),
            ("County-area July-August heat", "Soybean panel"),
            ("County-area growing-season precipitation", "Soybean panel"),
            ("Soil water capacity", "Soybean controls"),
            ("Reported irrigation indicator", "Soybean controls"),
        ],
    }
    lines = [
        r"\begin{tabular}{@{}lrrrrrl@{}}",
        r"\toprule",
        r"Variable & N & Mean & S.D. & P10 & P90 & Unit \\",
        r"\midrule",
    ]
    panel_labels = list(core_specs)
    for panel_index, (panel_label, specs) in enumerate(core_specs.items()):
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{panel_label}}}}}" + r" \\")
        for variable, sample in specs:
            selected = description.loc[description["variable"].eq(variable) & description["sample"].eq(sample)]
            if len(selected) != 1:
                raise ValueError(f"Expected one descriptive row for {variable} in {sample}.")
            record = selected.iloc[0]
            label = tex_escape(variable)
            lines.append(
                f"{label} & {int(record['n']):,} & {fmt_number(record['mean'])} & {fmt_number(record['sd'])} "
                f"& {fmt_number(record['p10'])} & {fmt_number(record['p90'])} & {tex_escape(record['unit'])}" + r" \\"
            )
        if panel_index < len(panel_labels) - 1:
            lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (WORK / "tab_desc_core.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    appendix_panels = [
        ("A. Corn sample", "Expanded descriptive statistics: corn panel", "tab:desc_stats_appendix_corn"),
        ("B. Soybean sample", "Expanded descriptive statistics: soybean panel", "tab:desc_stats_appendix_soybean"),
    ]
    lines = []
    for panel, caption, label in appendix_panels:
        panel_rows = description.loc[description["panel"].eq(panel)]
        lines.extend(
            [
                r"\begin{table}[H]",
                r"\centering",
                f"\\caption{{{caption}}}\\label{{{label}}}",
                r"\scriptsize",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.27\textwidth}>{\raggedright\arraybackslash}p{0.14\textwidth}rrrrr>{\raggedright\arraybackslash}p{0.14\textwidth}@{}}",
                r"\toprule",
                r"Variable & Sample & N & Mean & S.D. & P10 & P90 & Unit \\",
                r"\midrule",
            ]
        )
        for row in panel_rows.to_dict("records"):
            lines.append(
                f"{tex_label(row['variable'])} & {tex_escape(row['sample'])} & {int(row['n']):,} & "
                f"{fmt_number(row['mean'])} & {fmt_number(row['sd'])} & {fmt_number(row['p10'])} & "
                f"{fmt_number(row['p90'])} & {tex_escape(row['unit'])}" + r" \\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}%", r"}"])
        common_note = (
            "Heat is the positive part of PRISM monthly maximum temperature minus 30 degrees Celsius. "
            "Soil water capacity is the mapunit-acre-weighted NRCS available water storage over 0--150 cm, measured in centimeters of water."
        )
        if panel == "A. Corn sample":
            note = f"The table groups outcome, weather, and agronomic variables for the full 2000--2024 corn estimation panel. {common_note}"
        else:
            note = (
                "The table groups the corresponding variables for the full 2000--2024 soybean estimation panel. "
                "County-area weather uses the same polygon-overlap construction as in the corn panel. "
                "The baseline-yield row summarizes the raw observed variable; the agronomic regression median-fills its missing values and includes a missing-value indicator. "
                f"{common_note}"
            )
        lines.extend(
            [
                r"\begin{minipage}{0.94\textwidth}",
                f"\\footnotesize Notes: {note}",
                r"\end{minipage}",
                r"\end{table}",
                "",
            ]
        )
    (WORK / "tab_desc_app.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

def choose_example_county() -> tuple[str, str]:
    panel = read_csv(PROCESSED / "corn_prism_area_overlap_panel.csv", dtype={"county_fips": str}, usecols=["county_fips", "state_alpha", "county_name"])
    diagnostics = read_csv(INTERMEDIATE / "county_prism_scalar_orthogonal_pattern_diagnostics.csv", dtype={"county_fips": str})
    diagnostics = diagnostics.loc[diagnostics["pattern"].eq("outside_ring")].merge(panel.drop_duplicates("county_fips"), on="county_fips", how="left")
    candidates = diagnostics.loc[diagnostics["state_alpha"].isin({"IA", "IL", "IN", "NE", "MN", "MO", "OH", "WI", "SD", "KS"})].copy()
    candidates["distance"] = (candidates["n_overlap_cells"] - candidates["n_overlap_cells"].median()).abs() + (candidates["n_ring_cells"] - candidates["n_ring_cells"].median()).abs()
    row = candidates.sort_values(["distance", "n_ring_cells"]).iloc[0]
    return str(row["county_fips"]), f"{str(row['county_name']).title()}, {row['state_alpha']}"


def draw_grid(axis, cells: pd.DataFrame, color: str, size: int = 70, label: str | None = None, edgecolor: str = "none", linewidth: float = 0.0, marker: str = "s") -> None:
    if not cells.empty:
        axis.scatter(cells["col"], -cells["row"], marker=marker, s=size, color=color, edgecolors=edgecolor, linewidths=linewidth, label=label)


def build_exposure_figure() -> None:
    overlap = read_csv(INTERMEDIATE / "county_prism_polygon_overlap_weights.csv", dtype={"county_fips": str})
    patterns = read_csv(INTERMEDIATE / "county_prism_scalar_orthogonal_pattern_weights.csv", dtype={"county_fips": str})
    county, _ = choose_example_county()
    inside = overlap.loc[overlap["county_fips"].eq(county)]
    ring = patterns.loc[patterns["county_fips"].eq(county) & patterns["pattern"].eq("outside_ring")]
    all_cells = pd.concat([inside[["row", "col"]], ring[["row", "col"]]], ignore_index=True).drop_duplicates()
    figure, axes = plt.subplots(2, 2, figsize=(8.2, 7.4))
    axes = axes.ravel()
    draw_grid(axes[0], all_cells, "#eeeeee", 60, edgecolor="#b3b3b3", linewidth=0.15)
    draw_grid(axes[0], inside, "#666666", 62, "county cells", "#111111", 0.25)
    draw_grid(axes[0], ring, "#f7f7f7", 62, "outside ring", "#111111", 0.55, "D")
    axes[0].set_title("A. PRISM grid around a county")
    axes[1].scatter(inside["col"], -inside["row"], c=inside["weight"], marker="s", s=72, cmap="Greys", edgecolors="#111111", linewidths=0.25)
    axes[1].set_title("B. Scalar map: weighted county average")
    draw_grid(axes[2], inside, "#d9d9d9", 58, "county scalar support", "#777777", 0.18)
    draw_grid(axes[2], ring, "#3f3f3f", 68, "outside-ring cells", "#111111", 0.35, "D")
    axes[2].set_title("C. Nearby outside-county cells")
    draw_grid(axes[3], inside, "#d9d9d9", 58, edgecolor="#777777", linewidth=0.18)
    draw_grid(axes[3], ring, "#3f3f3f", 68, edgecolor="#111111", linewidth=0.35, marker="D")
    axes[3].set_title("D. Held-fixed movement: outside heat changes")
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_frame_on(False)
    figure.tight_layout()
    figure.savefig(WORK / "fig_exposure.pdf")
    plt.close(figure)


def build_sample_figure() -> None:
    centroids = read_csv(INTERMEDIATE / "county_centroids_for_spatial_inference.csv", dtype={"county_fips": str})
    boundaries = read_csv(INTERMEDIATE / "contiguous_us_state_boundaries.csv", dtype={"state_fips": str})
    crop_sources = [
        ("A. Corn", "corn_nass_mechanism_panel.csv", "baseline_corn_intensity"),
        ("B. Soybean", "soybean_nass_control_panel.csv", "baseline_soybean_intensity"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharex=True, sharey=True)
    scatter = None
    for axis, (title, filename, intensity_column) in zip(axes, crop_sources):
        for _, boundary in boundaries.groupby("segment", sort=False):
            axis.plot(
                boundary["lon"],
                boundary["lat"],
                color="#b3b3b3",
                linewidth=0.45,
                zorder=0,
            )
        controls = read_csv(
            PROCESSED / filename,
            dtype={"county_fips": str},
            usecols=["county_fips", intensity_column],
        ).drop_duplicates("county_fips")
        frame = centroids.merge(controls, on="county_fips", how="inner")
        frame = frame.loc[frame["lon"].between(-125, -66) & frame["lat"].between(24, 50)].copy()
        high = frame[intensity_column] >= frame[intensity_column].quantile(0.90)
        scatter = axis.scatter(
            frame["lon"],
            frame["lat"],
            c=frame[intensity_column],
            cmap="Greys",
            s=10,
            edgecolors="#4d4d4d",
            linewidths=0.12,
            vmin=0,
            vmax=0.5,
            zorder=2,
        )
        axis.scatter(
            frame.loc[high, "lon"],
            frame.loc[high, "lat"],
            facecolors="none",
            edgecolors="#000000",
            s=24,
            linewidths=0.7,
            zorder=3,
        )
        axis.set_xlim(-125, -66)
        axis.set_ylim(24, 50)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_frame_on(False)
        axis.set_title(title)
    if scatter is None:
        raise ValueError("No crop sample was available for the sample geography figure.")
    figure.subplots_adjust(left=0.01, right=0.87, top=0.90, bottom=0.02, wspace=0.03)
    colorbar_axis = figure.add_axes([0.90, 0.14, 0.018, 0.72])
    colorbar = figure.colorbar(scatter, cax=colorbar_axis, extend="max")
    colorbar.set_ticks(np.arange(0.1, 0.51, 0.1))
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    colorbar.set_label("Baseline acreage intensity (% of county land area)")

    figure.savefig(WORK / "fig_sample.pdf")
    plt.close(figure)

def build_direction_figure() -> None:
    patterns = read_csv(INTERMEDIATE / "county_prism_scalar_orthogonal_pattern_weights.csv", dtype={"county_fips": str})
    counts = patterns.loc[patterns["pattern"].eq("border_vs_interior")].groupby("county_fips").size()
    county = str(counts.sort_values().index[len(counts) // 2])
    subset = patterns.loc[patterns["county_fips"].eq(county)]
    figure, axes = plt.subplots(2, 2, figsize=(8.5, 7.2), constrained_layout=True)
    colormap = LinearSegmentedColormap.from_list("bw_diverging", ["#1f1f1f", "#ffffff", "#1f1f1f"])
    for axis, pattern in zip(axes.ravel(), PATTERNS):
        grid = subset.loc[subset["pattern"].eq(pattern)].pivot_table(index="row", columns="col", values="weight", aggfunc="sum")
        values = grid.to_numpy()
        limit = float(np.nanmax(np.abs(values)))
        image = axis.imshow(values, cmap=colormap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="equal")
        for row, column in zip(*np.where(np.isfinite(values) & (values < -1e-14))):
            axis.add_patch(Rectangle((column - 0.5, row - 0.5), 1.0, 1.0, facecolor="none", edgecolor="#4d4d4d", hatch="////", linewidth=0.0))
        axis.set_title(PATTERN_LABELS[pattern])
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.savefig(WORK / "fig_dirs.png", dpi=220)
    plt.close(figure)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    build_scalar_benchmarks()
    build_bridge_regression()
    build_descriptive_tables()
    build_exposure_figure()
    build_sample_figure()
    build_direction_figure()
    print("Wrote registered descriptive tables, benchmarks, bridge regression, and figures.", flush=True)


if __name__ == "__main__":
    main()
