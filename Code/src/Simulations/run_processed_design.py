#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = list(range(4, 10))
PATTERNS = ["outside_ring", "border_vs_interior", "west_minus_east", "south_minus_north"]
SEED = 20260609


def find_replication_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "replication"
        if (candidate / "Cleaned_Data" / "processed").is_dir():
            return candidate
        if (parent / "Cleaned_Data" / "processed").is_dir():
            return parent
    raise FileNotFoundError("Could not locate the replication package root.")


ROOT = find_replication_root()
PROCESSED = ROOT / "Cleaned_Data" / "processed"
OUTPUT = ROOT / "Work" / "Simulations"
sys.path.insert(0, str(ROOT / "Code" / "src"))
import estimation_core as core  # noqa: E402


def write_tex(path: Path, table: pd.DataFrame) -> None:
    labels = {
        "FAER augmented exposure regression": "FAER augmented exposure regression",
        "County-area scalar map": "County-area scalar map (implied target loading)",
        "Oracle signal-index regression": "Oracle signal-index regression",
    }
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", "Method & Mean/implied value & Target & Mean deviation & RMSE " + r"\\", r"\midrule"]
    for row in table.to_dict("records"):
        rmse = "--" if row["method"] == "County-area scalar map" else f"{row['rmse']:.4f}"
        lines.append(
            f"{labels[row['method']]} & {row['mean_effect']:.4f} & {row['target']:.4f} & {row['bias']:.4f} & {rmse} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_design() -> tuple[pd.DataFrame, list[str]]:
    area = pd.read_csv(PROCESSED / "corn_prism_area_overlap_panel.csv", dtype={"county_fips": str, "state_fips": str})
    score = pd.read_csv(PROCESSED / "corn_prism_scalar_orthogonal_panel.csv", dtype={"county_fips": str, "state_fips": str})
    keys = ["county_fips", "state_fips", "year"]
    score_cols = [f"so_{pattern}_m{month:02d}" for month in MONTHS for pattern in PATTERNS]
    heat_cols = ["overlap_heat30_m07", "overlap_heat30_m08"]
    panel = score[keys + score_cols].merge(area[keys + heat_cols], on=keys, how="inner")
    panel["county_heat"] = panel[heat_cols].mean(axis=1)
    return panel.sort_values(["county_fips", "year"]).reset_index(drop=True), score_cols


def residualized_design(panel: pd.DataFrame, score_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    groups = panel[["county_fips"]].astype(str).copy()
    groups["state_year"] = panel["state_fips"].astype(str) + "_" + panel["year"].astype(str)
    values = panel[["county_heat", *score_cols]].to_numpy(float)
    values = core.demean_by_group(values, groups.to_numpy(), max_iter=80)
    x = values[:, [0]]
    scores = values[:, 1:]
    denominator = float((x.T @ x).item())
    scores_given_x = scores - x @ ((x.T @ scores) / denominator)
    singular_values = np.linalg.svd(scores_given_x / scores_given_x.std(axis=0, ddof=1), compute_uv=False)
    tolerance = singular_values[0] * max(scores_given_x.shape) * np.finfo(float).eps
    rank = int(np.sum(singular_values > tolerance))
    return x, scores, scores_given_x, rank


def run(reps: int, seed: int) -> pd.DataFrame:
    panel, score_cols = load_design()
    x, scores, scores_given_x, score_rank = residualized_design(panel, score_cols)
    if score_rank != len(score_cols):
        raise RuntimeError(f"Expected full 24-coordinate corn score rank; found {score_rank}.")
    index = {name: j for j, name in enumerate(score_cols)}
    gamma = np.zeros(len(score_cols))
    gamma[index["so_outside_ring_m07"]] = -0.06
    gamma[index["so_outside_ring_m08"]] = -0.06
    target = np.zeros(len(score_cols))
    target[index["so_outside_ring_m07"]] = 0.5
    target[index["so_outside_ring_m08"]] = 0.5
    target_value = float(target @ gamma)
    beta = -0.10
    design = np.column_stack([x, scores])
    theta = np.r_[beta, gamma]
    signal = design @ theta
    signal_sd = float(signal.std(ddof=1))
    oracle_map = signal[:, None]
    rng = np.random.default_rng(seed)
    groups = panel[["county_fips"]].astype(str).copy()
    groups["state_year"] = panel["state_fips"].astype(str) + "_" + panel["year"].astype(str)
    groups_array = groups.to_numpy()
    records: list[dict[str, float | int | str]] = []
    for rep in range(reps):
        noise = rng.normal(scale=0.35 * signal_sd, size=len(panel))
        noise = core.demean_by_group(noise, groups_array, max_iter=80)
        y = signal + noise
        augmented = np.linalg.lstsq(design, y, rcond=None)[0]
        faer_effect = float(target @ augmented[1:])
        scalar_slope = float(np.linalg.lstsq(x, y, rcond=None)[0][0])
        oracle_slope = float(np.linalg.lstsq(oracle_map, y, rcond=None)[0][0])
        for method, effect in (
            ("FAER augmented exposure regression", faer_effect),
            ("County-area scalar map", 0.0 * scalar_slope),
            ("Oracle signal-index regression", oracle_slope * target_value),
        ):
            records.append({"rep": rep, "method": method, "assigned_effect": effect, "target": target_value, "score_rank": score_rank})
    replications = pd.DataFrame(records)
    summary = (
        replications.assign(error=lambda data: data["assigned_effect"] - data["target"])
        .groupby("method", as_index=False)
        .agg(
            mean_effect=("assigned_effect", "mean"),
            target=("target", "mean"),
            bias=("error", "mean"),
            rmse=("error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            score_rank=("score_rank", "first"),
        )
    )
    summary.loc[summary["method"].eq("County-area scalar map"), "rmse"] = np.nan
    order = {"FAER augmented exposure regression": 0, "County-area scalar map": 1, "Oracle signal-index regression": 2}
    summary["order"] = summary["method"].map(order)
    summary = summary.sort_values("order").drop(columns="order").reset_index(drop=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    replications.to_csv(OUTPUT / "processed_design_replications.csv", index=False)
    summary.to_csv(OUTPUT / "processed_design_summary.csv", index=False)
    write_tex(OUTPUT / "table_processed_design.tex", summary)
    manifest = pd.DataFrame([
        {"item": "replications", "value": reps},
        {"item": "seed", "value": seed},
        {"item": "monthly_score_coordinates", "value": len(score_cols)},
        {"item": "rank_rule", "value": "standard numerical tolerance"},
        {"item": "score_rank_after_fixed_effects_and_county_heat", "value": score_rank},
        {"item": "target", "value": target_value},
        {"item": "noise_sd_relative_to_signal", "value": 0.35},
    ])
    manifest.to_csv(OUTPUT / "processed_design_manifest.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.reps < 1:
        raise ValueError("reps must be positive")
    print(run(args.reps, args.seed).to_string(index=False))


if __name__ == "__main__":
    main()
