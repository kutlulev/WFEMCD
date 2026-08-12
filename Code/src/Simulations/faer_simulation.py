#!/usr/bin/env python3
"""
Field-Augmented Exposure Regression simulations.

This script is intentionally self-contained. It generates synthetic policy-field
shocks, estimates the supported Riesz exposure representer, compares scalar
exposure regressions, and writes the simulation tables used by the appendix.

The replication runner invokes this script from the package root. When run directly,
use:
    python Code/src/Simulations/faer_simulation.py --reps 1000 --seed 20260607

The default working folder is Work/Simulations/Generic.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


DEFAULT_OUTPUT = Path(__file__).resolve().parents[3] / "Work" / "Simulations" / "Generic"


@dataclass
class SimConfig:
    d: int = 60
    r: int = 8
    T: int = 300
    sigma: float = 0.4
    ridge: float = 1e-6
    unsupported_share: float = 0.35
    seed: int = 0


def gaussian_kernel(grid: np.ndarray, centers: List[float], scales: List[float], weights: List[float]) -> np.ndarray:
    v = np.zeros_like(grid, dtype=float)
    for c, s, w in zip(centers, scales, weights):
        v += w * np.exp(-0.5 * ((grid - c) / s) ** 2)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("zero kernel")
    return v / norm


def sine_basis(d: int, r: int) -> np.ndarray:
    x = np.linspace(0, 1, d)
    cols = []
    for j in range(1, r + 1):
        if j % 2 == 1:
            col = np.sin(np.pi * ((j + 1) // 2) * x)
        else:
            col = np.cos(np.pi * (j // 2) * x)
        cols.append(col)
    B = np.column_stack(cols)
    Q, _ = np.linalg.qr(B)
    return Q[:, :r]


def make_design(cfg: SimConfig) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    x = np.linspace(0, 1, cfg.d)
    B = sine_basis(cfg.d, cfg.r)
    eig = np.linspace(1.0, 0.25, cfg.r)
    factors = rng.normal(size=(cfg.T, cfg.r)) * np.sqrt(eig)
    S = factors @ B.T

    gamma = gaussian_kernel(x, centers=[0.22, 0.68], scales=[0.075, 0.11], weights=[1.0, -0.65])
    wrong_w = gaussian_kernel(x, centers=[0.48], scales=[0.24], weights=[1.0])

    coeff = np.sin(np.arange(1, cfg.r + 1)) + 0.35 * np.cos(2 * np.arange(1, cfg.r + 1))
    d_supp_raw = B @ coeff
    d_supp = d_supp_raw / np.linalg.norm(d_supp_raw)

    high = np.sin(17 * np.pi * x) + 0.5 * np.cos(23 * np.pi * x)
    high = high - B @ (B.T @ high)
    high = high / np.linalg.norm(high)
    d_star = (1 - cfg.unsupported_share) * d_supp + cfg.unsupported_share * high
    d_star = d_star / np.linalg.norm(d_star)
    P = B @ B.T
    d_proj = P @ d_star
    support_share = np.linalg.norm(d_proj) / np.linalg.norm(d_star)
    y = S @ gamma + cfg.sigma * rng.normal(size=cfg.T)
    return {
        "grid": x,
        "B": B,
        "S": S,
        "gamma": gamma,
        "wrong_w": wrong_w,
        "d_star": d_star,
        "d_proj": d_proj,
        "support_share": np.array(support_share),
        "y": y,
    }


def estimate_faer(S: np.ndarray, y: np.ndarray, d: np.ndarray, ridge: float) -> Tuple[float, np.ndarray]:

    Sc = S - S.mean(axis=0)
    yc = y - y.mean()
    T, dim = Sc.shape
    Sigma = Sc.T @ Sc / T
    h = Sc.T @ yc / T
    gamma_hat = np.linalg.solve(Sigma + ridge * np.eye(dim), h)
    tau_hat = float(d @ gamma_hat)
    return tau_hat, gamma_hat


def estimate_faer_support_basis(S: np.ndarray, y: np.ndarray, d: np.ndarray, B: np.ndarray) -> Tuple[float, np.ndarray]:

    X = S @ B
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    coef = np.linalg.solve(Xc.T @ Xc, Xc.T @ yc)
    gamma_hat = B @ coef
    return float(d @ gamma_hat), gamma_hat


def scalar_exposure_estimate(S: np.ndarray, y: np.ndarray, d: np.ndarray, w: np.ndarray) -> float:
    x = S @ w
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(xc @ xc)
    if denom <= 1e-14:
        return np.nan
    b = float(xc @ yc / denom)
    return b * float(w @ d)


def pca_scalar_estimate(S: np.ndarray, y: np.ndarray, d: np.ndarray) -> float:
    Sc = S - S.mean(axis=0)
    _, _, vt = np.linalg.svd(Sc, full_matrices=False)
    w = vt[0]
    return scalar_exposure_estimate(S, y, d, w)


def one_rep(cfg: SimConfig) -> Dict[str, float]:
    data = make_design(cfg)
    S, y = data["S"], data["y"]
    gamma, d_star, d_proj, wrong_w, B = data["gamma"], data["d_star"], data["d_proj"], data["wrong_w"], data["B"]
    tau_total = float(gamma @ d_star)
    tau_supported = float(gamma @ d_proj)
    tau_unsupported = float(gamma @ (d_star - d_proj))
    support_share = float(data["support_share"])

    tau_faer, gamma_hat = estimate_faer(S, y, d_proj, cfg.ridge)
    tau_faer_basis, gamma_basis = estimate_faer_support_basis(S, y, d_proj, B)
    tau_wrong = scalar_exposure_estimate(S, y, d_proj, wrong_w)
    tau_true_scalar = scalar_exposure_estimate(S, y, d_proj, gamma)
    tau_pca = pca_scalar_estimate(S, y, d_proj)

    tau_naive_total, _ = estimate_faer(S, y, d_star, cfg.ridge)
    Bbound = np.linalg.norm(gamma)
    bound_width = 2 * Bbound * np.linalg.norm(d_star - d_proj)
    return {
        "d": cfg.d,
        "r": cfg.r,
        "T": cfg.T,
        "unsupported_share": cfg.unsupported_share,
        "support_share": support_share,
        "tau_total": tau_total,
        "tau_supported": tau_supported,
        "tau_unsupported": tau_unsupported,
        "faer_ridge": tau_faer,
        "faer_basis_oracle_support": tau_faer_basis,
        "scalar_misspecified_map": tau_wrong,
        "scalar_true_map_oracle": tau_true_scalar,
        "scalar_pca": tau_pca,
        "naive_total_from_supported": tau_naive_total,
        "bound_width": bound_width,
        "gamma_l2_error_ridge": float(np.linalg.norm(gamma_hat - (B @ (B.T @ gamma)))),
        "gamma_l2_error_basis": float(np.linalg.norm(gamma_basis - (B @ (B.T @ gamma)))),
    }


def summarize(df: pd.DataFrame, target_col: str = "tau_supported") -> pd.DataFrame:
    methods = [
        "faer_ridge",
        "faer_basis_oracle_support",
        "scalar_misspecified_map",
        "scalar_true_map_oracle",
        "scalar_pca",
        "naive_total_from_supported",
    ]
    rows = []
    for key_cols, g in df.groupby(["design", "T", "d", "r", "unsupported_share"], dropna=False):
        target = g[target_col].mean()
        for m in methods:
            err = g[m] - g[target_col]
            replications = len(g)
            rmse = float(np.sqrt(np.mean(err**2)))
            squared_error = np.asarray(err, dtype=float) ** 2
            bias_mcse = float(np.std(err, ddof=1) / np.sqrt(replications))
            rmse_mcse = (
                float(np.std(squared_error, ddof=1) / np.sqrt(replications) / (2.0 * rmse))
                if rmse > 0
                else 0.0
            )
            rows.append({
                "design": key_cols[0],
                "T": key_cols[1],
                "d": key_cols[2],
                "r": key_cols[3],
                "unsupported_share": key_cols[4],
                "method": m,
                "replications": replications,
                "mean": g[m].mean(),
                "target": target,
                "bias": err.mean(),
                "bias_mcse": bias_mcse,
                "sd": g[m].std(ddof=1),
                "rmse": rmse,
                "rmse_mcse": rmse_mcse,
                "p05": g[m].quantile(0.05),
                "p50": g[m].quantile(0.50),
                "p95": g[m].quantile(0.95),
                "support_share_mean": g["support_share"].mean(),
                "bound_width_mean": g["bound_width"].mean(),
                "gamma_l2_error_basis": g["gamma_l2_error_basis"].mean(),
            })
    return pd.DataFrame(rows)


def run_designs(reps: int, seed: int) -> pd.DataFrame:
    all_rows = []
    base_seed = seed
    designs = []

    for T in [120, 300, 800]:
        designs.append(("sample_size", SimConfig(T=T, d=60, r=8, unsupported_share=0.35)))

    for r in [4, 8, 14]:
        designs.append(("support_rank", SimConfig(T=500, d=60, r=r, unsupported_share=0.35)))

    for us in [0.0, 0.35, 0.70]:
        designs.append(("unsupported_policy", SimConfig(T=500, d=60, r=8, unsupported_share=us)))

    for d in [40, 80, 120]:
        designs.append(("field_dimension", SimConfig(T=600, d=d, r=8, unsupported_share=0.35)))

    designs.append(("weak_support", SimConfig(T=250, d=80, r=16, unsupported_share=0.35, sigma=0.7)))

    for design_index, (design, cfg0) in enumerate(designs, start=1):
        for j in range(reps):
            cfg = SimConfig(**cfg0.__dict__)
            cfg.seed = base_seed + design_index * 1000000 + j
            row = one_rep(cfg)
            row["design"] = design
            row["rep"] = j
            all_rows.append(row)

    return pd.DataFrame(all_rows)


def write_tables(summary: pd.DataFrame, outdir: Path) -> None:
    method_labels = {
        "faer_basis_oracle_support": "FAER (oracle support)",
        "scalar_misspecified_map": "Scalar (misspecified map)",
        "scalar_true_map_oracle": "Scalar (true map oracle)",
        "scalar_pca": "Scalar (first PC)",
        "naive_total_from_supported": "Naive zero extension",
    }
    column_labels = {
        "T": "N",
        "r": "Rank",
        "unsupported_share": "Unsupported mixing weight",
        "method": "Method",
        "mean": "Mean",
        "bias": "Bias",
        "sd": "S.D.",
        "rmse": "RMSE",
        "support_share_mean": "Support share",
        "bound_width_mean": "Bound width",
    }

    def save_table(df: pd.DataFrame, name: str):
        table = df.copy()
        if "method" in table.columns:
            table["method"] = table["method"].replace(method_labels)
        table = table.rename(columns=column_labels)
        table.to_latex(outdir / f"{name}.tex", index=False, float_format="%.4f", escape=True)

    sample = summary[summary["design"] == "sample_size"]
    sample = sample[sample["method"].isin(["faer_basis_oracle_support", "scalar_misspecified_map", "scalar_true_map_oracle", "scalar_pca"])]
    save_table(sample[["T", "method", "mean", "bias", "sd", "rmse", "support_share_mean"]], "table_sample_size")

    support = summary[summary["design"] == "support_rank"]
    support = support[support["method"].isin(["faer_basis_oracle_support", "scalar_misspecified_map", "scalar_true_map_oracle"])]
    save_table(support[["r", "method", "mean", "bias", "sd", "rmse", "support_share_mean"]], "table_support_rank")

    unsup = summary[summary["design"] == "unsupported_policy"]
    unsup = unsup[unsup["method"].isin(["faer_basis_oracle_support", "naive_total_from_supported", "scalar_misspecified_map"])]
    save_table(unsup[["unsupported_share", "method", "mean", "bias", "sd", "rmse", "support_share_mean", "bound_width_mean"]], "table_unsupported_policy")


def write_compact_table(summary: pd.DataFrame, outdir: Path) -> None:
    """Write the compact simulation table used in the supplementary appendix."""
    def pick(design: str, method: str, key: str, value: float) -> pd.Series:
        rows = summary[
            summary["design"].eq(design)
            & summary["method"].eq(method)
            & np.isclose(summary[key].astype(float), float(value))
        ]
        if len(rows) != 1:
            raise RuntimeError(f"Expected one row for {design}, {method}, {key}={value}; found {len(rows)}")
        return rows.iloc[0]

    def f4(value: float) -> str:
        return f"{float(value):.4f}"

    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Setting & FAER bias & FAER RMSE & Misspecified-scalar bias & True-map scalar RMSE & Support ratio & Bound width \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Panel A. Sample size}} \\",
    ]
    for sample_size in [120, 300, 800]:
        faer = pick("sample_size", "faer_basis_oracle_support", "T", sample_size)
        scalar = pick("sample_size", "scalar_misspecified_map", "T", sample_size)
        oracle = pick("sample_size", "scalar_true_map_oracle", "T", sample_size)
        lines.append(
            f"$N={sample_size}$ & {f4(faer['bias'])} & {f4(faer['rmse'])} & "
            f"{f4(scalar['bias'])} & {f4(oracle['rmse'])} & {f4(faer['support_share_mean'])} & -- \\\\" 
        )

    lines.extend([
        r"\addlinespace",
        r"\multicolumn{7}{l}{\textit{Panel B. True support rank}} \\",
    ])
    for rank in [4, 8, 14]:
        faer = pick("support_rank", "faer_basis_oracle_support", "r", rank)
        scalar = pick("support_rank", "scalar_misspecified_map", "r", rank)
        oracle = pick("support_rank", "scalar_true_map_oracle", "r", rank)
        lines.append(
            f"$r={rank}$ & {f4(faer['bias'])} & {f4(faer['rmse'])} & "
            f"{f4(scalar['bias'])} & {f4(oracle['rmse'])} & {f4(faer['support_share_mean'])} & -- \\\\" 
        )

    lines.extend([
        r"\addlinespace",
        r"\multicolumn{7}{l}{\textit{Panel C. Unsupported target component}} \\",
    ])
    for mixing_weight in [0.0, 0.35, 0.70]:
        faer = pick("unsupported_policy", "faer_basis_oracle_support", "unsupported_share", mixing_weight)
        scalar = pick("unsupported_policy", "scalar_misspecified_map", "unsupported_share", mixing_weight)
        lines.append(
            f"Mixing weight {mixing_weight:.2f} & {f4(faer['bias'])} & {f4(faer['rmse'])} & "
            f"{f4(scalar['bias'])} & -- & {f4(faer['support_share_mean'])} & {f4(faer['bound_width_mean'])} \\\\" 
        )

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (outdir / "table_generic_simulations_compact.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260607)
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    replications = run_designs(args.reps, args.seed)
    expected = 13 * args.reps
    if len(replications) != expected:
        raise RuntimeError(f"Expected {expected} completed simulation draws; found {len(replications)}")
    summary = summarize(replications)
    replications.to_csv(outdir / "generic_simulation_replications.csv", index=False)
    summary.to_csv(outdir / "generic_simulation_summary.csv", index=False)
    pd.DataFrame(
        [
            {"item": "replications_per_cell", "value": args.reps},
            {"item": "design_cells", "value": 13},
            {"item": "attempted", "value": expected},
            {"item": "completed", "value": len(replications)},
            {"item": "failed", "value": 0},
            {"item": "base_seed", "value": args.seed},
            {"item": "seed_rule", "value": "base_seed + design_index * 1000000 + replication_index"},
        ]
    ).to_csv(outdir / "generic_simulation_manifest.csv", index=False)
    write_tables(summary, outdir)
    write_compact_table(summary, outdir)



if __name__ == "__main__":
    main()
