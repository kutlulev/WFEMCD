#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INTERMEDIATE = ROOT / "Cleaned_Data" / "intermediate"
WORK = ROOT / "Work" / "Validation"
TOLERANCE = 1e-10


def main() -> None:
    overlap = pd.read_csv(
        INTERMEDIATE / "county_prism_polygon_overlap_weights.csv",
        dtype={"county_fips": str},
    )
    patterns = pd.read_csv(
        INTERMEDIATE / "county_prism_scalar_orthogonal_pattern_weights.csv",
        dtype={"county_fips": str},
    )
    diagnostics = pd.read_csv(
        INTERMEDIATE / "county_prism_scalar_orthogonal_pattern_diagnostics.csv",
        dtype={"county_fips": str},
    )

    overlap_duplicate_count = int(overlap.duplicated(["county_fips", "row", "col"]).sum())
    pattern_duplicate_count = int(patterns.duplicated(["county_fips", "pattern", "row", "col"]).sum())
    overlap_sums = overlap.groupby("county_fips", sort=False)["weight"].sum()
    overlap_min = float(overlap["weight"].min())

    outside = patterns.loc[patterns["pattern"].eq("outside_ring")].copy()
    outside_sums = outside.groupby("county_fips", sort=False)["weight"].sum()
    outside_min = float(outside["weight"].min())
    overlap_keys = overlap[["county_fips", "row", "col"]].drop_duplicates()
    outside_collision_count = int(
        outside.merge(overlap_keys, on=["county_fips", "row", "col"], how="inner").shape[0]
    )

    merged = patterns.merge(
        overlap.rename(columns={"weight": "scalar_weight"}),
        on=["county_fips", "row", "col"],
        how="left",
    )
    merged["scalar_weight"] = merged["scalar_weight"].fillna(0.0)
    merged["inner_product_term"] = merged["weight"] * merged["scalar_weight"]
    inner_products = merged.groupby(["county_fips", "pattern"], sort=False)["inner_product_term"].sum()

    checks = pd.DataFrame(
        [
            {"check": "overlap_counties", "value": int(overlap_sums.size), "threshold": 1794, "passed": overlap_sums.size == 1794},
            {"check": "overlap_duplicate_rows", "value": overlap_duplicate_count, "threshold": 0, "passed": overlap_duplicate_count == 0},
            {"check": "pattern_duplicate_rows", "value": pattern_duplicate_count, "threshold": 0, "passed": pattern_duplicate_count == 0},
            {"check": "maximum_overlap_sum_error", "value": float(np.max(np.abs(overlap_sums - 1.0))), "threshold": TOLERANCE, "passed": bool(np.max(np.abs(overlap_sums - 1.0)) <= TOLERANCE)},
            {"check": "minimum_overlap_weight", "value": overlap_min, "threshold": 0.0, "passed": overlap_min > 0.0},
            {"check": "maximum_outside_sum_error", "value": float(np.max(np.abs(outside_sums - 1.0))), "threshold": TOLERANCE, "passed": bool(np.max(np.abs(outside_sums - 1.0)) <= TOLERANCE)},
            {"check": "minimum_outside_weight", "value": outside_min, "threshold": 0.0, "passed": outside_min > 0.0},
            {"check": "outside_overlap_collisions", "value": outside_collision_count, "threshold": 0, "passed": outside_collision_count == 0},
            {"check": "maximum_scalar_pattern_inner_product", "value": float(np.max(np.abs(inner_products))), "threshold": TOLERANCE, "passed": bool(np.max(np.abs(inner_products)) <= TOLERANCE)},
            {"check": "maximum_recorded_inner_product", "value": float(diagnostics["area_weight_dot_pattern"].abs().max()), "threshold": TOLERANCE, "passed": bool(diagnostics["area_weight_dot_pattern"].abs().max() <= TOLERANCE)},
        ]
    )
    WORK.mkdir(parents=True, exist_ok=True)
    checks.to_csv(WORK / "field_construction_validation.csv", index=False)
    print(checks.to_string(index=False), flush=True)
    failed = checks.loc[~checks["passed"]]
    if not failed.empty:
        raise RuntimeError("Field-construction validation failed: " + "; ".join(failed["check"]))


if __name__ == "__main__":
    main()