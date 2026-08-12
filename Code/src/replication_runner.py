#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "Cleaned_Data"
OUTPUT = ROOT / "Output"
WORK = ROOT / "Work"
STATUS = WORK / "Status"
CONFIG = ROOT / "Code" / "config" / "config.yaml"

REQUIRED_PROCESSED = [
    "corn_prism_stencil_estimation_panel.csv",
    "corn_prism_area_overlap_panel.csv",
    "corn_prism_scalar_orthogonal_panel.csv",
    "corn_nass_mechanism_panel.csv",
    "soybean_nass_control_panel.csv",
]
REQUIRED_INTERMEDIATE = [
    "county_prism_polygon_overlap_weights.csv",
    "county_prism_scalar_orthogonal_pattern_weights.csv",
    "county_prism_scalar_orthogonal_pattern_diagnostics.csv",
    "county_centroids_for_spatial_inference.csv",
    "contiguous_us_state_boundaries.csv",
]

OUTPUTS: dict[str, tuple[str, str, str]] = {
    "tables/generated_numbers.tex": ("Work/Monthly/generated_numbers_update.tex", "Manuscript numerical macros", "Code/src/run_monthly_analysis.py"),
    "tables/tab_desc_core.tex": ("Work/Presentation/tab_desc_core.tex", "Manuscript descriptive statistics", "Code/src/build_registered_outputs.py"),
    "tables/tab_scalar_bench.tex": ("Work/Presentation/tab_scalar_bench.tex", "Manuscript scalar benchmarks", "Code/src/build_registered_outputs.py"),
    "tables/tab_bridge.tex": ("Work/Presentation/tab_bridge.tex", "Manuscript bridge regression", "Code/src/build_registered_outputs.py"),
    "tables/table_conditional_inference.tex": ("Work/Monthly/table_conditional_inference.tex", "Manuscript state-cluster inference", "Code/src/run_monthly_analysis.py"),
    "tables/table_flexible_scalar_controls.tex": ("Work/Monthly/table_flexible_scalar_controls.tex", "Manuscript flexible county-heat controls", "Code/src/run_monthly_analysis.py"),
    "tables/table_conditional_crops.tex": ("Work/Monthly/table_conditional_crops.tex", "Manuscript crop average monthly slopes and month components", "Code/src/run_monthly_analysis.py"),
    "tables/table_generic_simulations_compact.tex": ("Work/Simulations/Generic/table_generic_simulations_compact.tex", "Supplementary appendix generic simulations", "Code/src/Simulations/faer_simulation.py"),
    "tables/table_processed_design.tex": ("Work/Simulations/table_processed_design.tex", "Supplementary appendix processed-design simulation", "Code/src/Simulations/run_processed_design.py"),
    "tables/table_conditional_monthly_robustness.tex": ("Work/Monthly/table_conditional_monthly_robustness.tex", "Supplementary appendix monthly robustness", "Code/src/run_monthly_analysis.py"),
    "tables/table_crop_agronomic_controls.tex": ("Work/Monthly/table_crop_agronomic_controls.tex", "Supplementary appendix crop-specific agronomic controls", "Code/src/run_monthly_analysis.py"),
    "tables/table_conditional_spatial_inference.tex": ("Work/Monthly/table_conditional_spatial_inference.tex", "Supplementary appendix spatial inference", "Code/src/run_monthly_analysis.py"),
    "tables/table_spatiotemporal_hac.tex": ("Work/Monthly/table_spatiotemporal_hac.tex", "Supplementary appendix spatiotemporal HAC", "Code/src/run_monthly_analysis.py"),
    "tables/table_conditional_leave_one.tex": ("Work/Monthly/table_conditional_leave_one.tex", "Supplementary appendix leave-one diagnostics", "Code/src/run_monthly_analysis.py"),
    "tables/table_crop_target_scale.tex": ("Work/Monthly/table_crop_target_scale.tex", "Supplementary appendix crop target scales", "Code/src/run_monthly_analysis.py"),
    "tables/table_soybean_april_support.tex": ("Work/Monthly/table_soybean_april_support.tex", "Supplementary appendix soybean April support", "Code/src/run_monthly_analysis.py"),
    "tables/table_soybean_rank_diagnostic.tex": ("Work/Monthly/table_soybean_rank_diagnostic.tex", "Supplementary appendix soybean rank diagnostics", "Code/src/run_monthly_analysis.py"),
    "tables/table_soybean_rank_sensitivity.tex": ("Work/Monthly/table_soybean_rank_sensitivity.tex", "Supplementary appendix soybean rank sensitivity", "Code/src/run_monthly_analysis.py"),
    "tables/tab_desc_app.tex": ("Work/Presentation/tab_desc_app.tex", "Supplementary appendix expanded descriptive statistics", "Code/src/build_registered_outputs.py"),
    "figures/fig_sample.pdf": ("Work/Presentation/fig_sample.pdf", "Manuscript sample geography figure", "Code/src/build_registered_outputs.py"),
    "figures/fig_exposure.pdf": ("Work/Presentation/fig_exposure.pdf", "Manuscript exposure construction figure", "Code/src/build_registered_outputs.py"),
    "figures/fig_dirs.png": ("Work/Presentation/fig_dirs.png", "Manuscript field-direction figure", "Code/src/build_registered_outputs.py"),
}


def load_config() -> dict[str, int]:
    values: dict[str, int] = {}
    for raw_line in CONFIG.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        values[key] = int(value)
    return values


def remove_path(path: Path, attempts: int = 120, delay: float = 0.25) -> None:
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            return
        except (PermissionError, OSError) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(delay)
    if last_error is not None:
        raise last_error


def clear_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in list(path.iterdir()):
        remove_path(child)


def remove_tree(path: Path) -> None:
    if path.exists():
        clear_directory(path)
        remove_path(path)


def reset_output() -> None:
    clear_directory(OUTPUT)
    (OUTPUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "README.txt").write_text(
        "This folder is rebuilt by Code/main_estimate.py.\n"
        "Final tables are in Output/tables and final figures are in Output/figures.\n"
        "Final_Output_Crosswalk.csv maps each file to the manuscript or supplementary appendix.\n",
        encoding="utf-8",
    )


def validate_inputs() -> None:
    missing = [
        str((CLEAN / "processed" / name).relative_to(ROOT))
        for name in REQUIRED_PROCESSED
        if not (CLEAN / "processed" / name).is_file()
    ]
    missing.extend(
        str((CLEAN / "intermediate" / name).relative_to(ROOT))
        for name in REQUIRED_INTERMEDIATE
        if not (CLEAN / "intermediate" / name).is_file()
    )
    if missing:
        raise FileNotFoundError("Missing cleaned replication inputs: " + "; ".join(missing))


def run_python(arguments: list[str], workers: int) -> None:
    script = ROOT / arguments[0]
    if not script.is_file():
        raise FileNotFoundError(script)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = str(ROOT / "Code" / "src")
    environment["OPENBLAS_NUM_THREADS"] = str(workers)
    environment["OMP_NUM_THREADS"] = str(workers)
    environment["MKL_NUM_THREADS"] = str(workers)
    environment["LOKY_MAX_CPU_COUNT"] = str(workers)
    command = [sys.executable, str(script), *arguments[1:]]
    print("Running:", " ".join(arguments), flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=environment)


def run_step(name: str, arguments: list[str], workers: int) -> None:
    STATUS.mkdir(parents=True, exist_ok=True)
    marker = STATUS / f"{name}.done"
    if marker.is_file():
        print(f"Resuming: {name} already completed", flush=True)
        return
    run_python(arguments, workers)
    marker.write_text("completed\n", encoding="utf-8")


def collect_outputs() -> None:
    rows: list[dict[str, str]] = []
    for destination, (source, used_in, generator) in OUTPUTS.items():
        source_path = ROOT / source
        if not source_path.is_file():
            raise FileNotFoundError(f"Registered output was not generated: {source}")
        destination_path = OUTPUT / destination
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)
        rows.append(
            {
                "output_file": f"Output/{destination}",
                "used_in": used_in,
                "source_script": generator,
            }
        )
    with (OUTPUT / "Final_Output_Crosswalk.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["output_file", "used_in", "source_script"])
        writer.writeheader()
        writer.writerows(rows)


def audit_output_tree() -> None:
    allowed = {"Output/README.txt", "Output/Final_Output_Crosswalk.csv"}
    allowed.update(f"Output/{path}" for path in OUTPUTS)
    actual = {
        str(path.relative_to(ROOT)).replace("\\", "/")
        for path in OUTPUT.rglob("*")
        if path.is_file()
    }
    missing = sorted(allowed - actual)
    extra = sorted(actual - allowed)
    if missing or extra:
        raise RuntimeError(f"Output registry mismatch. Missing={missing}; extra={extra}")


def run_pipeline(workers: int, fresh: bool) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    config = load_config()
    if fresh:
        remove_tree(WORK)
    reset_output()
    validate_inputs()
    run_step("01_field_construction", ["Code/src/validate_field_construction.py"], workers)
    run_step("02_monthly_analysis", ["Code/src/run_monthly_analysis.py", "--multiplier-reps", str(config["multiplier_reps"])], workers)
    run_step("03_generic_simulation", ["Code/src/Simulations/faer_simulation.py", "--outdir", str(WORK / "Simulations" / "Generic"), "--reps", str(config["generic_simulation_reps"]), "--seed", str(config["generic_simulation_seed"])], workers)
    run_step("04_processed_simulation", ["Code/src/Simulations/run_processed_design.py", "--reps", str(config["processed_simulation_reps"]), "--seed", str(config["processed_simulation_seed"])], workers)
    run_step("05_presentation_outputs", ["Code/src/build_registered_outputs.py"], workers)
    collect_outputs()
    audit_output_tree()
    remove_tree(WORK)
    print("Replication completed. Registered outputs are in Output.", flush=True)


def main_estimate(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate all tables and figures reported in the manuscript and supplementary appendix.")
    parser.add_argument("--workers", type=int, default=20, help="Maximum numerical worker count. Default: 20.")
    parser.add_argument("--fresh", action="store_true", help="Discard resumable work files before starting.")
    arguments = parser.parse_args(argv)
    run_pipeline(arguments.workers, arguments.fresh)
