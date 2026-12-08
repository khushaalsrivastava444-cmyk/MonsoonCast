"""Data preparation, validation, coverage auditing, and feature engineering pipeline.

Supports two explicit modes:
- synthetic: uses existing synthetic fixture generators for unit/CI verification.
- observational: uses real IMD 0.25-deg daily NetCDF files and Earthmover Icechunk ERA5
  reanalysis from the configured external dataset root, never falling back to synthetic data.

Usage:
    python scripts/prepare_data.py [--config configs/data_observational.yaml] [--include-era5]
"""

import argparse
import datetime
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import xarray as xr

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from monsooncast.config import PROJECT_ROOT, load_data_config
from monsooncast.data.loaders import (
    ERA5Adapter,
    generate_synthetic_monsoon_dataset,
    load_imd_dataset,
    load_imd_netcdf,
)
from monsooncast.data.preprocessing import subset_spatial
from monsooncast.data.validation import (
    DataValidationError,
    audit_era5_coverage,
    audit_imd_coverage,
)
from monsooncast.evaluation.validation import chronological_split, verify_no_leakage
from monsooncast.features.engineering import (
    build_tabular_feature_dataset,
    compute_training_climatology,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_data")


def _display_path(path: Path) -> str:
    """Show paths relative to the repository root so reports never embed machine-specific prefixes."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def write_coverage_reports(
    report_payload: dict[str, Any],
    json_paths: list[Path],
    md_path: Path | None = None,
) -> None:
    """Persist structured JSON coverage/provenance report and human-readable Markdown summary."""
    for p in json_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)
        logger.info(f"Saved coverage & provenance JSON report: {p}")

    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        imd = report_payload.get("imd_coverage", {})
        era5 = report_payload.get("era5_coverage")
        prov = report_payload.get("provenance", {})
        region = imd.get("target_region_audit", {})

        lines = [
            "# MonsoonCast Observational Data Coverage & Provenance Report",
            "",
            f"- **Generated:** `{report_payload.get('generated_at')}`",
            f"- **Experiment Mode:** `{report_payload.get('mode')}`",
            f"- **Diagnostic Framing:** `{prov.get('diagnostic_mode', 'N/A')}`",
            f"- **Prediction Cutoff:** `{prov.get('prediction_cutoff', 'N/A')}`",
            f"- **IMD Observation Window:** `{prov.get('imd_observation_window', 'N/A')}`",
            "",
            "## 1. IMD Gridded Rainfall Coverage",
            f"- **Source Directory:** `{prov.get('imd_source_dir', 'N/A')}`",
            f"- **Years Covered:** `{imd.get('years_present', [None])[0]}–{imd.get('years_present', [None])[-1]}` ({imd.get('n_years', 0)} years)",
            f"- **Continuous Daily Timestamps:** {imd.get('n_days', 0)} days ({imd.get('date_range')})",
            f"- **Missing Dates:** {imd.get('missing_dates_count', 0)} | **Duplicate Timestamps:** {imd.get('duplicate_timestamps', 0)}",
            f"- **Leap Year Issues:** {len(imd.get('leap_year_issues', []))}",
            f"- **Units:** `{imd.get('units')}` (raw file units: `{imd.get('source_units')}`)",
            f"- **Central India Grid ({region.get('bounds')}):** {region.get('n_lat')} x {region.get('n_lon')} cells | "
            f"Missing NaNs: {region.get('missing_nan_count')} ({region.get('missing_pct')}%) | "
            f"Min/Max: {region.get('min_mm')} / {region.get('max_mm')} mm",
            "",
        ]

        if era5:
            lines.extend(
                [
                    "## 2. ERA5 Reanalysis Coverage (Earthmover Icechunk)",
                    f"- **Source:** `{prov.get('era5_source', 'N/A')}`",
                    f"- **Years Covered:** {len(era5.get('years_present', []))} years | Months: {era5.get('months_present')}",
                    f"- **Total Aligned Days:** {era5.get('n_days')}",
                    f"- **Temporal Alignment:** `{era5.get('time_alignment_rule')}`",
                    "",
                    "| Variable | Units | Source Units | Conversion | Missing % | Min | Max | Mean |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for vname, vstats in era5.get("variables", {}).items():
                lines.append(
                    f"| `{vname}` | `{vstats.get('units')}` | `{vstats.get('source_units')}` | "
                    f"{vstats.get('conversion')} | {vstats.get('missing_pct')}% | "
                    f"{vstats.get('min')} | {vstats.get('max')} | {vstats.get('mean')} |"
                )
            lines.append("")

        splits = report_payload.get("tabular_splits")
        if splits:
            lines.extend(
                [
                    "## 3. Chronological Feature Partitions",
                    f"- **Feature Count:** {splits.get('n_features')}",
                    f"- **Train ({splits.get('train_years')}):** {splits.get('train_rows')} rows",
                    f"- **Validation ({splits.get('val_years')}):** {splits.get('val_rows')} rows",
                    f"- **Test ({splits.get('test_years')}):** {splits.get('test_rows')} rows",
                    "",
                ]
            )

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"Saved coverage & provenance Markdown report: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare features and chronological splits.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data config YAML")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["synthetic", "observational"],
        default=None,
        help="Override config mode ('synthetic' or 'observational')",
    )
    parser.add_argument("--dataset-root", type=str, default=None, help="Override external dataset root directory")
    parser.add_argument("--include-era5", action="store_true", help="Include coupled atmospheric reanalysis variables (ERA5)")
    parser.add_argument("--refresh-era5", action="store_true", help="Force re-fetch of ERA5 Icechunk cache files")
    parser.add_argument(
        "--coverage-only",
        action="store_true",
        help="Audit data coverage and write provenance report without generating Parquet splits",
    )
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    mode = args.mode or cfg.mode
    processed_dir = Path(cfg.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_years = sorted(
        set(cfg.temporal_scope.train_years + cfg.temporal_scope.val_years + cfg.temporal_scope.test_years)
    )
    bounds_tuple = (
        cfg.spatial_bounds.lat_min,
        cfg.spatial_bounds.lat_max,
        cfg.spatial_bounds.lon_min,
        cfg.spatial_bounds.lon_max,
    )

    imd_yearly_records: list[dict[str, Any]] = []

    # 1. Load IMD Observations or Synthetic Fixture strictly by mode
    if mode == "observational":
        imd_dir = cfg.resolve_imd_dir(args.dataset_root)
        logger.info(f"Observational Mode: loading IMD 0.25-deg archive from {imd_dir} for years {all_years[0]}-{all_years[-1]}...")
        ds, imd_yearly_records = load_imd_dataset(
            imd_dir=imd_dir,
            years=all_years,
            filename_template=cfg.imd.filename_template,
            var_name=cfg.imd.var_name,
            fill_value=cfg.imd.fill_value,
        )
        if bool(ds.attrs.get("is_synthetic", False)):
            raise DataValidationError("Synthetic IMD dataset rejected in observational mode.")

        imd_coverage = audit_imd_coverage(
            ds,
            expected_years=all_years,
            spatial_bounds=bounds_tuple,
            yearly_records=imd_yearly_records,
            var_name=cfg.imd.var_name,
        )
        if not imd_coverage["passed"]:
            raise DataValidationError(f"IMD coverage audit failed: {imd_coverage}")
    else:
        raw_files = sorted((Path(cfg.raw_dir) / "imd").glob("*.nc")) if (Path(cfg.raw_dir) / "imd").exists() else []
        if raw_files:
            logger.info(f"Loading {len(raw_files)} local IMD NetCDF files via load_imd_netcdf()...")
            ds = xr.concat(
                [load_imd_netcdf(p, var_name=cfg.imd.var_name, fill_value=cfg.imd.fill_value) for p in raw_files],
                dim="time",
            )
        else:
            sample_path = Path(cfg.raw_dir) / "synthetic_sample.nc"
            if not sample_path.exists():
                logger.info("Synthetic Mode: generating synthetic test fixture...")
                ds = generate_synthetic_monsoon_dataset(
                    output_path=sample_path,
                    start_year=min(cfg.temporal_scope.train_years),
                    end_year=max(cfg.temporal_scope.test_years),
                    lat_bounds=(cfg.spatial_bounds.lat_min, cfg.spatial_bounds.lat_max),
                    lon_bounds=(cfg.spatial_bounds.lon_min, cfg.spatial_bounds.lon_max),
                    resolution=0.5,
                )
            else:
                logger.info(f"Loading existing synthetic fixture: {sample_path}")
                ds = xr.open_dataset(sample_path)
        imd_coverage = audit_imd_coverage(
            ds, expected_years=None, spatial_bounds=bounds_tuple, var_name=cfg.imd.var_name
        )

    # 2. Subset spatial domain (preserving May-Oct continuous buffer; never turning negative/missing into 0)
    logger.info("Subsetting spatial domain to Central India bounding box...")
    ds_sub = subset_spatial(ds, cfg.spatial_bounds)

    # For observational runs, retain May-Oct months so ERA5 alignment is seamless and lag boundary May 1-31 is intact
    if mode == "observational":
        buffer_months = cfg.era5.months or [5, 6, 7, 8, 9, 10]
        sub_times = pd.to_datetime(ds_sub["time"].values)
        ds_sub = ds_sub.isel(time=sub_times.month.isin(buffer_months))
        logger.info(f"Retained continuous observational buffer months {buffer_months}: {ds_sub.sizes['time']} days.")

    # 3. Compute Training Climatology strictly on train years and monsoon months (No Leakage!)
    train_years = cfg.temporal_scope.train_years
    times = pd.to_datetime(ds_sub["time"].values)
    train_mask = times.year.isin(train_years) & times.month.isin(cfg.temporal_scope.monsoon_months)
    ds_train = ds_sub.isel(time=train_mask)
    logger.info(f"Computing historical climatology strictly from training seasons ({min(train_years)}-{max(train_years)})...")
    train_climatology = compute_training_climatology(ds_train, var_name=cfg.imd.var_name)

    # 4. Coupled Atmospheric Reanalysis (ERA5)
    era5_ds = None
    era5_coverage = None
    if args.include_era5:
        if mode == "observational":
            era5_dir = cfg.resolve_era5_dir(args.dataset_root)
            logger.info(f"Coupling REAL ERA5 reanalysis via {cfg.era5.source} (cache dir: {era5_dir})...")
            era5_adapter = ERA5Adapter(
                data_dir=era5_dir,
                icechunk_config=cfg.era5,
                allow_synthetic_fallback=False,
            )
            era5_ds = era5_adapter.load_variables(
                rainfall_ds=ds_sub,
                years=all_years,
                months=cfg.era5.months,
                lat_bounds=(cfg.spatial_bounds.lat_min, cfg.spatial_bounds.lat_max),
                lon_bounds=(cfg.spatial_bounds.lon_min, cfg.spatial_bounds.lon_max),
                refresh_cache=args.refresh_era5,
            )
            if bool(era5_ds.attrs.get("is_synthetic", False)):
                raise DataValidationError("CRITICAL: Synthetic ERA5 returned while in observational mode.")
            era5_coverage = audit_era5_coverage(
                era5_ds,
                required_vars=("z500", "u850", "v850", "msl", "tcwv"),
                expected_years=all_years,
                expected_months=cfg.era5.months,
            )
            if not era5_coverage["passed"]:
                raise DataValidationError(f"ERA5 coverage audit failed: {era5_coverage}")
        else:
            logger.info("Coupling atmospheric reanalysis predictors (ERA5 synthetic/local mode)...")
            era5_adapter = ERA5Adapter(
                data_dir=Path(cfg.raw_dir) / "era5",
                allow_synthetic_fallback=True,
            )
            era5_ds = era5_adapter.load_variables(rainfall_ds=ds_sub)
            era5_coverage = audit_era5_coverage(era5_ds)

    provenance_info = {
        "mode": mode,
        "diagnostic_mode": "retrospective_reanalysis" if args.include_era5 else "antecedent_rainfall_only",
        "prediction_cutoff": f"{cfg.era5.cutoff_utc_hour:02d}:00 UTC (08:30 IST) on issue_date t",
        "imd_observation_window": "24-hour accumulated rainfall ending 08:30 IST (03:00 UTC) on calendar date D",
        "imd_source_dir": _display_path(cfg.resolve_imd_dir(args.dataset_root)) if mode == "observational" else str(cfg.raw_dir),
        "era5_source": (
            f"s3://{cfg.era5.bucket}/{cfg.era5.prefix} (groups: {cfg.era5.pressure_group}, {cfg.era5.single_group})"
            if (args.include_era5 and mode == "observational")
            else ("synthetic_or_local_era5" if args.include_era5 else "disabled")
        ),
        "era5_is_operational_forecast": False,
        "era5_note": "ERA5 is retrospectively assimilated reanalysis, not an operational real-time forecast.",
    }

    report_payload: dict[str, Any] = {
        "generated_at": datetime.datetime.now().isoformat(),
        "mode": mode,
        "config_path": args.config,
        "provenance": provenance_info,
        "imd_coverage": imd_coverage,
        "era5_coverage": era5_coverage,
    }

    if args.coverage_only:
        report_json_paths = [processed_dir / "data_coverage_report.json"]
        report_md_path = Path("reports/observational_data_coverage.md") if mode == "observational" else None
        if mode == "observational":
            report_json_paths.append(Path("artifacts/experiments/observational_data_coverage_report.json"))
        write_coverage_reports(report_payload, report_json_paths, md_path=report_md_path)
        logger.info("Coverage-only audit completed successfully.")
        return

    # 5. Feature Engineering on continuous daily timeline with strict missingness & calendar rules
    logger.info("Constructing lagged, rolling, and spatial neighborhood features...")
    df_features = build_tabular_feature_dataset(
        ds=ds_sub,
        train_climatology=train_climatology,
        era5_ds=era5_ds,
        threshold=cfg.target.default_threshold,
        lead_days=cfg.target.lead_days,
        monsoon_months=cfg.temporal_scope.monsoon_months,
        target_within_season_only=True,
        missing_predictor_policy="drop",
    )

    # 6. Chronological Splitting
    logger.info("Executing strict chronological split...")
    df_train, df_val, df_test = chronological_split(
        df_features,
        train_years=cfg.temporal_scope.train_years,
        val_years=cfg.temporal_scope.val_years,
        test_years=cfg.temporal_scope.test_years,
    )

    # 7. Leakage Verification
    feature_cols = [
        c
        for c in df_features.columns
        if c
        not in [
            "time",
            "issue_date",
            "target_valid_date",
            "lat",
            "lon",
            "year",
            "month",
            "doy",
            "target_rainfall",
            "target_event",
        ]
    ]
    logger.info(f"Verifying leakage on {len(feature_cols)} predictor features...")
    verify_no_leakage(df_train, df_val, df_test, feature_cols=feature_cols, target_col="target_event")

    report_payload["tabular_splits"] = {
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "train_years": [min(cfg.temporal_scope.train_years), max(cfg.temporal_scope.train_years)],
        "val_years": [min(cfg.temporal_scope.val_years), max(cfg.temporal_scope.val_years)],
        "test_years": [min(cfg.temporal_scope.test_years), max(cfg.temporal_scope.test_years)],
        "train_rows": int(len(df_train)),
        "val_rows": int(len(df_val)),
        "test_rows": int(len(df_test)),
        "train_extreme_rate_pct": round(float(df_train["target_event"].mean() * 100.0), 4),
        "val_extreme_rate_pct": round(float(df_val["target_event"].mean() * 100.0), 4),
        "test_extreme_rate_pct": round(float(df_test["target_event"].mean() * 100.0), 4),
    }

    report_json_paths = [processed_dir / "data_coverage_report.json"]
    report_md_path = Path("reports/observational_data_coverage.md") if mode == "observational" else None
    if mode == "observational":
        report_json_paths.append(Path("artifacts/experiments/observational_data_coverage_report.json"))
    write_coverage_reports(report_payload, report_json_paths, md_path=report_md_path)

    # 8. Save Processed Artifacts
    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    df_train.to_parquet(train_path, index=False)
    df_val.to_parquet(val_path, index=False)
    df_test.to_parquet(test_path, index=False)

    logger.info(f"Processed datasets successfully saved to {processed_dir}:")
    logger.info(f"  - Train: {len(df_train)} rows -> {train_path}")
    logger.info(f"  - Val:   {len(df_val)} rows -> {val_path}")
    logger.info(f"  - Test:  {len(df_test)} rows -> {test_path}")


if __name__ == "__main__":
    main()
