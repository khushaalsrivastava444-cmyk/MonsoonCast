# MonsoonCast real-data cleanup — progress log

Branch: `real-data-cleanup`. Raw data in `DataSet Monssoncast/` (never committed, never modified).

## Done
- **Phase 0** — checkpoint commit; dataset root via `MONSOONCAST_DATASET_ROOT` (default `./DataSet Monssoncast`); no `D:\` paths.
- **Phase 1** — generated (non-observational) outputs, PDF generators, notebooks, PyTorch MLP, NWP/TIGGE adapter,
  generated ERA5, old 03-UTC hourly ERA5 alignment, 7 configs → 2 configs.
- **Phase 2** — lean pipeline (`config`, `data/imd`, `data/era5`, `features`, `models`, `metrics`, `pipeline`);
  M1–M12 fixed; IMD day convention verified (r = 0.970 for 24 h ending 03 UTC on D).
- **Phase 3** — ERA5 2001–2025 downloaded (Earthmover Icechunk; Planette evaluated, too slow: global chunks).
- Experiment A (real IMD): ensemble BSS 0.089 [0.072, 0.105], PR-AUC 0.228 (clim 0.082), CSI 0.165.
- Phase 5 decision: HistGradientBoosting (BSS 0.080) < RF (0.088) → keep RF.

## Running / next
- `logs/chain.sh`: Experiment B → sensitivity A (rolling, thresholds, lead) → sensitivity B (rolling).
- Then: `make_report.py`, `explain.py --experiment A`/`B`, `build_serving.py`, check app + API,
  README/limitations numbers, commit, push branch.

## How to resume
```bash
tail logs/experiment_B.log logs/sensitivity_A.log logs/sensitivity_B.log logs/chain.log
python scripts/make_report.py && python scripts/explain.py --experiment A && python scripts/build_serving.py
```

## Final status (2026-12-08)
- Experiment B (IMD + ERA5, retrospective diagnostic): ensemble BSS 0.100 [0.080, 0.119], PR-AUC 0.244, CSI 0.172; B − A ΔBSS +0.011 [0.006, 0.015].
- Reports, SHAP, serving bundle, README and docs updated with the real A/B results.
- Sensitivity on 2026-12-08: everything for A done; B rolling 2018–2024 done; the rest was stopped for time.
- The branch real-data-cleanup has been pushed to GitHub; it has not been merged to master.

## Real data only (2026-12-14, branch `real-data-only`)
- Generated-data module and fixture removed; CI unit tests use hand-written arrays; `full_data` tests run locally via `scripts/check_real.py`.
- Serving files hold forecasts and scores only (no observed IMD values); provenance shown in app and API.
- Everything rerun on the real data: A and B unchanged; all sensitivity runs now finished, B included
  (B rolling 2018–2025 mean BSS 0.098, positive in 8/8 years). See `reports/sensitivity.md`.
