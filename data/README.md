# Data

**No raw data is stored in this repository.** The pipeline reads real data from an external
folder and stops with a clear error if it is missing. MonsoonCast never generates or substitutes data.

## Where the data must be

```
<dataset root>/                       default: ./DataSet Monssoncast  (gitignored)
├── IMD/RF25_ind2001_rfp25.nc ... RF25_ind2025_rfp25.nc     (25 files, ~24 MB each)
└── ERA5/era5_daily_2001.nc   ... era5_daily_2025.nc        (25 files, ~4.5 MB each; Experiment B only)
```

Point the code at it with an environment variable (any OS):

```bash
export MONSOONCAST_DATASET_ROOT="/path/to/DataSet Monssoncast"      # bash
$env:MONSOONCAST_DATASET_ROOT = "D:\path\to\DataSet Monssoncast"     # PowerShell
```

The resolution order is: `--dataset-root` flag, then `MONSOONCAST_DATASET_ROOT`, then
`dataset_root` in `configs/data.yaml`, then `./DataSet Monssoncast`.

## 1. IMD daily gridded rainfall, 0.25° (required)

- **Source:** India Meteorological Department, Pune. "Yearly Gridded Rainfall (0.25 x 0.25) data
  NetCDF File": https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html. The Python package
  `imdlib` can also download it.
- **Reference:** Pai D.S., Sridhar L., Rajeevan M., Sreejith O.P., Satbhai N.S., Mukhopadhyay B.
  (2014). *Development of a new high spatial resolution (0.25° × 0.25°) long period (1901–2010)
  daily gridded rainfall data set over India and its comparison with existing data sets over the
  region.* MAUSAM 65(1), 1–18.
- **Layout:** variable `RAINFALL` (mm) on `TIME × LATITUDE × LONGITUDE` = 365/366 × 129 × 135
  (6.5–38.5°N, 66.5–100°E), with `-999` over the sea.
- **Day convention:** the value dated D is the 24 h total ending 08:30 IST on D (verified, see
  `docs/methodology.md` §3).
- **Audit (2001–2025, study box):** 9,131 continuous days, 0 missing dates, 0 duplicates, 0 missing
  values in the 1,073 box cells, maximum 822 mm/day. Each file's SHA-256 is recorded in the model
  bundle (`data_manifest`).

## 2. ERA5 reanalysis subset (Experiment B only)

Create it with:

```bash
pip install -e ".[era5]"
python scripts/download_era5.py        # resumable; about 35 min; about 110 MB in total
```

- **Source:** ECMWF ERA5 hourly reanalysis (Hersbach et al., 2020), read anonymously from
  Earthmover's public Icechunk archive `s3://earthmover-icechunk-era5/icechunkV2`
  (`single/temporal`, `pressure/temporal`).
- **Subset:** 17–26°N, 72–83°E (box + 1°), May–October, 2001–2025.
- **Contents per file:** daily UTC means (00–23 UTC) of `msl` (hPa), `tcwv` (kg m⁻²), `u850`,
  `v850`, `wind850` (m s⁻¹) and `z500` (gpm). The files are float32 and zlib-compressed. Each is
  checked after writing for completeness, grid and plausible physical ranges.
- **Licence:** ERA5 is provided by the Copernicus Climate Change Service under the Copernicus
  licence. Attribution: "Contains modified Copernicus Climate Change Service information".
- `ERA5/era5_ci_2020_m05_05_imd_window_03utc.nc` is an old one-month smoke-test file. It is not
  used and has been left untouched.

## 3. Processed files

`scripts/run_experiment.py` builds the feature table in memory (about 3 s) and writes outputs to
`artifacts/experiment_<A|B>/` (gitignored). Only the small files the deployed app and API need are
committed, in `artifacts/serving/`. See `docs/data_dictionary.md` for every column.

## Redistribution

IMD's download page states no licence for redistribution, and IMD's data-supply undertakings forbid
passing data on to third parties, so **no IMD values are committed** -- not even a small test sample.
The committed serving files hold only forecasts, model parameters and verification scores.

Consequences for testing:
- CI runs unit tests on small hand-written arrays defined inside the test files, plus API/app tests
  on the committed serving files.
- Tests that read the real files are marked `@pytest.mark.full_data`. CI skips them; run them locally
  with `python scripts/check_real.py` (fails if the dataset is missing) before each release.
