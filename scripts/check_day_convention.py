"""Empirical check of the IMD day convention against ERA5 hourly precipitation (one-off, needs internet).

IMD documents the value dated D as the 24 h total ending 08:30 IST (03 UTC) on D. If that is right,
the box-mean IMD series should correlate best with ERA5 precipitation summed over the 24 h window
ending near 03 UTC on D -- not the window ending 03 UTC on D+1 (which would mean the label is the
START of the window and our next-day target would overlap the predictors).

    python scripts/check_day_convention.py --years 2018 2019
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xarray as xr

from monsooncast.config import load_data_config
from monsooncast.data.imd import box_view, load_imd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=[2018, 2019])
    args = parser.parse_args()
    import icechunk

    cfg = load_data_config()
    d = cfg.domain
    store = icechunk.Repository.open(
        icechunk.s3_storage(bucket=cfg.era5.bucket, prefix=cfg.era5.prefix, region=cfg.era5.region, anonymous=True)
    ).readonly_session("main").store
    era = xr.open_zarr(store, group="single/temporal", consolidated=False, chunks=None)["tp"]

    rain, _ = load_imd(cfg, args.years)
    imd = box_view(rain, cfg).mean(["lat", "lon"]).to_series()
    rows = []
    for year in args.years:
        tp = era.sel(valid_time=slice(f"{year}-05-25", f"{year}-10-05"),
                     latitude=slice(d.lat_max, d.lat_min), longitude=slice(d.lon_min, d.lon_max)).load()
        hourly = (tp.mean(["latitude", "longitude"]) * 1000.0).to_series()  # m -> mm, box mean
        # ERA5 tp at valid_time h = accumulation over the hour ENDING at h.
        csum = hourly.cumsum()
        for end_hour in range(-48, 25, 3):  # window end relative to 00 UTC of date D
            dates = pd.date_range(f"{year}-06-01", f"{year}-09-30", freq="D")
            ends = dates + pd.Timedelta(hours=end_hour)
            totals = csum.reindex(ends).to_numpy() - csum.reindex(ends - pd.Timedelta(hours=24)).to_numpy()
            rows.append({"year": year, "end_hour_utc_rel_D": end_hour, "corr": np.corrcoef(totals, imd.reindex(dates).to_numpy())[0, 1]})
    res = pd.DataFrame(rows).groupby("end_hour_utc_rel_D")["corr"].mean()
    print(res.round(3).to_string())
    best = int(res.idxmax())
    print(f"\nBest-matching 24 h window ends at {best:+d} h relative to 00 UTC on the IMD date D "
          f"(03 UTC on D = +3 h; 03 UTC on D+1 = +27 h).")


if __name__ == "__main__":
    main()
