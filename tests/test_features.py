"""Feature causality, smoothed climatology and buffered spatial neighbourhoods."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from monsooncast.config import DataConfig, FeatureConfig
from monsooncast.data.imd import box_view, load_imd
from monsooncast.features import SmoothedClimatology, build_features, feature_columns
from monsooncast.models import ClimatologyBaseline


@pytest.fixture()
def rain(data_cfg):
    rain, _ = load_imd(data_cfg, list(range(2001, 2007)))
    return rain


@pytest.fixture()
def clim(rain, data_cfg):
    return SmoothedClimatology(7, data_cfg.target.threshold_mm).fit(box_view(rain, data_cfg), [2001, 2002, 2003])


def test_target_is_next_day_and_features_never_use_the_future(rain, data_cfg, clim):
    cfg = FeatureConfig()
    df = build_features(rain, data_cfg, cfg, clim)
    assert (df["target_date"] - df["date"] == pd.Timedelta(days=1)).all()
    assert df["date"].dt.month.isin([6, 7, 8, 9]).all() and df["target_date"].dt.month.isin([6, 7, 8, 9]).all()

    # Target equals the IMD value dated t+1 at that cell.
    row = df.iloc[12345]
    expected = rain.sel(time=row["target_date"], lat=row["lat"], lon=row["lon"], method="nearest").item()
    assert row["target_rain"] == pytest.approx(expected)

    # Changing every rainfall value AFTER day t must not change any feature of day t.
    t = pd.Timestamp("2004-07-15")
    future = rain.copy()
    future.loc[{"time": future["time"] > t}] = 999.0
    df2 = build_features(future, data_cfg, cfg, clim)
    feats = feature_columns(df)
    a = df[df["date"] == t][feats].to_numpy()
    b = df2[df2["date"] == t][feats].to_numpy()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(df[df["date"] == t]["target_rain"], df2[df2["date"] == t]["target_rain"])


def test_features_are_float32_without_missing_values(rain, data_cfg, clim):
    df = build_features(rain, data_cfg, FeatureConfig(), clim)
    feats = feature_columns(df)
    assert all(df[c].dtype == np.float32 for c in feats)
    assert not df[feats].isna().any().any()
    assert {"nbr3_mean", "nbr5_max", "box_mean_d0", "clim_event_freq", "rain_sum15d"} <= set(feats)


def test_spatial_features_use_real_neighbours_at_box_edges(rain, data_cfg, clim):
    df = build_features(rain, data_cfg, FeatureConfig(), clim)
    t = pd.Timestamp("2003-08-01")
    lat, lon = 20.0, 75.0  # south-west corner of the box: neighbours lie in the buffer
    row = df[(df["date"] == t) & (df["lat"] == lat) & (df["lon"] == lon)].iloc[0]
    day = rain.sel(time=t)
    win3 = day.sel(lat=slice(lat - 0.25, lat + 0.25), lon=slice(lon - 0.25, lon + 0.25)).values
    win5 = day.sel(lat=slice(lat - 0.5, lat + 0.5), lon=slice(lon - 0.5, lon + 0.5)).values
    assert win3.shape == (3, 3) and win5.shape == (5, 5)
    assert row["nbr3_mean"] == pytest.approx(np.nanmean(win3), rel=1e-5)
    assert row["nbr3_max"] == pytest.approx(np.nanmax(win3), rel=1e-6)
    # The 5x5 window includes the synthetic NaN "sea" corner -> ignored, not treated as 0 or reflected.
    assert np.isnan(win5).sum() == 1
    assert row["nbr5_mean"] == pytest.approx(np.nanmean(win5), rel=1e-5)
    assert row["box_mean_d0"] == pytest.approx(box_view(day, data_cfg).values.mean(), rel=1e-5)


def test_buffer_too_small_is_an_error(rain, data_cfg, clim):
    cfg = FeatureConfig(spatial_windows=[3, 9])
    with pytest.raises(ValueError, match="Buffer too small"):
        build_features(rain, data_cfg, cfg, clim)


def test_smoothed_climatology_matches_manual_pooling(rain, data_cfg, clim):
    box = box_view(rain, data_cfg)
    md = pd.Timestamp("2002-07-15")
    manual = []
    for year in [2001, 2002, 2003]:
        centre = pd.Timestamp(year=year, month=7, day=15)
        window = box.sel(time=slice(centre - pd.Timedelta(days=7), centre + pd.Timedelta(days=7)))
        assert window.sizes["time"] == 15
        manual.append((window >= data_cfg.target.threshold_mm).mean("time").values)
    expected = np.mean(manual, axis=0)
    np.testing.assert_allclose(clim.lookup(pd.DatetimeIndex([md]), "event_freq")[0], expected, rtol=1e-5)


def test_climatology_is_keyed_by_month_day_so_leap_years_align(clim):
    leap, normal = pd.DatetimeIndex(["2004-07-15"]), pd.DatetimeIndex(["2005-07-15"])
    assert leap.dayofyear[0] != normal.dayofyear[0]  # day-of-year keys would misalign by one
    np.testing.assert_array_equal(clim.lookup(leap), clim.lookup(normal))


def test_climatology_baseline_is_vectorised_lookup(rain, data_cfg, clim):
    df = build_features(rain, data_cfg, FeatureConfig(), clim)
    p = ClimatologyBaseline(clim).predict_proba(df)
    np.testing.assert_allclose(p, df["clim_event_freq"].to_numpy(), rtol=1e-6)


def test_climatology_never_silently_zero_fills():
    clim = SmoothedClimatology()
    with pytest.raises(RuntimeError):
        clim.lookup(pd.DatetimeIndex(["2020-07-01"]))


def test_feature_building_requires_continuous_days(data_cfg, rain, clim):
    gappy = rain.drop_sel(time=[pd.Timestamp("2003-07-10")])
    with pytest.raises(ValueError, match="continuous"):
        build_features(gappy, data_cfg, FeatureConfig(), clim)


def test_era5_features_use_only_previous_utc_day(rain, data_cfg, clim):
    times = pd.DatetimeIndex(rain["time"].values)
    lats, lons = rain["lat"].values, rain["lon"].values
    # Encode the date in the field so we can read back which day was used.
    day_number = (times - pd.Timestamp("2000-01-01")).days.to_numpy().astype(np.float32)
    field = np.broadcast_to(day_number[:, None, None], (len(times), len(lats), len(lons))).copy()
    era5 = xr.Dataset(
        {v: (("time", "lat", "lon"), field) for v in ["msl", "tcwv", "u850", "v850", "wind850", "z500"]},
        coords={"time": times, "lat": lats, "lon": lons},
    )
    cfg = FeatureConfig(use_era5=True)
    df = build_features(rain, data_cfg, cfg, clim, era5=era5)
    used = pd.Timestamp("2000-01-01") + pd.to_timedelta(df["era5_tcwv"].astype(int), unit="D")
    assert (used < df["date"]).all(), "ERA5 feature date must be strictly before the issue date"
    assert (used == df["date"] - pd.Timedelta(days=1)).all()


def test_era5_requires_exact_grid_match(rain, data_cfg, clim):
    times = pd.DatetimeIndex(rain["time"].values)
    shifted = xr.Dataset(
        {v: (("time", "lat", "lon"), np.zeros((len(times), 9, 9), np.float32)) for v in ["msl", "tcwv", "u850", "v850", "wind850", "z500"]},
        coords={"time": times, "lat": rain["lat"].values + 0.125, "lon": rain["lon"].values},
    )
    with pytest.raises(KeyError):
        build_features(rain, data_cfg, FeatureConfig(use_era5=True), clim, era5=shifted)


def test_data_config_default_box_is_1073_cells():
    d = DataConfig().domain
    n_lat = round((d.lat_max - d.lat_min) / d.resolution) + 1
    n_lon = round((d.lon_max - d.lon_min) / d.resolution) + 1
    assert (n_lat, n_lon, n_lat * n_lon) == (29, 37, 1073)


def test_per_cell_percentile_threshold_uses_training_years_only(rain, data_cfg):
    from monsooncast.pipeline import event_threshold_grid

    cfg = data_cfg.model_copy(update={"target": data_cfg.target.model_copy(update={"percentile": 95.0})})
    thr = event_threshold_grid(rain, cfg)
    assert thr.shape == (5, 5)
    # Changing test-year rain must not change the thresholds.
    changed = rain.copy()
    changed.loc[{"time": changed["time"].dt.year >= 2005}] = 0.0
    np.testing.assert_array_equal(thr, event_threshold_grid(changed, cfg))
    box = box_view(rain, data_cfg)
    jjas_train = box.sel(time=box["time"].dt.year.isin([2001, 2002, 2003]) & box["time"].dt.month.isin([6, 7, 8, 9]))
    assert float((jjas_train.values >= thr).mean()) == pytest.approx(0.05, abs=0.01)
