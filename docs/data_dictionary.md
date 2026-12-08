# MonsoonCast Data Dictionary

## 1. Grid Coordinates & Dimensions

| Dimension | Description | Standard Values / Range | Coordinate Name |
| :--- | :--- | :--- | :--- |
| `time` | Observation timestamp (UTC / IST 08:30) | Daily frequency (e.g. 2010-06-01 to 2023-09-30) | `time` |
| `lat` | Latitude (degrees north) | 6.5°N to 38.5°N (0.25° spacing) | `lat` or `latitude` |
| `lon` | Longitude (degrees east) | 66.5°E to 100.5°E (0.25° spacing) | `lon` or `longitude` |

## 2. Variables & Physical Predictors

### Target Variables
- `rainfall`: 24-hour accumulated rainfall (mm/day). Range: $[0.0, 1000.0+]$.
- `extreme_event`: Binary indicator $\mathbb{I}(\text{rainfall}_{t+1} \ge \tau)$.
  - Values: `0` (Non-extreme), `1` (Extreme rainfall event).

### Engineered Antecedent Features
- `rain_lag1`: 1-day lagged rainfall $R(s, t)$ in mm/day.
- `rain_lag2`: 2-day lagged rainfall $R(s, t-1)$ in mm/day.
- `rain_lag3`: 3-day lagged rainfall $R(s, t-2)$ in mm/day.
- `rain_lag7`: 7-day lagged rainfall $R(s, t-6)$ in mm/day.
- `rain_roll_sum3`: Trailing 3-day cumulative rainfall $\sum_{k=0}^2 R(s, t-k)$ in mm.
- `rain_roll_sum7`: Trailing 7-day cumulative rainfall $\sum_{k=0}^6 R(s, t-k)$ in mm.
- `rain_roll_max7`: Trailing 7-day maximum daily rainfall in mm/day.
- `rain_roll_mean7`: Trailing 7-day mean daily rainfall in mm/day.
- `rain_spatial_mean3x3`: Mean rainfall of 8 neighboring grid cells on day $t$ (mm/day).
- `rain_spatial_max3x3`: Maximum rainfall among 8 neighboring grid cells on day $t$ (mm/day).
- `climatology_mean`: Historical daily rainfall expectation for given (lat, lon, DOY) computed on train set.
- `doy_sin`: Sine component of seasonal day of year $\sin(2\pi \cdot \text{DOY} / 365.25)$.
- `doy_cos`: Cosine component of seasonal day of year $\cos(2\pi \cdot \text{DOY} / 365.25)$.

### Atmospheric Reanalysis Variables (ERA5 Mode — Icechunk & Standardized Units)
- `z500`: Geopotential height at 500 hPa in geopotential meters (**gpm**); converted from raw ERA5 Icechunk geopotential ($\text{m}^2/\text{s}^2$) via division by WMO standard gravity ($9.80665\text{ m s}^{-2}$).
- `u850`, `v850`: Zonal and meridional winds at 850 hPa ($\text{m s}^{-1}$) capturing the low-level monsoon jet.
- `tcwv`: Total column water vapour ($\text{kg m}^{-2}$).
- `msl`: Mean sea level pressure in hectopascals (**hPa**); converted from raw ERA5 Icechunk pressure ($\text{Pa}$) via division by $100.0$.

## 3. Source Conventions & Missing Value Policy
- **Actual IMD $0.25^\circ$ NetCDF (`RF25_indYYYY_rfp25.nc`):** Coordinates `TIME`, `LATITUDE`, `LONGITUDE`; variable `RAINFALL` (`units: mm` representing 24h daily accumulation ending 08:30 IST / 03:00 UTC). Standardized internally to `(time, lat, lon)` and `rain`.
- **ERA5 Icechunk (`earthmover-icechunk-era5`, prefix `icechunkV2`):** Groups `pressure/temporal` (`z`, `u`, `v`) and `single/temporal` (`msl`, `tcwv`); coordinates `valid_time`, `pressure_level`, `latitude`, `longitude`.
- **Missing Value Integrity:** IMD missing/ocean marker `-999.0` and any invalid negative observations are masked to `NaN` and **never** converted into `0.0`. Rows containing `NaN` predictors during observational feature assembly are explicitly audited and dropped rather than zero-filled.
