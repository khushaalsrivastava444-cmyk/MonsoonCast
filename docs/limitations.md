# Limitations

Read these before quoting any MonsoonCast number.

1. **Not an operational forecast.** MonsoonCast is a research and teaching project. Its
   predictors are only past observed rainfall (Experiment A), plus reanalysis in Experiment B.
   It has no numerical weather prediction input, which is what operational heavy-rain forecasts
   rely on. Its skill should be compared with climatology and persistence, not with IMD's
   operational forecasts.

2. **Experiment B is a retrospective diagnostic.** ERA5 is produced after the fact by assimilating
   observations, and is not available at 08:30 IST on the issue day. B uses only ERA5 of UTC day
   *t − 1* (which ends before the issue time), so there is no look-ahead in time. But it still
   uses a better-analysed atmosphere than a forecaster would have had in real time. B therefore
   shows whether large-scale atmospheric information is useful; it does not show real-time skill.

3. **Gridded data smooth extremes.** IMD 0.25° grids are interpolated from rain gauges
   (Pai et al., 2014). A cell value is an area average, so it is lower and smoother than the
   heaviest gauge reading in it, and gauge density varies across the region and over time. A
   "≥ 50 mm cell-day" is therefore a gridded-data event, not a guarantee of ≥ 50 mm at any
   particular place. The last few years of IMD data can be revised as late reports arrive.

4. **Few independent test seasons.** The test period is 6 monsoon seasons (2020–2025). Rain events
   are strongly correlated in space and from day to day, so the effective sample is much smaller
   than the 0.78 million test cell-days. The confidence intervals therefore use a spatial-date
   block bootstrap; even so, they describe sampling variability within these six seasons, not
   how the model would do under a different climate or regime. The rolling-origin analysis
   (`reports/sensitivity.md`) tests each year 2018–2025 separately to show the year-to-year
   spread.

5. **The 50 mm threshold is a convention.** It is not IMD's "heavy rain" category, which starts
   at 64.5 mm (see `docs/methodology.md`). Results for 64.5 mm, 115.6 mm and a per-cell 95th
   percentile are in `reports/sensitivity.md`. Skill normally falls as events become rarer.

6. **Climatology feature in training rows.** `clim_event_freq` and `clim_rain` are computed from
   the training years, which include the training rows' own targets (each pooled over 240
   cell-days, so any single day contributes less than 0.5%). This cannot leak into the
   calibration or test years, which are never used to build the climatology.

7. **One region, one season.** The models are fitted only for 18–25°N, 73–82°E in JJAS. They should
   not be applied elsewhere or in other seasons without retraining and re-evaluation.

8. **Calibration assumes stationarity.** Calibrators and thresholds are fitted on 2017–2019 and
   applied to 2020–2025. A shift in rainfall behaviour, or in the gauge network behind the IMD
   grid, would degrade calibration. The per-year scores and reliability diagrams are the check
   for this.

9. **Probabilities are per cell.** A 20% probability refers to one 0.25° cell. The chance of
   ≥ 50 mm *somewhere* in a district or in the whole box is much higher, and cannot be obtained
   by adding up cell probabilities.

10. **Rain-amount intervals miss extremes.** The 10–90% quantile interval covers about 85% of all
    test days and 80% of wet days, but only about 18% of the ≥ 50 mm days: on event days the
    observed rain is usually above the 90% quantile. Use the event probability, not the
    quantiles, for heavy-rain decisions.
