# Going live: collecting real-time data and forecasting tomorrow

> Status: **design guide, not implemented yet.** Everything below reuses code that already exists, namely the API, the prediction store, monitoring and retraining. What is missing is a *collector* that fetches today's data.

## What the model needs for every forecast

`POST /predict` for one station needs:

1. **The last 28 hourly observations** at that station: PM2.5, PM10, SO2, NO2, CO, O3 (µg/m³), TEMP (°C), PRES (hPa), DEWP (°C), RAIN (mm), WSPM (m/s) and wind direction (16 compass points). Gaps are allowed, but the latest PM2.5 must be at most 3 hours old.
2. **The weather forecast for the target hour (now + 24 h)**: TEMP, DEWP, PRES, WSPM, RAIN and wind direction in degrees.

It returns PM2.5 for **the same hour tomorrow**, the AQI category and the high-pollution alert.

### "Predict the next day" = run it every hour

The model is trained for a 24-hour horizon. A request at 10:00 today forecasts 10:00 tomorrow.

- To get **tomorrow's full hourly curve**, call it **every hour**. After a day of hourly runs, you always have the next 24 hours covered.
- For a single daily number, average the 24 hourly forecasts.

## Where to get live data

| Input | Source | Key needed? | Notes |
|---|---|---|---|
| Weather: last 28 h **and** forecast for +24 h | **Open-Meteo Forecast API** (`api.open-meteo.com/v1/forecast`, `past_days=2`, `hourly=temperature_2m,dew_point_2m,surface_pressure,precipitation,wind_speed_10m,wind_direction_10m`, `wind_speed_unit=ms`, `timezone=Asia/Shanghai`) | No (free, non-commercial) | One call per station gives both the recent hours and tomorrow. Convert wind direction in degrees to the 16 compass labels for observations. These are **real forecasts**, unlike the training proxy. |
| Pollutants, **measured** (best) | **OpenAQ v3** (`api.openaq.org/v3`), which aggregates official monitoring networks | Free API key | First check which Beijing stations it actually carries, and how fresh they are. Coverage of the 12 original stations is **not guaranteed**; map each station by name or nearest coordinates. |
| Pollutants, **modelled** (easy fallback) | **Open-Meteo Air Quality API** (CAMS): `pm2_5, pm10, nitrogen_dioxide, sulphur_dioxide, ozone, carbon_monoxide`, in µg/m³ | No | Works immediately, but these are model estimates, not measurements. Fine for a demo pipeline; **do not use them as ground truth** for monitoring. |

**Unit traps:**
- CO in this dataset is **µg/m³**, so 900 means 0.9 mg/m³. Chinese sources often publish mg/m³.
- Some sites (such as WAQI/aqicn) publish **AQI sub-indices, not concentrations**. Convert them before sending, or the model receives nonsense. The API's physical-range check catches only the worst cases.

## Architecture (what to add)

```
every hour (cron / launchd / a Compose service)
  aircast collect      → fetch the last hours for 12 stations (pollutants + weather)
                         → validate with the SAME validate_raw rules
                         → append to a new `observations` table (the live "data lake")
                         → write measured PM2.5 into `ground_truth` (labels for forecasts made 24 h ago)
  aircast forecast-live → for each station: last 28 h from `observations` + Open-Meteo forecast
                         → POST /predict with header X-AirCast-Source: live
                         → stored in `predictions` like every other forecast
monthly
  aircast monitor --month YYYY-MM --source live   → drift + real performance
  aircast retrain                                  → triggers → gates → promote / keep
```

**Code changes needed (roughly 200–300 lines and tests):**

1. **`src/aircast/live/sources.py`**: Open-Meteo and OpenAQ clients that return the same columns as the UCI CSVs (`year, month, day, hour, PM2.5, …, wd, station`). After that, the rest of the system cannot tell live data from historical data.
2. **`configs/live.yaml`**: station → coordinates / OpenAQ location ID, polling interval, API base URLs. The OpenAQ key goes in `.env` as `AIRCAST_OPENAQ_API_KEY`, never in git.
3. **`observations` table** in `prediction_store.py`, plus two CLI commands, `collect` and `forecast-live`.
4. **Config:**
   - extend `configs/data.yaml → time.end`, which validation uses to reject out-of-range timestamps;
   - add the live period to the split, so retraining can use the new data;
   - teach `retrain` to read `observations` in addition to `clean.parquet`.
5. **Scheduling**: a `collector` service in `docker-compose.yml` running `collect && forecast-live` hourly, or a GitHub Actions cron only if the database is reachable from it.

## What to expect honestly

- **Large distribution shift.** The model learned Beijing 2013–2017, when the mean PM2.5 was about 80 µg/m³. Beijing's air is much cleaner now.
  - Monitoring will flag drift immediately.
  - Accuracy must be judged by the live **skill vs persistence**, not by the replay-year numbers.
- **Retraining needs months of collected data.** The pipeline is ready (triggers → gates → promote), but a candidate trained mostly on 2013–2017 will not adapt until enough live labels accumulate.
- **Real forecasts are worse than the training proxy.** Accuracy will likely drop a little, which is the optimistic-estimate caveat in the proposal (Limitation 2).
- **Not a health product.** Live forecasts are still educational, not official advisories.

## Try it manually today (no new code)

You can already send a live request by hand. Fill `examples/predict_request.json` with:
- the last 28 hours for one station from the sources above, and
- the Open-Meteo forecast for 24 h after the last observation.

Then run:

```bash
make serve
curl -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' \
     -H 'X-AirCast-Source: live' -d @my_live_request.json
```
