"""AirCast dashboard (Streamlit).  Run:  make dashboard   ->  http://127.0.0.1:8501

Every value on this page comes from a live backend (API, MLflow, operational DB). When a
backend is unreachable, the page says so instead of showing placeholder numbers.

With ``AIRCAST_BUNDLE_DIR`` set (Streamlit Cloud), the same page reads a committed snapshot of
those backends instead, and runs the champion in-process (see ``dashboard/bundle.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from aircast.config import (
    get_settings,
    load_data_config,
    load_feature_config,
    load_monitoring_config,
    load_registry_config,
)
from aircast.dashboard import charts, data
from aircast.serving.prediction_store import PredictionStore

VERDICT_ICON = {
    "HEALTHY": "✅ HEALTHY",
    "DRIFT_ONLY": "⚠️ DRIFT_ONLY",
    "DEGRADED_WITH_DRIFT": "⛔ DEGRADED_WITH_DRIFT",
    "DEGRADED_NO_DRIFT": "⛔ DEGRADED_NO_DRIFT",
    "PERFORMANCE_UNKNOWN": "❔ PERFORMANCE_UNKNOWN",
}

st.set_page_config(page_title="AirCast · PM2.5 forecasting", page_icon="🌫️", layout="wide")
settings = get_settings()
dcfg, fcfg = load_data_config(), load_feature_config()
rcfg, mcfg = load_registry_config(), load_monitoring_config()
THEME = getattr(getattr(st.context, "theme", None), "type", None) or "light"


# Cached resources are keyed by their source: Streamlit keeps them for the whole process.
@st.cache_resource(show_spinner="Loading the bundled champion model…")
def _bundle(bundle_dir: str | None) -> Any:
    if bundle_dir is None:
        return None
    from aircast.dashboard.bundle import load_bundle  # noqa: PLC0415

    return load_bundle(Path(bundle_dir), settings=settings, dcfg=dcfg, fcfg=fcfg, rcfg=rcfg)


BUNDLE = _bundle(str(settings.bundle_dir) if settings.bundle_dir else None)
SOURCE = str(settings.bundle_dir) if BUNDLE is not None else settings.db_url


@st.cache_resource
def _store(source: str) -> PredictionStore:
    return BUNDLE.store if BUNDLE is not None else PredictionStore(settings.db_url)


@st.cache_resource(show_spinner="Loading real observations for the forecast form…")
def _replayer(source: str) -> Any:
    """Builds real requests from the dataset (same code as the production replay)."""
    if BUNDLE is not None:
        return BUNDLE.replayer(dcfg, fcfg, mcfg)
    from aircast.simulation.replay import Replayer  # noqa: PLC0415

    return Replayer(dcfg, fcfg, mcfg, _store(source), settings.api_url)


@st.cache_data(ttl=30)
def _runs(source: str) -> data.Result:
    return BUNDLE.experiment_runs() if BUNDLE is not None else data.experiment_runs(settings, rcfg)


def _predict(payload: dict[str, Any]) -> data.Result:
    return (
        BUNDLE.predict(payload)
        if BUNDLE is not None
        else data.api_predict(settings.api_url, payload)
    )


def _fmt_pct(v: Any) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:+.0%}"


store = _store(SOURCE)

# ---------------------------------------------------------------- header + status
st.title("AirCast · 24-hour PM2.5 forecasting for Beijing")
st.caption(
    "Educational MLOps project on the UCI Beijing Multi-Site Air Quality dataset (CC BY 4.0). "
    "Not an official air-quality advisory."
)
with st.sidebar:
    st.subheader("Backends")
    if BUNDLE is not None:
        man = BUNDLE.manifest
        st.code(f"Mode    snapshot (hosted)\nModel   v{man['champion_version']} in-process\n"
                f"Export  {man['exported_at'][:16]}\nCommit  {str(man.get('git_commit'))[:8]}",
                language=None)  # fmt: skip
    else:
        st.code(f"API     {settings.api_url}\nMLflow  {settings.tracking_uri}\nDB      {settings.db_url}",
                language=None)  # fmt: skip
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()

if BUNDLE is not None:
    health, info = BUNDLE.health(), BUNDLE.model_info()
    st.info(
        f"**Hosted snapshot.** This page runs the champion model (v{BUNDLE.manifest['champion_version']}) "
        "inside the dashboard, using the same serving code as the API. Registry, monitoring and "
        f"retraining data were exported on {BUNDLE.manifest['exported_at'][:10]} from the full "
        "MLOps stack (API + MLflow + database), which runs locally or in Docker."
    )
else:
    health = data.api_get(settings.api_url, "/health")
    info = data.api_get(settings.api_url, "/model-info") if health.ok else None

tab_overview, tab_forecast, tab_models, tab_monitor, tab_retrain = st.tabs(
    ["Overview", "Forecast", "Models & experiments", "Monitoring", "Retraining"]
)

# ---------------------------------------------------------------- overview
with tab_overview:
    if health.ok:
        h = health.data
        label = {"ok": "✅ API healthy", "degraded": "⚠️ API degraded"}.get(h["status"], h["status"])
        if BUNDLE is not None:
            label = "✅ Model loaded in-process (hosted snapshot, no API)"
        st.success(f"{label} — serving model version {h['model_version']} "
                   f"(registry champion: {h['registry_champion_version']})")  # fmt: skip
        if h.get("detail"):
            st.warning(h["detail"])
    elif health.status_code == 503:
        st.error(f"⛔ API is up but has no approved model: {health.error}")
    else:
        st.error(f"⛔ {health.error}")

    cols = st.columns(4)
    if info and info.ok:
        m = info.data
        test = m["test_metrics"]
        cols[0].metric("Champion", f"v{m['version']}", m["model_family"])
        cols[1].metric("Test MAE (µg/m³)", f"{test['mae']:.1f}",
                       help=f"Evaluation window {m['eval_window']}")  # fmt: skip
        cols[2].metric("Test skill vs persistence", _fmt_pct(test.get("skill_vs_persistence")))
        cols[3].metric("Test event recall (>75)", f"{test['event_recall']:.2f}")
    mon = data.monitoring_table(store)
    if mon.ok and not mon.data.empty:
        df = mon.data
        latest = df.iloc[-1]
        st.subheader("Production replay (never-used year, Mar 2016 – Feb 2017)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Months monitored", len(df))
        c2.metric("Latest verdict", VERDICT_ICON.get(latest["verdict"], latest["verdict"]),
                  latest["month"])  # fmt: skip
        weighted = (df["model MAE"] * df["labelled"]).sum() / df["labelled"].sum()
        pers = (df["persistence MAE"] * df["labelled"]).sum() / df["labelled"].sum()
        c3.metric("Replay MAE (labelled-weighted)", f"{weighted:.1f}", f"persistence {pers:.1f}",
                  delta_color="off")  # fmt: skip
        c4.metric("Replay skill", _fmt_pct(1 - weighted / pers))
    counts = data.prediction_counts(store)
    if counts.ok:
        st.caption("Forecasts logged in the operational database")
        st.dataframe(counts.data, hide_index=True, width="content")

# ---------------------------------------------------------------- forecast
with tab_forecast:
    st.markdown(
        "Pick a station and a forecast issue time from the **replay year**. The form sends the "
        "real 28 hours of observations before that time plus the weather forecast for t+24 h "
        "(observed weather + *synthetic* forecast noise, as in training) to the model."
    )
    try:
        replayer = _replayer(SOURCE)
    except Exception as exc:  # data files not available (e.g. a minimal container)
        st.warning(f"Real observations not available here ({exc}). Run `make data preprocess`.")
        replayer = None
    if replayer is not None:
        lo, hi = (pd.Timestamp(d) for d in dcfg.split.replay)
        c1, c2, c3 = st.columns(3)
        stations = replayer.stations()
        default = stations.index("Dongsi") if "Dongsi" in stations else 0
        station = c1.selectbox("Station", stations, index=default)
        day = c2.date_input("Issue date", value=pd.Timestamp("2016-12-19").date(),
                            min_value=lo.date(), max_value=(hi - pd.Timedelta(days=1)).date())  # fmt: skip
        hour = c3.selectbox("Issue hour", list(range(24)), index=12)
        issued = pd.Timestamp(day) + pd.Timedelta(hours=hour)
        payload = replayer.build_request(station, issued)
        if payload is None:
            st.warning("No weather 24 h later in the data for this time, so nothing to forecast.")
        else:
            with st.expander("Weather forecast for the target time (editable)"):
                fc = payload["forecast"]
                f1, f2, f3 = st.columns(3)
                fc["TEMP"] = f1.number_input("Temperature °C", value=round(fc["TEMP"], 1))
                fc["DEWP"] = f2.number_input("Dew point °C", value=round(fc["DEWP"], 1))
                fc["PRES"] = f3.number_input("Pressure hPa", value=round(fc["PRES"], 1))
                fc["WSPM"] = f1.number_input("Wind speed m/s", value=round(fc["WSPM"], 1),
                                             min_value=0.0)  # fmt: skip
                fc["wind_dir_deg"] = f2.number_input("Wind from (°)", value=round(float(fc["wind_dir_deg"]), 1),
                                                     min_value=0.0, max_value=359.9)  # fmt: skip
                fc["RAIN"] = f3.number_input("Rain mm", value=round(fc["RAIN"], 1), min_value=0.0)
            obs = pd.DataFrame(payload["observations"])
            obs["timestamp"] = pd.to_datetime(obs["timestamp"])
            with st.expander(f"Input observations ({len(obs)} hours, real data)"):
                st.dataframe(obs, hide_index=True)
            if st.button("Forecast PM2.5 for t+24 h", type="primary"):
                res = _predict(payload)
                if not res.ok:
                    st.error(f"HTTP {res.status_code}: {res.error}")
                else:
                    out = res.data
                    measured = replayer.measured(station, pd.Timestamp(out["target_time"]))
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Forecast PM2.5", f"{out['pm25_forecast']:.0f} µg/m³")
                    k2.metric("High-pollution alert (>75)",
                              "⚠️ YES" if out["high_pollution_alert"] else "no")  # fmt: skip
                    k3.metric(
                        "Measured (truth)", "—" if measured is None else f"{measured:.0f} µg/m³"
                    )
                    st.markdown(
                        f"Air-quality category (China HJ 633-2012): **{out['aqi_category']}**"
                    )
                    st.caption(f"Model {out['model']['name']} v{out['model']['version']} "
                               f"({out['model']['alias']}) · prediction id {out['prediction_id']}")  # fmt: skip
                    series = obs[["timestamp", "PM2.5"]].rename(columns={"PM2.5": "value"})
                    st.altair_chart(charts.forecast_chart(series, out, measured, THEME),
                                    width="stretch")  # fmt: skip

# ---------------------------------------------------------------- models & experiments
with tab_models:
    versions = (
        BUNDLE.registry_versions() if BUNDLE is not None else data.registry_versions(settings, rcfg)
    )
    st.subheader("Model registry")
    if not versions.ok:
        st.error(versions.error)
    elif versions.data.empty:
        st.info("No registered versions yet. Run `make train`.")
    else:
        st.dataframe(versions.data, hide_index=True)
        st.caption("Only the version with alias **champion** is served by the API.")
    runs = _runs(SOURCE)
    st.subheader("Experiment history (MLflow)")
    if not runs.ok:
        st.error(runs.error)
    else:
        parents = data.training_runs(runs.data)
        if parents.empty:
            st.info("No training runs logged yet.")
        else:
            st.dataframe(parents.drop(columns=["run_id"]), hide_index=True)
            choice: str = st.selectbox(
                "Compare candidates of run",
                parents["run_id"],
                format_func=lambda rid: (
                    f"{rid[:8]} · " + str(parents.set_index("run_id").loc[rid, "started"])[:16]
                ),
            )
            cands = data.candidate_runs(runs.data, choice)
            if not cands.empty:
                cands["label"] = cands["model"] + cands["baseline"].map(
                    {True: " (baseline)", False: ""}
                )
                st.altair_chart(charts.horizontal_bars(cands, "label", "val MAE",
                                                       "Validation MAE (µg/m³) — lower is better",
                                                       THEME), width="stretch")  # fmt: skip
                st.dataframe(cands.drop(columns=["label"]), hide_index=True)

# ---------------------------------------------------------------- monitoring
with tab_monitor:
    st.info(
        "**Drift is not failure.** Data drift and prediction drift say the inputs/outputs look "
        "different; only performance on real measurements (24 h later) shows degradation. "
        "Evidently's default drift tests flag 76–96 % of features every month here, even in "
        "months where the model is known to be good, so drift alerts use per-feature "
        "thresholds calibrated on those known-good months."
    )
    mon = data.monitoring_table(store)
    if not mon.ok:
        st.error(mon.error)
    elif mon.data.empty:
        st.info("No monitoring runs yet. Start the API and run `make simulate`.")
    else:
        df = mon.data.copy()
        view = df.assign(verdict=df["verdict"].map(lambda v: VERDICT_ICON.get(v, v)))
        st.dataframe(
            view[["month", "verdict", "model version", "labelled", "model MAE", "persistence MAE",
                  "skill", "bias", "event recall", "persistence event recall",
                  "default drift share", "calibrated abnormal share", "alerts"]],
            hide_index=True,
            column_config={
                "skill": st.column_config.NumberColumn(format="percent"),
                "default drift share": st.column_config.NumberColumn(format="percent"),
                "calibrated abnormal share": st.column_config.NumberColumn(format="percent"),
                "model MAE": st.column_config.NumberColumn(format="%.1f"),
                "persistence MAE": st.column_config.NumberColumn(format="%.1f"),
                "bias": st.column_config.NumberColumn(format="%.1f"),
                "event recall": st.column_config.NumberColumn(format="%.2f"),
                "persistence event recall": st.column_config.NumberColumn(format="%.2f"),
            },
        )  # fmt: skip
        left, right = st.columns(2)
        with left:
            st.markdown("**Forecast error by month** (MAE, µg/m³; lower is better)")
            st.altair_chart(charts.two_series_lines(
                df, "month", {"model MAE": "blue", "persistence MAE": "orange"}, y_title="MAE (µg/m³)",
                theme=THEME), width="stretch")  # fmt: skip
        with right:
            st.markdown("**Skill vs persistence by month** (higher is better)")
            st.caption(
                f"Dashed line: performance alert below {mcfg.performance.min_skill_vs_persistence:.0%} skill."
            )
            st.altair_chart(charts.bars_with_threshold(
                df, "month", "skill", y_title="skill", threshold=mcfg.performance.min_skill_vs_persistence,
                threshold_label=f"alert below {mcfg.performance.min_skill_vs_persistence:.0%}", theme=THEME),
                width="stretch")  # fmt: skip
        st.markdown("**Data drift by month: Evidently defaults vs calibrated** (share of features)")
        st.altair_chart(charts.two_series_lines(
            df, "month", {"default drift share": "orange", "calibrated abnormal share": "blue"},
            y_title="share of monitored features", theme=THEME,
            threshold=mcfg.drift.abnormal_share_alert), width="stretch")  # fmt: skip
        st.caption(f"Dashed line: calibrated alert threshold, {mcfg.drift.abnormal_share_alert:.0%} of features "
                   "beyond their normal range. Default-test shares are shown for transparency only.")  # fmt: skip

        st.subheader("Evidently reports")
        month = st.selectbox("Month", df["month"], index=len(df) - 1)
        report = st.radio("Report", ["performance", "data_drift_seasonal", "data_drift_raw"],
                          horizontal=True)  # fmt: skip
        path = Path(settings.home) / "reports" / "monitoring" / month / f"{report}.html"
        if path.exists():
            if st.toggle("Show report here (≈6 MB, slow)"):
                components.html(path.read_text(), height=900, scrolling=True)
            st.caption(f"File: {path}")
        elif BUNDLE is not None:
            st.caption("Evidently HTML reports (~6 MB each) are not part of the hosted snapshot; "
                       "the numbers above come from their JSON summaries.")  # fmt: skip
        else:
            st.warning(
                f"{path.name} not found for {month} (regenerate with `make monitor MONTH={month}`)."
            )

# ---------------------------------------------------------------- retraining
with tab_retrain:
    events = data.retraining_table(store)
    if not events.ok:
        st.error(events.error)
    elif events.data.empty:
        st.info(
            "No retraining runs recorded yet. Run `make retrain-check` to see the triggers, "
            "`make retrain` to retrain when one fires, or `make simulate-retrain` for the replay "
            "year. Every attempt (trigger, candidate vs champion, decision) appears here."
        )
    else:
        table = data.retraining_summary(events.data)
        st.dataframe(table, hide_index=True)
        st.caption(
            "Triggers decide when to TRY retraining; gates decide whether a candidate may serve. "
            "Candidate and champion are scored on the same recent window that neither trained on. "
            "`kept_champion` = the candidate was registered as challenger but was not better."
        )
        promoted = table[table["decision"] == "promoted"]
        if not promoted.empty:
            st.success(
                f"Last promotion: v{promoted.iloc[0]['candidate']} at {promoted.iloc[0]['as of']}. "
                "Undo with `make rollback`."
            )
