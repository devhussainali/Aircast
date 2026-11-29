"""Altair charts for the dashboard.

Colour rules (validated with the dataviz palette validator, light and dark):
* categorical slot 1 (blue) = the model, slot 2 (orange) = persistence / comparison,
  slot 3 (aqua) = measured truth. Assigned by entity, never by rank or cycled.
* thin marks: 2 px lines, >= 8 px markers, recessive grid, one y-axis per chart.
* every chart carries tooltips and is shown with a data table beneath it (the orange slot is
  below 3:1 contrast on white, so values are never colour-only).
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

PALETTE = {
    "light": {
        "blue": "#257de0",
        "orange": "#f47230",
        "aqua": "#00b894",
        "rule": "#666666",
        "text": "#191919",
    },
    "dark": {
        "blue": "#338ced",
        "orange": "#e76624",
        "aqua": "#00a888",
        "rule": "#9c9c9c",
        "text": "#efefef",
    },
}


def colors(theme: str) -> dict[str, str]:
    return PALETTE["dark" if theme == "dark" else "light"]


def _base(chart: alt.Chart, height: int = 280) -> Any:
    return (
        chart.properties(height=height)
        .configure_axis(grid=True, gridOpacity=0.15, domain=False, tickColor="#88888855")
        .configure_view(strokeWidth=0)
        .configure_legend(orient="top", title=None)
    )


def two_series_lines(
    df: pd.DataFrame,
    x: str,
    series: dict[str, str],
    *,
    y_title: str,
    theme: str,
    x_title: str = "",
    threshold: float | None = None,
) -> Any:
    """Two (or three) named series over time, e.g. model vs persistence MAE by month.

    ``series`` maps column name -> palette slot name.
    """
    c = colors(theme)
    long = df.melt(id_vars=[x], value_vars=list(series), var_name="series", value_name="value")
    domain, rng = list(series), [c[slot] for slot in series.values()]
    color = alt.Color("series:N", scale=alt.Scale(domain=domain, range=rng),
                      legend=alt.Legend(orient="top"))  # fmt: skip
    base = alt.Chart(long).encode(
        x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=True)),
        color=color,
        tooltip=[alt.Tooltip(f"{x}:O"), "series:N", alt.Tooltip("value:Q", format=".1f")],
    )
    lines = base.mark_line(strokeWidth=2)
    points = base.mark_point(size=64, filled=True, strokeWidth=2)
    layers = lines + points
    if threshold is not None:  # dashed reference line; its meaning is stated in the caption
        layers += (
            alt.Chart(pd.DataFrame({"t": [threshold]}))
            .mark_rule(color=c["rule"], strokeDash=[4, 4], strokeWidth=1.5)
            .encode(y="t:Q")
        )
    return _base(layers)


def bars_with_threshold(df: pd.DataFrame, x: str, y: str, *, y_title: str, threshold: float,
                        threshold_label: str, theme: str, percent: bool = True) -> Any:  # fmt: skip
    """One series as bars (e.g. monthly skill) plus a labelled reference rule."""
    c = colors(theme)
    fmt = ".0%" if percent else ".1f"
    bars = (
        alt.Chart(df)
        .mark_bar(color=c["blue"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=22)
        .encode(
            x=alt.X(f"{x}:O", title="", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=fmt), scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip(f"{x}:O"), alt.Tooltip(f"{y}:Q", format=fmt)],
        )
    )
    del threshold_label  # shown in the caption: an in-plot label collides with the bars
    rule = (
        alt.Chart(pd.DataFrame({"t": [threshold]}))
        .mark_rule(color=c["rule"], strokeDash=[4, 4], strokeWidth=1.5)
        .encode(y="t:Q")
    )
    return _base(bars + rule)


def horizontal_bars(df: pd.DataFrame, label: str, value: str, x_title: str, theme: str) -> Any:
    c = colors(theme)
    chart = (
        alt.Chart(df)
        .mark_bar(color=c["blue"], cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
        .encode(
            y=alt.Y(f"{label}:N", sort="x", title="", axis=alt.Axis(labelLimit=260)),
            x=alt.X(f"{value}:Q", title=x_title, scale=alt.Scale(zero=True)),
            tooltip=[f"{label}:N", alt.Tooltip(f"{value}:Q", format=".2f")],
        )
    )
    labels = chart.mark_text(align="left", dx=4, color=c["text"]).encode(
        text=alt.Text(f"{value}:Q", format=".1f")
    )
    return _base(chart + labels, height=max(160, 34 * len(df)))


def forecast_chart(observed: pd.DataFrame, forecast: dict[str, Any],
                   measured: float | None, theme: str) -> Any:  # fmt: skip
    """Observed PM2.5 (line), the 24 h forecast (point) and, if known, the measured value."""
    c = colors(theme)
    obs = observed.assign(series="observed PM2.5 (input)")
    pts = [{"timestamp": pd.Timestamp(forecast["target_time"]), "value": forecast["pm25_forecast"],
            "series": "forecast (t+24 h)"}]  # fmt: skip
    if measured is not None:
        pts.append({"timestamp": pd.Timestamp(forecast["target_time"]), "value": measured,
                    "series": "measured at target time"})  # fmt: skip
    points = pd.DataFrame(pts)
    domain = ["observed PM2.5 (input)", "forecast (t+24 h)", "measured at target time"]
    scale = alt.Scale(domain=domain, range=[c["blue"], c["orange"], c["aqua"]])
    enc = {
        "x": alt.X("timestamp:T", title="Beijing local time"),
        "y": alt.Y("value:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True)),
        "color": alt.Color("series:N", scale=scale, legend=alt.Legend(orient="top")),
        "tooltip": [alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M"), "series:N",
                    alt.Tooltip("value:Q", format=".1f")],
    }  # fmt: skip
    line = alt.Chart(obs).mark_line(strokeWidth=2).encode(**enc)
    dots = (
        alt.Chart(points)
        .mark_point(size=120, filled=True, stroke="white", strokeWidth=2)
        .encode(**enc)
    )
    rule = (
        alt.Chart(pd.DataFrame({"t": [75.0]}))
        .mark_rule(color=c["rule"], strokeDash=[4, 4], strokeWidth=1.5)
        .encode(y="t:Q")
    )
    note = (
        alt.Chart(pd.DataFrame({"t": [75.0], "label": ["alert threshold 75"]}))
        .mark_text(align="left", dx=4, dy=-6, color=c["rule"])
        .encode(y="t:Q", x=alt.value(0), text="label:N")
    )
    return _base(line + dots + rule + note, height=300)
