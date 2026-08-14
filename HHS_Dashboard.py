import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Scikit-learn is optional. The dashboard still works without it.
try:
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

st.set_page_config(
    page_title="Predictive Forecasting of Care Load & Placement Demand",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: .2rem;
}
.subtitle {
    color: #94a3b8;
    margin-bottom: 1rem;
}
.kpi {
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">Predictive Forecasting of Care Load & Placement Demand</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Interactive forecasting, model comparison, confidence intervals, scenario planning and live operational analysis.</div>',
    unsafe_allow_html=True
)


uploaded_file = st.sidebar.file_uploader(
    "Upload care CSV",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("care.csv")
    except FileNotFoundError:
        st.error("Please upload your CSV file.")
        st.stop()
    


def clean_numeric(series):
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan}),
        errors="coerce"
    )


def load_data(uploaded):
    """Load the uploaded CSV, or fall back to care.csv in the project folder."""
    if uploaded is not None:
        return pd.read_csv(uploaded)

    try:
        return pd.read_csv("care.csv")
    except FileNotFoundError:
        raise FileNotFoundError(
            "care.csv was not found. Upload your CSV using the sidebar "
            "or place care.csv beside HHS_Dashboard.py."
        )


uploaded = st.sidebar.file_uploader(
    "Upload care CSV",
    type=["csv"],
    key="care_csv_uploader"
)

try:
    raw = load_data(uploaded)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

df = raw.copy()

# Required columns from the supplied care dataset.
required = [
    "Date",
    "Children in HHS Care",
    "Children discharged from HHS Care"
]
missing = [c for c in required if c not in df.columns]

if missing:
    st.error("Missing required column(s): " + ", ".join(missing))
    st.info("Required columns: Date, Children in HHS Care, Children discharged from HHS Care")
    st.stop()

# IMPORTANT FIX:
# The supplied CSV stores numeric values as text with commas, e.g. "6,566".
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Care Load"] = clean_numeric(df["Children in HHS Care"])
df["Discharge Demand"] = clean_numeric(df["Children discharged from HHS Care"])

if "Net Flow" in df.columns:
    df["Net Flow"] = clean_numeric(df["Net Flow"])
else:
    df["Net Flow"] = np.nan

original_rows = len(df)
df = (
    df.dropna(subset=["Date", "Care Load", "Discharge Demand"])
      .sort_values("Date")
      .drop_duplicates(subset=["Date"], keep="last")
      .reset_index(drop=True)
)

if len(df) < 10:
    st.error(
        f"Only {len(df)} usable observations were found after cleaning. "
        "At least 10 observations are required."
    )
    st.stop()

# Sidebar controls
st.sidebar.header("⚙️ Forecast Controls")

horizon = st.sidebar.slider(
    "Forecast horizon (days)", 7, 120, 30, 1
)

max_history = min(365, len(df))
default_history = min(180, max_history)
if max_history < 30:
    default_history = max_history

history_days = st.sidebar.slider(
    "Historical window (days)",
    10,
    max_history,
    default_history,
    1
)

models = ["Naive", "Moving Average", "Linear Trend"]
if SKLEARN_AVAILABLE:
    models.append("Random Forest")

model_name = st.sidebar.selectbox("Forecast model", models)
confidence = st.sidebar.slider("Confidence interval (%)", 80, 99, 95, 1)
scenario_mode = st.sidebar.radio(
    "Scenario view",
    ["Baseline", "Compare scenarios", "Stress test"]
)
rolling_window = st.sidebar.slider(
    "Rolling analysis window", 7, min(60, len(df)), min(14, len(df)), 1
)
show_points = st.sidebar.checkbox("Show forecast points", True)

# Model functions
def fit_predict(series, forecast_horizon, selected_model):
    y = np.asarray(series, dtype=float)
    n = len(y)

    if n == 0:
        return np.zeros(forecast_horizon), np.array([])

    if selected_model == "Naive":
        pred = np.repeat(y[-1], forecast_horizon)
        fitted = np.repeat(y[-1], n)

    elif selected_model == "Moving Average":
        window = min(14, max(3, n // 5))
        avg = np.mean(y[-window:])
        pred = np.repeat(avg, forecast_horizon)
        fitted = pd.Series(y).rolling(
            window, min_periods=1
        ).mean().to_numpy()

    elif selected_model == "Linear Trend":
        x = np.arange(n)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        xf = np.arange(n, n + forecast_horizon)
        pred = intercept + slope * xf

    else:
        # Random Forest requires scikit-learn.
        lags = min(14, max(3, n // 10))

        if n <= lags + 3:
            x = np.arange(n)
            slope, intercept = np.polyfit(x, y, 1)
            fitted = intercept + slope * x
            xf = np.arange(n, n + forecast_horizon)
            pred = intercept + slope * xf
        else:
            X, yy = [], []
            for i in range(lags, n):
                vals = y[i-lags:i]
                recent = vals[-min(7, len(vals)):]
                X.append(np.r_[vals, np.mean(recent), np.std(recent)])
                yy.append(y[i])

            rf = RandomForestRegressor(
                n_estimators=250,
                random_state=42,
                min_samples_leaf=2
            )
            rf.fit(np.asarray(X), np.asarray(yy))

            history = list(y)
            pred_list = []

            for _ in range(forecast_horizon):
                vals = np.asarray(history[-lags:])
                recent = vals[-min(7, len(vals)):]
                feature = np.r_[
                    vals,
                    np.mean(recent),
                    np.std(recent)
                ]
                next_value = float(rf.predict([feature])[0])
                next_value = max(0.0, next_value)
                pred_list.append(next_value)
                history.append(next_value)

            pred = np.asarray(pred_list)

            fitted = np.full(n, np.nan)
            for i in range(lags, n):
                vals = y[i-lags:i]
                recent = vals[-min(7, len(vals)):]
                feature = np.r_[
                    vals,
                    np.mean(recent),
                    np.std(recent)
                ]
                fitted[i] = rf.predict([feature])[0]

            fitted[:lags] = y[:lags]

    return np.maximum(0, np.asarray(pred)), np.asarray(fitted)


def evaluate_model(series, selected_model):
    y = np.asarray(series, dtype=float)
    if len(y) < 12:
        return np.nan, np.nan

    test_size = max(3, min(30, len(y) // 5))
    train = y[:-test_size]
    actual = y[-test_size:]

    predicted, _ = fit_predict(train, test_size, selected_model)

    if SKLEARN_AVAILABLE:
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
    else:
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    return float(mae), float(rmse)


# Current KPI calculations
latest = df.iloc[-1]
previous = df.iloc[-2]

care_change = latest["Care Load"] - previous["Care Load"]
discharge_change = latest["Discharge Demand"] - previous["Discharge Demand"]

care_pct = (
    care_change / previous["Care Load"] * 100
    if previous["Care Load"] != 0 else 0
)
discharge_pct = (
    discharge_change / previous["Discharge Demand"] * 100
    if previous["Discharge Demand"] != 0 else 0
)

# Main KPI row
k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Latest Care Load",
    f"{latest['Care Load']:,.0f}",
    f"{care_change:+,.0f} ({care_pct:+.1f}%)"
)
k2.metric(
    "Latest Discharge Demand",
    f"{latest['Discharge Demand']:,.0f}",
    f"{discharge_change:+,.0f} ({discharge_pct:+.1f}%)"
)
k3.metric(
    "Average Care Load",
    f"{df['Care Load'].mean():,.0f}"
)
k4.metric(
    "Peak Care Load",
    f"{df['Care Load'].max():,.0f}"
)
k5.metric(
    "Usable Observations",
    f"{len(df):,}"
)

# Forecast data
history = df.tail(history_days).copy()
care_series = history["Care Load"].to_numpy()
discharge_series = history["Discharge Demand"].to_numpy()

care_pred, care_fit = fit_predict(care_series, horizon, model_name)
discharge_pred, discharge_fit = fit_predict(
    discharge_series, horizon, model_name
)

last_date = df["Date"].max()
future_dates = pd.date_range(
    last_date + pd.Timedelta(days=1),
    periods=horizon,
    freq="D"
)

# Residual-based confidence intervals
care_residuals = care_series - care_fit
discharge_residuals = discharge_series - discharge_fit

care_sigma = np.nanstd(care_residuals, ddof=1)
discharge_sigma = np.nanstd(discharge_residuals, ddof=1)

if not np.isfinite(care_sigma) or care_sigma == 0:
    care_sigma = max(1.0, np.nanstd(care_series) * 0.05)

if not np.isfinite(discharge_sigma) or discharge_sigma == 0:
    discharge_sigma = max(1.0, np.nanstd(discharge_series) * 0.05)

z_values = {
    80: 1.282,
    85: 1.440,
    90: 1.645,
    95: 1.960,
    99: 2.576
}
z = z_values[confidence]
steps = np.sqrt(np.arange(1, horizon + 1))

care_lo = np.maximum(
    0, care_pred - z * care_sigma * steps
)
care_hi = care_pred + z * care_sigma * steps

discharge_lo = np.maximum(
    0, discharge_pred - z * discharge_sigma * steps
)
discharge_hi = discharge_pred + z * discharge_sigma * steps


# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Forecast Dashboard",
    "🤖 Model Comparison",
    "🎯 Scenario Analysis",
    "🔎 Live Analysis"
])


with tab1:
    st.subheader("Future Care Load Forecast")

    fig1 = go.Figure()

    fig1.add_trace(go.Scatter(
        x=history["Date"],
        y=history["Care Load"],
        mode="lines",
        name="Actual Care Load"
    ))

    fig1.add_trace(go.Scatter(
        x=future_dates,
        y=care_pred,
        mode="lines+markers" if show_points else "lines",
        name=f"{model_name} Forecast"
    ))

    fig1.add_trace(go.Scatter(
        x=future_dates,
        y=care_hi,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig1.add_trace(go.Scatter(
        x=future_dates,
        y=care_lo,
        mode="lines",
        fill="tonexty",
        line=dict(width=0),
        name=f"{confidence}% Confidence Interval"
    ))

    fig1.update_layout(
        height=450,
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Children in HHS Care",
        legend_title="Series"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Discharge / Placement Demand Forecast")

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=history["Date"],
        y=history["Discharge Demand"],
        mode="lines",
        name="Actual Discharge Demand"
    ))

    fig2.add_trace(go.Scatter(
        x=future_dates,
        y=discharge_pred,
        mode="lines+markers" if show_points else "lines",
        name=f"{model_name} Forecast"
    ))

    fig2.add_trace(go.Scatter(
        x=future_dates,
        y=discharge_hi,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig2.add_trace(go.Scatter(
        x=future_dates,
        y=discharge_lo,
        mode="lines",
        fill="tonexty",
        line=dict(width=0),
        name=f"{confidence}% Confidence Interval"
    ))

    fig2.update_layout(
        height=450,
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Children Discharged",
        legend_title="Series"
    )

    st.plotly_chart(fig2, use_container_width=True)

    f1, f2, f3, f4 = st.columns(4)

    f1.metric(
        "End Care Load Forecast",
        f"{care_pred[-1]:,.0f}"
    )
    f2.metric(
        "Average Forecast Care Load",
        f"{care_pred.mean():,.0f}"
    )
    f3.metric(
        "End Discharge Forecast",
        f"{discharge_pred[-1]:,.0f}"
    )
    f4.metric(
        "Average Forecast Discharge",
        f"{discharge_pred.mean():,.0f}"
    )

    st.subheader("Forecast Confidence Range")

    confidence_table = pd.DataFrame({
        "Date": future_dates,
        "Care Forecast": care_pred,
        "Care Lower": care_lo,
        "Care Upper": care_hi,
        "Discharge Forecast": discharge_pred,
        "Discharge Lower": discharge_lo,
        "Discharge Upper": discharge_hi
    })

    st.dataframe(
        confidence_table.style.format({
            "Care Forecast": "{:,.0f}",
            "Care Lower": "{:,.0f}",
            "Care Upper": "{:,.0f}",
            "Discharge Forecast": "{:,.0f}",
            "Discharge Lower": "{:,.0f}",
            "Discharge Upper": "{:,.0f}"
        }),
        use_container_width=True
    )


with tab2:
    st.subheader("Model Selection & Comparison")

    model_rows = []

    for model in models:
        care_mae, care_rmse = evaluate_model(
            df["Care Load"].tail(history_days),
            model
        )
        discharge_mae, discharge_rmse = evaluate_model(
            df["Discharge Demand"].tail(history_days),
            model
        )

        model_rows.append({
            "Model": model,
            "Care MAE": care_mae,
            "Care RMSE": care_rmse,
            "Discharge MAE": discharge_mae,
            "Discharge RMSE": discharge_rmse
        })

    comparison = pd.DataFrame(model_rows)

    st.dataframe(
        comparison.style.format({
            "Care MAE": "{:,.2f}",
            "Care RMSE": "{:,.2f}",
            "Discharge MAE": "{:,.2f}",
            "Discharge RMSE": "{:,.2f}"
        }),
        use_container_width=True
    )

    mc1, mc2 = st.columns(2)

    with mc1:
        chart = go.Figure(go.Bar(
            x=comparison["Model"],
            y=comparison["Care MAE"],
            text=comparison["Care MAE"].round(0),
            textposition="auto"
        ))
        chart.update_layout(
            title="Care Load Model MAE",
            height=400,
            yaxis_title="MAE"
        )
        st.plotly_chart(chart, use_container_width=True)

    with mc2:
        chart = go.Figure(go.Bar(
            x=comparison["Model"],
            y=comparison["Discharge MAE"],
            text=comparison["Discharge MAE"].round(0),
            textposition="auto"
        ))
        chart.update_layout(
            title="Discharge Demand Model MAE",
            height=400,
            yaxis_title="MAE"
        )
        st.plotly_chart(chart, use_container_width=True)

    mc3, mc4 = st.columns(2)

    with mc3:
        chart = go.Figure(go.Bar(
            x=comparison["Model"],
            y=comparison["Care RMSE"],
            text=comparison["Care RMSE"].round(0),
            textposition="auto"
        ))
        chart.update_layout(
            title="Care Load Model RMSE",
            height=400,
            yaxis_title="RMSE"
        )
        st.plotly_chart(chart, use_container_width=True)

    with mc4:
        chart = go.Figure(go.Bar(
            x=comparison["Model"],
            y=comparison["Discharge RMSE"],
            text=comparison["Discharge RMSE"].round(0),
            textposition="auto"
        ))
        chart.update_layout(
            title="Discharge Demand Model RMSE",
            height=400,
            yaxis_title="RMSE"
        )
        st.plotly_chart(chart, use_container_width=True)

    best_care = comparison.loc[
        comparison["Care MAE"].idxmin(), "Model"
    ]
    best_discharge = comparison.loc[
        comparison["Discharge MAE"].idxmin(), "Model"
    ]

    st.success(
        f"Best holdout model — Care Load: {best_care} | "
        f"Discharge Demand: {best_discharge}. "
        "Lower MAE/RMSE is better."
    )

    if not SKLEARN_AVAILABLE:
        st.warning(
            "Scikit-learn is not installed, so Random Forest is hidden. "
            "Install it with: python -m pip install scikit-learn"
        )


with tab3:
    st.subheader("Scenario Comparison View")

    if scenario_mode == "Stress test":
        low_multiplier = 0.70
        high_multiplier = 1.25
    elif scenario_mode == "Baseline":
        low_multiplier = 1.00
        high_multiplier = 1.00
    else:
        low_multiplier = 0.85
        high_multiplier = 1.15

    scenario_fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Care Load Scenarios",
            "Discharge / Placement Demand Scenarios"
        )
    )

    scenario_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=care_pred * low_multiplier,
            name="Low Scenario",
            mode="lines"
        ),
        row=1, col=1
    )

    scenario_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=care_pred,
            name="Baseline",
            mode="lines"
        ),
        row=1, col=1
    )

    scenario_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=care_pred * high_multiplier,
            name="High Scenario",
            mode="lines"
        ),
        row=1, col=1
    )

    scenario_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=discharge_pred * low_multiplier,
            name="Low Scenario",
            mode="lines",
            showlegend=False
        ),
        row=2, col=1
    )

    scenario_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=discharge_pred,
            name="Baseline",
            mode="lines",
            showlegend=False
        ),
        row=2, col=1
    )

    scenario_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=discharge_pred * high_multiplier,
            name="High Scenario",
            mode="lines",
            showlegend=False
        ),
        row=2, col=1
    )

    scenario_fig.update_yaxes(
        title_text="Children in HHS Care",
        row=1, col=1
    )
    scenario_fig.update_yaxes(
        title_text="Children Discharged",
        row=2, col=1
    )
    scenario_fig.update_layout(
        height=720,
        hovermode="x unified"
    )

    st.plotly_chart(scenario_fig, use_container_width=True)

    st.info(
        f"Scenario assumptions: Low = {low_multiplier:.0%}, "
        f"Baseline = 100%, High = {high_multiplier:.0%} "
        "of the selected-model forecast."
    )

    scenario_table = pd.DataFrame({
        "Scenario": ["Low", "Baseline", "High"],
        "End Care Load": [
            care_pred[-1] * low_multiplier,
            care_pred[-1],
            care_pred[-1] * high_multiplier
        ],
        "End Discharge Demand": [
            discharge_pred[-1] * low_multiplier,
            discharge_pred[-1],
            discharge_pred[-1] * high_multiplier
        ]
    })

    st.dataframe(
        scenario_table.style.format({
            "End Care Load": "{:,.0f}",
            "End Discharge Demand": "{:,.0f}"
        }),
        use_container_width=True
    )


with tab4:
    st.subheader("Live Analysis")

    live = df.copy()
    live["Care Rolling Mean"] = (
        live["Care Load"].rolling(rolling_window).mean()
    )
    live["Discharge Rolling Mean"] = (
        live["Discharge Demand"].rolling(rolling_window).mean()
    )
    live["Care Change %"] = live["Care Load"].pct_change() * 100
    live["Discharge Change %"] = (
        live["Discharge Demand"].pct_change() * 100
    )

    la1, la2 = st.columns(2)

    with la1:
        chart = go.Figure()
        chart.add_trace(go.Scatter(
            x=live["Date"],
            y=live["Care Load"],
            name="Care Load",
            mode="lines"
        ))
        chart.add_trace(go.Scatter(
            x=live["Date"],
            y=live["Care Rolling Mean"],
            name=f"{rolling_window}-day Rolling Mean",
            mode="lines"
        ))
        chart.update_layout(
            title="Care Load Trend & Rolling Mean",
            height=420,
            hovermode="x unified"
        )
        st.plotly_chart(chart, use_container_width=True)

    with la2:
        chart = go.Figure()
        chart.add_trace(go.Scatter(
            x=live["Date"],
            y=live["Discharge Demand"],
            name="Discharge Demand",
            mode="lines"
        ))
        chart.add_trace(go.Scatter(
            x=live["Date"],
            y=live["Discharge Rolling Mean"],
            name=f"{rolling_window}-day Rolling Mean",
            mode="lines"
        ))
        chart.update_layout(
            title="Discharge Demand Trend & Rolling Mean",
            height=420,
            hovermode="x unified"
        )
        st.plotly_chart(chart, use_container_width=True)

    # Month-level analysis
    monthly = (
        live.assign(MonthNum=live["Date"].dt.month)
        .groupby("MonthNum")
        .agg(
            Average_Care_Load=("Care Load", "mean"),
            Average_Discharge_Demand=("Discharge Demand", "mean"),
            Maximum_Care_Load=("Care Load", "max"),
            Maximum_Discharge_Demand=("Discharge Demand", "max")
        )
        .reset_index()
    )

    monthly["Month"] = pd.to_datetime(
        monthly["MonthNum"], format="%m"
    ).dt.strftime("%b")

    st.subheader("Monthly Demand Pattern")

    chart = go.Figure()
    chart.add_trace(go.Bar(
        x=monthly["Month"],
        y=monthly["Average_Care_Load"],
        name="Average Care Load"
    ))
    chart.add_trace(go.Bar(
        x=monthly["Month"],
        y=monthly["Average_Discharge_Demand"],
        name="Average Discharge Demand"
    ))
    chart.update_layout(
        title="Average Care Load vs Discharge Demand by Month",
        barmode="group",
        height=420
    )
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Monthly Peak Analysis")

    peak_chart = go.Figure()
    peak_chart.add_trace(go.Scatter(
        x=monthly["Month"],
        y=monthly["Maximum_Care_Load"],
        mode="lines+markers",
        name="Peak Care Load"
    ))
    peak_chart.add_trace(go.Scatter(
        x=monthly["Month"],
        y=monthly["Maximum_Discharge_Demand"],
        mode="lines+markers",
        name="Peak Discharge Demand"
    ))
    peak_chart.update_layout(
        title="Monthly Peak Demand",
        height=400,
        hovermode="x unified"
    )
    st.plotly_chart(peak_chart, use_container_width=True)

    # Live insight metrics
    st.subheader("Live Operational Insights")

    recent_window = live.tail(min(30, len(live)))

    recent_care = recent_window["Care Load"].mean()
    previous_window = live.iloc[
        max(0, len(live) - 60):max(0, len(live) - 30)
    ]

    if len(previous_window) > 0:
        previous_care = previous_window["Care Load"].mean()
        recent_care_change = (
            (recent_care - previous_care) / previous_care * 100
            if previous_care else 0
        )
    else:
        recent_care_change = 0

    recent_discharge = recent_window["Discharge Demand"].mean()

    i1, i2, i3, i4 = st.columns(4)

    i1.metric(
        "30-Observation Avg Care",
        f"{recent_care:,.0f}"
    )
    i2.metric(
        "Recent Care Change",
        f"{recent_care_change:+.1f}%"
    )
    i3.metric(
        "30-Observation Avg Discharge",
        f"{recent_discharge:,.0f}"
    )
    i4.metric(
        "Forecast Horizon",
        f"{horizon} days"
    )

    st.subheader("Dataset Quality & Latest Records")

    q1, q2, q3, q4 = st.columns(4)

    q1.metric(
        "Raw Rows",
        f"{original_rows:,}"
    )
    q2.metric(
        "Usable Rows",
        f"{len(df):,}"
    )
    q3.metric(
        "Date Range",
        f"{df['Date'].min():%d %b %Y} → {df['Date'].max():%d %b %Y}"
    )
    q4.metric(
        "Missing Care Values",
        f"{raw['Children in HHS Care'].isna().sum():,}"
    )

    st.dataframe(
        df.tail(20).sort_values(
            "Date", ascending=False
        ),
        use_container_width=True
    )

st.divider()

st.caption(
    "Forecasts are analytical estimates, not operational guarantees. "
    "Confidence intervals are residual-based and widen with the forecast horizon. "
    "The supplied CSV contains comma-formatted numeric values; the application "
    "automatically cleans those values before analysis."
)
