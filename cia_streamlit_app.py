"""
CIA (Correlative Impact Analysis) Dashboard with Streamlit
---------------------------------------------------------
Loads customer data, applies filters (customer size, region),
and runs OLS-based CIA with forecasts, lift, and 95% CIs.
"""

import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm
from scipy.stats import t
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="CIA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# SESSION STATE & SIDEBAR
# =========================================================

st.sidebar.header("📁 Data & Filters")

# File upload
uploaded_file = st.sidebar.file_uploader(
    "Upload customer data (CSV)",
    type=["csv"],
    help="CSV with columns: month, revenue, customer_size, region (or similar)",
)

# =========================================================
# SAMPLE DATA GENERATOR (when no file uploaded)
# =========================================================


def generate_sample_data():
    """Generate realistic sample customer data with post-period impact above 95% CI upper bound."""
    np.random.seed(42)
    months_pre = list(range(-12, 1))   # T-12 ... T0
    months_post = list(range(1, 13))   # T+1 ... T+12

    regions = ["North", "South", "East", "West"]
    sizes = ["Small", "Medium", "Large"]

    # Realistic base revenue by segment (region × size) in thousands
    region_base = {"North": 180, "South": 120, "East": 160, "West": 140}
    size_mult = {"Small": 0.6, "Medium": 1.0, "Large": 1.5}

    # Treatment effect: ~18% lift (within 10-25% range)
    TREATMENT_LIFT = 1.18

    rows = []
    for m in months_pre + months_post:
        period = "pre" if m <= 0 else "post"
        # Modest organic growth: ~1.2% MoM
        trend = m * 0.012
        # Light Q4 seasonality (months -3 to 0)
        seasonality = 0.04 if -3 <= m <= 0 else 0.0
        for r in regions:
            for s in sizes:
                base = region_base[r] * size_mult[s]
                rev = base * (1 + trend + seasonality)
                # Low noise in pre for tight PI; slightly more in post
                noise_std = 2.5 if period == "pre" else 3.0
                rev = rev + np.random.normal(0, noise_std)
                if period == "post":
                    rev = rev * TREATMENT_LIFT
                rev = max(50.0, round(rev, 2))
                rows.append({
                    "month": m,
                    "revenue": rev,
                    "customer_size": s,
                    "region": r,
                    "period": period,
                })

    return pd.DataFrame(rows)


def load_and_prepare_data(uploaded_file):
    """
    Load data from CSV or use sample. Expect columns:
    - month (int: -12..0 for pre, 1..12 for post)
    - revenue (float)
    - customer_size (str: Small, Medium, Large)
    - region (str)
    """
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            # Normalize column names
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
            col_map = {
                "customer_size": ["customer_size", "size", "customer_size_category"],
                "region": ["region", "geo", "geography"],
                "revenue": ["revenue", "rev", "sales", "value"],
                "month": ["month", "rel_month", "period", "t"],
            }
            for target, candidates in col_map.items():
                if target not in df.columns:
                    for c in candidates:
                        if c in df.columns:
                            df = df.rename(columns={c: target})
                            break
            return df
        except Exception as e:
            st.error(f"Error loading file: {e}")
            return None
    return generate_sample_data()


# =========================================================
# MAIN APP
# =========================================================

st.title("📊 CIA (Correlative Impact Analysis) Dashboard")
st.caption("Pre-period OLS trend → Post-period forecast → Lift & 95% CI")

# Load data
df_raw = load_and_prepare_data(uploaded_file)
if df_raw is None:
    st.stop()

# Show raw data info
with st.expander("📋 Raw data preview", expanded=False):
    st.dataframe(df_raw.head(100), use_container_width=True)
    st.caption(f"Rows: {len(df_raw):,} | Columns: {list(df_raw.columns)}")

# Filters
st.sidebar.subheader("Filters")
all_regions = sorted(df_raw["region"].dropna().unique().tolist()) if "region" in df_raw.columns else []
all_sizes = sorted(df_raw["customer_size"].dropna().unique().tolist()) if "customer_size" in df_raw.columns else []

selected_regions = (
    st.sidebar.multiselect(
        "Region",
        options=all_regions,
        default=all_regions,
        help="Select regions to include",
    )
    if all_regions
    else []
)
selected_sizes = (
    st.sidebar.multiselect(
        "Customer Size",
        options=all_sizes,
        default=all_sizes,
        help="Select customer sizes (by revenue)",
    )
    if all_sizes
    else []
)

# Apply filters
df_filtered = df_raw.copy()
if "region" in df_filtered.columns and selected_regions:
    df_filtered = df_filtered[df_filtered["region"].isin(selected_regions)]
if "customer_size" in df_filtered.columns and selected_sizes:
    df_filtered = df_filtered[df_filtered["customer_size"].isin(selected_sizes)]

# Aggregate by month
def _find_col(df, preferred, patterns):
    if preferred in df.columns:
        return preferred
    matches = df.columns[df.columns.str.contains(patterns, case=False, regex=True)]
    return matches[0] if len(matches) > 0 else df.columns[0]

month_col = _find_col(df_filtered, "month", "month|period|rel_month|t")
rev_col = _find_col(df_filtered, "revenue", "revenue|rev|sales|value")

agg = df_filtered.groupby(month_col)[rev_col].sum().reset_index()
agg = agg.rename(columns={month_col: "t", rev_col: "Y"})

# Split pre/post
pre_min = agg["t"].min()
pre_max = 0  # T0
post_min = 1
post_max = agg["t"].max()

df_pre = agg[(agg["t"] >= pre_min) & (agg["t"] <= pre_max)].sort_values("t").reset_index(drop=True)
df_post = agg[(agg["t"] >= post_min) & (agg["t"] <= post_max)].sort_values("t").reset_index(drop=True)

# Ensure we have enough pre data (need at least 3 points)
if len(df_pre) < 3:
    st.error("Insufficient pre-period data. Need at least 3 months. Check your data and filters.")
    st.stop()

# Rename for consistency
df_pre = df_pre.rename(columns={"t": "t", "Y": "Y"})
df_post = df_post.rename(columns={"t": "t", "Y": "Y"})

# Ensure t is 0..12 for pre and 13..24 for post (for formula compatibility)
t_pre_vals = np.arange(len(df_pre))
t_post_vals = np.arange(len(df_pre), len(df_pre) + len(df_post))
df_pre["t"] = t_pre_vals
df_post["t"] = t_post_vals

# =========================================================
# OLS FIT
# =========================================================

X_pre = sm.add_constant(df_pre["t"])
ols_model = sm.OLS(df_pre["Y"], X_pre).fit()
a, b = ols_model.params["const"], ols_model.params["t"]

df_pre["Y_hat"] = ols_model.predict(X_pre)
df_pre["e_t"] = df_pre["Y"] - df_pre["Y_hat"]

SSE = np.sum(ols_model.resid ** 2)
df_resid = int(ols_model.df_resid)
s = np.sqrt(ols_model.mse_resid)
n_pre = len(df_pre)
tbar = df_pre["t"].mean()
Sxx = np.sum((df_pre["t"] - tbar) ** 2)

# =========================================================
# FORECAST POST + LIFT
# =========================================================

X_post = sm.add_constant(df_post["t"])
pred = ols_model.get_prediction(X_post)
pred_summary = pred.summary_frame(alpha=0.05)

df_post["forecast_control"] = pred_summary["mean"].values
df_post["pi_lower"] = pred_summary["obs_ci_lower"].values
df_post["pi_upper"] = pred_summary["obs_ci_upper"].values
df_post["lift"] = df_post["Y"] - df_post["forecast_control"]

# =========================================================
# IMPACT METRICS
# =========================================================

actual_total = df_post["Y"].sum()
baseline_total = df_post["forecast_control"].sum()
impact_amount = df_post["lift"].sum()
impact_pct = impact_amount / baseline_total if baseline_total > 0 else 0

n_post = len(df_post)
sd_lift = df_post["lift"].std(ddof=1) if n_post > 1 else 0
sd_lift = sd_lift if not np.isnan(sd_lift) else 0
t_crit = t.ppf(0.975, df=n_post - 1) if n_post > 1 else 0
se_impact_amount = sd_lift * np.sqrt(n_post) if n_post > 0 else 0
impact_margin = t_crit * se_impact_amount

impact_amount_lower = impact_amount - impact_margin
impact_amount_upper = impact_amount + impact_margin

se_impact_pct = se_impact_amount / baseline_total if baseline_total > 0 else 0
impact_pct_margin = t_crit * se_impact_pct
impact_pct_lower = impact_pct - impact_pct_margin
impact_pct_upper = impact_pct + impact_pct_margin

amount_significant = (impact_amount_lower > 0) or (impact_amount_upper < 0)
pct_significant = (impact_pct_lower > 0) or (impact_pct_upper > 0)

# =========================================================
# DASHBOARD LAYOUT
# =========================================================

# KPI cards - row 1: main metrics; row 2: CI metrics (more space to avoid truncation)
r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    st.metric("Actual Total", f"{actual_total:,.0f}")
with r1c2:
    st.metric("Baseline Total", f"{baseline_total:,.0f}")
with r1c3:
    st.metric("Impact Amount", f"{impact_amount:,.0f}", delta=f"{impact_pct:.1%}")

r2c1, r2c2 = st.columns(2)
with r2c1:
    sig = "✓" if amount_significant else "—"
    st.metric("Impact Amount 95% CI", f"[{impact_amount_lower:,.0f} - {impact_amount_upper:,.0f}]", delta=sig)
with r2c2:
    st.metric("Impact % 95% CI", f"[{impact_pct_lower:.1%} - {impact_pct_upper:.1%}]", delta="✓" if pct_significant else "—")

st.divider()

# Two columns: chart + tables
col_left, col_right = st.columns([2, 1])

with col_left:
    # Normalize for plot (T0 = last pre period)
    ref_t = len(df_pre) - 1
    t0_value = df_pre.loc[df_pre["t"] == ref_t, "Y"].iloc[0]
    df_pre["rel_month"] = df_pre["t"] - ref_t
    df_post["rel_month"] = df_post["t"] - ref_t

    df_pre["Y_norm"] = df_pre["Y"] / t0_value
    df_pre["Yhat_norm"] = df_pre["Y_hat"] / t0_value
    df_post["forecast_norm"] = df_post["forecast_control"] / t0_value
    df_post["actual_norm"] = df_post["Y"] / t0_value
    df_post["pi_lower_norm"] = df_post["pi_lower"] / t0_value
    df_post["pi_upper_norm"] = df_post["pi_upper"] / t0_value

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_pre["rel_month"], df_pre["Y_norm"], marker="o", label="Pre Actual")
    ax.plot(df_pre["rel_month"], df_pre["Yhat_norm"], linestyle="--", marker="o", label="Pre Trend")
    ax.plot(df_post["rel_month"], df_post["forecast_norm"], linestyle="--", marker="o", label="Forecast Control")
    ax.plot(df_post["rel_month"], df_post["actual_norm"], marker="o", label="Post Actual")
    ax.fill_between(
        df_post["rel_month"],
        df_post["pi_lower_norm"],
        df_post["pi_upper_norm"],
        alpha=0.2,
        label="95% Prediction Interval",
    )
    ax.axvline(x=0, linestyle=":")
    ax.set_title("CIA Trend Normalized to T0 = 1")
    ax.set_xlabel("Months Relative to Treatment (T0)")
    ax.set_ylabel("Normalized Revenue (T0 = 1)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close()

with col_right:
    st.subheader("Post Forecast & Lift")
    display_post = df_post[["rel_month", "Y", "forecast_control", "lift", "pi_lower", "pi_upper"]].copy()
    display_post = display_post.rename(columns={
        "rel_month": "Month",
        "Y": "Actual",
        "forecast_control": "Forecast",
        "lift": "Lift",
        "pi_lower": "PI Lower",
        "pi_upper": "PI Upper",
    })
    st.dataframe(display_post.round(2), use_container_width=True, hide_index=True)

st.divider()

# OLS summary expander
with st.expander("📈 OLS Regression Summary"):
    st.subheader("Coefficients")
    st.write(f"Intercept (a): {a:.3f} | Slope (b): {b:.3f}")
    st.subheader("Pre-fit Statistics")
    st.write(f"SSE: {SSE:.3f} | Residual df: {df_resid} | Residual Std Error: {s:.3f}")
    st.subheader("Full Summary")
    st.text(str(ols_model.summary()))

# =========================================================
# SAMPLE CSV FORMAT (download)
# =========================================================

sample_csv = """
month,revenue,customer_size,region
-12,95,Small,North
-12,120,Medium,North
-12,150,Large,North
-11,98,Small,North
-11,122,Medium,North
-11,153,Large,North
""".strip()

st.sidebar.download_button(
    "Download sample CSV template",
    data=sample_csv,
    file_name="cia_sample_data.csv",
    mime="text/csv",
)
