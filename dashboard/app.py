# ============================================================
# dashboard/app.py
# ============================================================

import sys
import html
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import pickle

from src.utils import (
    load_clean_data, load_rfm, summary_metrics,
    get_monthly_revenue, get_top_products, get_top_countries,
    check_required_files
)
from src.auth import (
    init_files, load_users, load_pending,
    approve_user, reject_user, get_pending_requests, delete_user
)
from src.data_preprocessing import preprocess, COLUMN_ALIASES
from src.clustering import run_clustering
from src.forecasting import (run_forecasting, forecast_next_months,
                             BACKTEST_METHODS, MIN_MONTHS_FOR_BACKTEST)



REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country"
]

MIN_USABLE_ROWS = 100
MIN_MONTHS_FOR_FORECAST = MIN_MONTHS_FOR_BACKTEST

def validate_data(df):
    """Check an uploaded sales file before it replaces the current data.

    Returns (ok, errors, warnings). Errors block the upload; warnings don't.
    """
    errors, warnings_ = [], []

    if df is None or df.empty:
        return False, ["The file has no rows."], warnings_

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        return False, [f"Missing columns: {', '.join(missing)}"], warnings_

    qty   = pd.to_numeric(df["Quantity"], errors="coerce")
    price = pd.to_numeric(df["UnitPrice"], errors="coerce")
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    for name, series in [("Quantity", qty), ("UnitPrice", price), ("InvoiceDate", dates)]:
        bad = series.isna().mean()
        if bad > 0.05:
            errors.append(f"{name}: {bad:.0%} of values can't be read as {'dates' if name == 'InvoiceDate' else 'numbers'}.")

    if df["CustomerID"].isna().all():
        errors.append("CustomerID is empty in every row.")

    if errors:
        return False, errors, warnings_

    usable = (
        df["CustomerID"].notna()
        & ~df["InvoiceNo"].astype(str).str.startswith("C")
        & (qty > 0) & (price > 0) & dates.notna()
    )
    n_usable = int(usable.sum())
    if n_usable < MIN_USABLE_ROWS:
        return False, [f"Only {n_usable} usable rows after removing cancellations, "
                       f"missing customers and zero/negative values (need {MIN_USABLE_ROWS})."], warnings_

    dropped = len(df) - n_usable
    if dropped:
        warnings_.append(f"{dropped:,} of {len(df):,} rows will be dropped during cleaning "
                         "(cancellations, missing CustomerID, zero/negative quantity or price).")

    n_months = dates[usable].dt.to_period("M").nunique()
    if n_months < MIN_MONTHS_FOR_FORECAST:
        warnings_.append(f"The data covers {n_months} months. Forecast retraining needs at least "
                         f"{MIN_MONTHS_FOR_FORECAST}, so only preprocessing and clustering will work.")

    return True, errors, warnings_


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .stMetric > label { color: #1f77b4; font-size: 14px; font-weight: bold; }
    .pending-card {
        background: #fff3cd;
        padding: 1rem 1.2rem;
        border-left: 5px solid #ffc107;
        border-radius: 8px;
        margin: 0.6rem 0;
    }
    .user-card {
        background: #f8f9fa;
        padding: 0.8rem 1.2rem;
        border-left: 5px solid #0d6efd;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .admin-badge {
        background: #dc3545;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
    .employee-badge {
        background: #0d6efd;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# AUTH INIT
# ============================================================
init_files()

if "user" not in st.session_state:
    st.session_state.user = None
    st.session_state.role = None

# ============================================================
# LOGIN PAGE
# ============================================================
def show_login():
    st.title("Smart Retail Analytics")
    st.markdown("Company Internal Portal")
    st.markdown("---")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("Sign In")
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")
        st.markdown("")

        if st.button(" Login", type="primary", use_container_width=True):
            if not username or not password:
                st.warning("Please enter both username and password.")
            else:
                from src.auth import login as auth_login
                success, result = auth_login(username, password)

                if success:
                    st.session_state.user = username
                    st.session_state.role = result
                    st.success(f" Welcome, {username.title()}!")
                    st.rerun()
                elif isinstance(result, str) and result.startswith("locked:"):
                    seconds = result.split(":")[1]
                    st.error(f" Account locked. Too many failed attempts. Try again in {seconds} seconds.")
                else:
                    st.error(" Invalid credentials. Contact your administrator.")

        st.markdown("---")
        st.markdown("**Just looking around?**")
        if st.button("View demo (read-only)", use_container_width=True):
            st.session_state.user = "demo"
            st.session_state.role = "employee"
            st.rerun()
        st.caption("Explore every dashboard without an account. Uploads and admin tools stay locked.")

        st.markdown("---")
        st.caption("Don't have an account? Contact your company admin.")

        with st.expander("Request Access"):
            new_user = st.text_input("New Username", key="req_user")
            new_pass = st.text_input("New Password", type="password", key="req_pass")
            if st.button("Submit Request", key="submit_req"):
                if new_user and new_pass:
                    from src.auth import signup_request
                    result = signup_request(new_user, new_pass)
                    st.info(f"{result}")
                else:
                    st.warning("Please fill in both fields.")

if st.session_state.user is None:
    show_login()
    st.stop()

# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_all_data():
    try:
        df  = load_clean_data()
        rfm = load_rfm()
        return df, rfm, True
    except Exception:
        return None, None, False

@st.cache_data(show_spinner="Building forecast...")
def cached_forecast(method, months_ahead):
    """Forecast with the same method the backtest evaluated."""
    return forecast_next_months(get_monthly_revenue(load_clean_data()), method, months_ahead)

@st.cache_resource
def load_models():
    models = {}
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    paths = {
        "lr"  : os.path.join(base, "models/linear_regression.pkl"),
        "rf"  : os.path.join(base, "models/random_forest.pkl"),
        "xgb" : os.path.join(base, "models/xgboost.pkl"),
        "prophet": os.path.join(base, "models/prophet.pkl"),
    }
    for key, path in paths.items():
        if os.path.exists(path):
            try:
                models[key] = joblib.load(path)
            except Exception:
                pass
    feat_path = os.path.join(base, "models/rf_features.pkl")
    if os.path.exists(feat_path):
        try:
            with open(feat_path, "rb") as f:
                models["feature_cols"] = pickle.load(f)
        except Exception:
            pass
    return models

df, rfm, data_loaded = load_all_data()
models = load_models()

if data_loaded:
    metrics = summary_metrics(df)
    monthly = get_monthly_revenue(df)
else:
    metrics = {}
    monthly = None

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("Smart Retail Analytics")
st.sidebar.markdown(f"Hello {st.session_state.user.title()}")

if st.session_state.role == "admin":
    st.sidebar.markdown('<span class="admin-badge">ADMIN</span>', unsafe_allow_html=True)
elif st.session_state.user == "demo":
    st.sidebar.markdown('<span class="employee-badge">DEMO · READ-ONLY</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="employee-badge">EMPLOYEE</span>', unsafe_allow_html=True)

st.sidebar.markdown("---")

if st.session_state.role == "admin":
    pages = [
        "Overview",
        "Sales Trends",
        "Product Analysis",
        "Demand Forecast",
        "Customer Segments",
        "Upload Data",
        "Admin Panel"
    ]
else:
    pages = [
        "Overview",
        "Sales Trends",
        "Product Analysis",
        "Demand Forecast",
        "Customer Segments"
    ]

page = st.sidebar.radio("Navigation", pages)

st.sidebar.markdown("---")
if data_loaded:
    st.sidebar.caption(f"Data: {metrics.get('Date From','N/A')} → {metrics.get('Date To','N/A')}")
status = "Online" if data_loaded else "Offline"
st.sidebar.caption(f"Status: {status}")

if st.sidebar.button("Logout", use_container_width=True):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# ============================================================
# PIPELINE ACTIONS
# ============================================================
def retrain_forecasts():
    """Retrain every forecasting model on the current processed data."""
    try:
        n_months = load_clean_data()["MonthYear"].nunique()
    except Exception:
        st.error("No processed data found. Run preprocessing first.")
        return
    if n_months < MIN_MONTHS_FOR_FORECAST:
        st.error(f"The processed data covers {n_months} months. Forecast retraining needs at least "
                 f"{MIN_MONTHS_FOR_FORECAST}, so the current models were kept.")
        return
    try:
        with st.spinner("Retraining forecasting models (this can take a minute)..."):
            run_forecasting()
    except Exception as e:
        st.error(f"Retraining failed: {e}. Forecasting needs at least "
                 f"{MIN_MONTHS_FOR_FORECAST} months of processed data.")
        return
    st.cache_resource.clear()
    st.cache_data.clear()
    st.success("Forecasting models retrained.")

# ============================================================
# ADMIN GUARD
# ============================================================
def admin_only():
    if st.session_state.role != "admin":
        st.error("Admin access required.")
        st.stop()

# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================
if page == "Overview":
    st.title("Executive Dashboard")
    st.markdown("AI-Based Smart Retail Analytics and Demand Forecasting System")
    st.markdown("---")

    if not data_loaded:
        st.warning("No data available. Admin must upload and run the pipeline first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Revenue",    f"£{metrics['Total Revenue']:,.2f}")
        c2.metric("Total Orders",     f"{metrics['Total Orders']:,}")
        c3.metric("Unique Customers", f"{metrics['Unique Customers']:,}")
        c4.metric("Unique Products",  f"{metrics['Unique Products']:,}")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Monthly Revenue Trend")
            fig = px.line(
                monthly, x="MonthYear", y="Revenue",
                markers=True,
                labels={"MonthYear": "Month", "Revenue": "Revenue (£)"}
            )
            fig.update_traces(hovertemplate="<b>Month:</b> %{x}<br><b>Revenue:</b> £%{y:,.2f}<extra></extra>")
            fig.update_layout(height=420, template="plotly_white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Top 10 Products by Revenue")
            top = get_top_products(df, 10)
            fig = px.bar(
                top.sort_values("Revenue"),
                x="Revenue", y="Product", orientation="h",
                labels={"Revenue": "Revenue (£)", "Product": ""}
            )
            fig.update_traces(hovertemplate="<b>%{y}</b><br>Revenue: £%{x:,.2f}<extra></extra>")
            fig.update_layout(height=420, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Revenue by Country")
            countries = get_top_countries(df, 8)
            fig = px.pie(
                countries, values="Revenue", names="Country",
                hole=0.4
            )
            fig.update_traces(hovertemplate="<b>%{label}</b><br>Revenue: £%{value:,.2f}<br>%{percent}<extra></extra>")
            fig.update_layout(height=350, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Orders by Day of Week")
            days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            dow = df.groupby("DayOfWeek")["InvoiceNo"].nunique().reset_index()
            dow.columns = ["DayOfWeek", "Orders"]
            dow["Day"] = dow["DayOfWeek"].apply(lambda x: days[x])
            fig = px.bar(
                dow, x="Day", y="Orders",
                labels={"Day": "Day of Week", "Orders": "Number of Orders"}
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>Orders: %{y}<extra></extra>")
            fig.update_layout(height=350, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with col3:
            st.subheader("Hourly Sales Distribution")
            hourly = df.groupby("Hour")["TotalPrice"].sum().reset_index()
            hourly.columns = ["Hour", "Revenue"]
            fig = px.area(
                hourly, x="Hour", y="Revenue",
                labels={"Hour": "Hour of Day", "Revenue": "Revenue (£)"}
            )
            fig.update_traces(hovertemplate="<b>Hour %{x}:00</b><br>Revenue: £%{y:,.2f}<extra></extra>")
            fig.update_layout(height=350, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 2 — SALES TRENDS
# ============================================================
elif page == "Sales Trends":
    st.title("Sales Trends Analysis")
    st.markdown("---")

    if not data_loaded:
        st.warning("No data available.")
    else:
        years = sorted(df["Year"].unique())
        selected_year = st.selectbox("Filter by Year", ["All"] + [str(y) for y in years])
        filtered = df if selected_year == "All" else df[df["Year"] == int(selected_year)]
        monthly_f = get_monthly_revenue(filtered)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Monthly Revenue")
            fig = px.line(
                monthly_f, x="MonthYear", y="Revenue",
                markers=True,
                labels={"MonthYear": "Month", "Revenue": "Revenue (£)"}
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>Revenue: £%{y:,.2f}<extra></extra>")
            fig.update_layout(height=400, template="plotly_white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Orders by Day of Week")
            days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            dow = filtered.groupby("DayOfWeek")["InvoiceNo"].nunique().reset_index()
            dow.columns = ["DayOfWeek", "Orders"]
            dow["Day"] = dow["DayOfWeek"].apply(lambda x: days[x])
            fig = px.bar(
                dow, x="Day", y="Orders",
                labels={"Day": "Day", "Orders": "Orders"}
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>Orders: %{y}<extra></extra>")
            fig.update_layout(height=400, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Monthly Revenue Growth (%)")
        monthly_g = monthly_f.copy()
        monthly_g["Growth"] = monthly_g["Revenue"].pct_change() * 100
        monthly_g = monthly_g.dropna()
        fig = px.bar(
            monthly_g, x="MonthYear", y="Growth",
            labels={"MonthYear": "Month", "Growth": "Growth (%)"},
            color="Growth",
            color_continuous_scale=["red", "lightgray", "green"],
            color_continuous_midpoint=0
        )
        fig.update_traces(hovertemplate="<b>%{x}</b><br>Growth: %{y:.2f}%<extra></extra>")
        fig.update_layout(height=380, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Monthly Revenue Data")
        st.dataframe(
            monthly_f[["MonthYear", "Revenue"]].rename(
                columns={"MonthYear": "Month", "Revenue": "Revenue (£)"}
            ).reset_index(drop=True),
            use_container_width=True
        )

# ============================================================
# PAGE 3 — PRODUCT ANALYSIS
# ============================================================
elif page == "Product Analysis":
    st.title("Product Performance Analysis")
    st.markdown("---")

    if not data_loaded:
        st.warning("No data available.")
    else:
        n = st.slider("Number of top products", 5, 20, 10)
        top      = get_top_products(df, n)
        countries = get_top_countries(df, 10)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader(f"Top {n} Products by Revenue")
            fig = px.bar(
                top.sort_values("Revenue"),
                x="Revenue", y="Product", orientation="h",
                labels={"Revenue": "Revenue (£)", "Product": ""}
            )
            fig.update_traces(hovertemplate="<b>%{y}</b><br>Revenue: £%{x:,.2f}<extra></extra>")
            fig.update_layout(height=500, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Top 10 Countries by Revenue")
            fig = px.bar(
                countries.sort_values("Revenue"),
                x="Revenue", y="Country", orientation="h",
                labels={"Revenue": "Revenue (£)", "Country": ""}
            )
            fig.update_traces(hovertemplate="<b>%{y}</b><br>Revenue: £%{x:,.2f}<extra></extra>")
            fig.update_layout(height=500, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Product Revenue Table")
        st.dataframe(top.reset_index(drop=True), use_container_width=True)

# ============================================================
# PAGE 4 — DEMAND FORECAST
# ============================================================
elif page == "Demand Forecast":
    st.title("Demand Forecasting")
    st.markdown("---")

    if not data_loaded:
        st.warning("No data available.")
    elif len(monthly) < 6:
        st.warning("Not enough data for forecasting (need at least 6 months).")
    else:
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        bt_file = os.path.join(base, "models/backtest_results.csv")
        if os.path.exists(bt_file):
            bt = pd.read_csv(bt_file)
            preds = pd.read_csv(os.path.join(base, "models/backtest_predictions.csv"),
                                index_col=0, parse_dates=True)
            nxt = pd.read_csv(os.path.join(base, "models/next_forecast.csv"), parse_dates=["Month"])
            best = bt["Method"].iloc[0]
            naive_err = bt.set_index("Method")["MAPE"].get("Naive (same as last month)")

            st.subheader("Which forecast can you trust?")
            st.caption(f"Each of the last {len(preds)} months was forecast using only the months before it, "
                       "then compared with what actually happened.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Most accurate method", best)
            c2.metric("Its average error", f"{bt['MAPE'].iloc[0]:.1%}")
            if naive_err is not None:
                c3.metric("'Same as last month' error", f"{naive_err:.1%}")

            table = pd.DataFrame({
                "Method": bt["Method"],
                "Average error": bt["MAPE"].map("{:.1%}".format),
                "Average miss (£)": bt["MAE"].map("{:,.0f}".format),
                "R²": bt["R2"].round(2),
            })
            st.dataframe(table, hide_index=True, use_container_width=True)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=preds.index, y=preds["Actual"], mode="lines+markers",
                                     name="Actual", line=dict(color="royalblue", width=3)))
            fig.add_trace(go.Scatter(x=preds.index, y=preds[best], mode="lines+markers",
                                     name=best, line=dict(color="orange", dash="dash")))
            fig.add_trace(go.Scatter(x=nxt["Month"], y=nxt["Forecast"], mode="lines+markers",
                                     name="Next months (forecast)", line=dict(color="green", dash="dot")))
            fig.update_traces(hovertemplate="%{x|%b %Y}: £%{y:,.0f}")
            fig.update_layout(height=400, template="plotly_white", yaxis_title="Revenue (£)")
            st.plotly_chart(fig, use_container_width=True)
            st.info("With two years of monthly data, the complex models don't beat the simple seasonal "
                    "method: this business repeats its yearly pattern closely, and there are too few "
                    "months for the models to learn more than that.")
            st.markdown("---")
            st.subheader("Explore individual models")

        methods = list(bt["Method"]) if os.path.exists(bt_file) else BACKTEST_METHODS

        col1, col2 = st.columns([2, 1])
        with col1:
            method = st.selectbox("Select forecasting method", methods,
                                  help="Sorted from most to least accurate in the backtest.")
        with col2:
            months_ahead = st.slider("Months to forecast", 1, 12, 3)

        try:
            future = cached_forecast(method, months_ahead)
        except Exception as e:
            st.error(f"{method} could not produce a forecast: {e}")
            future = None

        if future is not None:
            if os.path.exists(bt_file):
                err = bt.set_index("Method")["MAPE"].get(method)
                rank = methods.index(method) + 1
                c1, c2 = st.columns(2)
                c1.metric("Average error in backtest", f"{err:.1%}" if pd.notna(err) else "n/a")
                c2.metric("Rank", f"{rank} of {len(methods)}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly["MonthYear"], y=monthly["Revenue"], mode="lines+markers",
                                     name="Actual", line=dict(color="royalblue", width=3)))
            if os.path.exists(bt_file) and method in preds:
                fig.add_trace(go.Scatter(x=preds.index, y=preds[method], mode="markers",
                                         name="Tested forecasts (one month ahead)",
                                         marker=dict(color="orange", size=10, symbol="diamond")))
            joined_x = [monthly["MonthYear"].iloc[-1]] + list(future["Month"])
            joined_y = [monthly["Revenue"].iloc[-1]] + list(future["Forecast"])
            fig.add_trace(go.Scatter(x=joined_x, y=joined_y, mode="lines+markers",
                                     name="Forecast", line=dict(color="green", dash="dash")))
            fig.update_traces(hovertemplate="%{x|%b %Y}: £%{y:,.0f}")
            fig.update_layout(height=450, template="plotly_white", yaxis_title="Revenue (£)")
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(pd.DataFrame({
                "Month": future["Month"].dt.strftime("%b %Y"),
                "Forecast revenue (£)": future["Forecast"].map("{:,.0f}".format),
            }), hide_index=True, use_container_width=True)
            if months_ahead > 1:
                st.caption("Forecasts beyond the first month build on earlier forecasts, "
                           "so they get less reliable the further ahead they go.")


elif page == "Customer Segments":
    st.title("Customer Segmentation (RFM Analysis)")
    st.markdown("---")

    if not data_loaded or rfm is None or rfm.empty:
        st.warning("RFM data not available. Run `python src/clustering.py` first.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Customers",  f"{len(rfm):,}")
        c2.metric("Avg Order Freq",   f"{rfm['Frequency'].mean():.1f} orders")
        c3.metric("Avg Revenue",      f"£{rfm['Monetary'].mean():,.2f}")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Customer Segments — RFM Scatter")
            fig = px.scatter(
                rfm.sample(min(1500, len(rfm)), random_state=42),
                x="Recency", y="Monetary",
                size="Frequency", color="Segment",
                hover_data=["CustomerID", "Frequency"],
                labels={"Recency": "Recency (days)", "Monetary": "Revenue (£)"},
                opacity=0.7
            )
            fig.update_layout(height=460, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Segment Distribution")
            seg_counts = rfm["Segment"].value_counts().reset_index()
            seg_counts.columns = ["Segment", "Customers"]
            fig = px.bar(
                seg_counts, x="Segment", y="Customers",
                labels={"Customers": "Number of Customers"},
                color="Segment"
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>Customers: %{y}<extra></extra>")
            fig.update_layout(height=460, template="plotly_white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("RFM Segment Summary")
        summary = rfm.groupby("Segment").agg(
            Customers     = ("CustomerID", "count"),
            Avg_Recency   = ("Recency",    "mean"),
            Avg_Frequency = ("Frequency",  "mean"),
            Avg_Revenue   = ("Monetary",   "mean")
        ).round(2).reset_index()
        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.subheader("Top 10 Most Valuable Customers")
        top_customers = rfm.nlargest(10, "Monetary")[
            ["CustomerID", "Segment", "Recency", "Frequency", "Monetary"]
        ].copy()
        top_customers["Monetary"] = top_customers["Monetary"].round(2)
        top_customers.columns = ["Customer ID", "Segment", "Recency (days)", "Orders", "Total Spend (£)"]
        st.dataframe(top_customers.reset_index(drop=True), use_container_width=True, hide_index=True)

# ============================================================
# PAGE 6 — UPLOAD DATA (ADMIN ONLY)
# ============================================================
elif page == "Upload Data":
    admin_only()

    st.title("Upload New Data")
    st.markdown("---")
    st.info("Admin only. Upload a new retail dataset to update the dashboard.")

    file = st.file_uploader("Choose Excel or CSV file", type=["csv", "xlsx"])

    if file:
        try:
            if file.name.endswith(".csv"):
                df_new = pd.read_csv(file)
            else:
                df_new = pd.read_excel(file)
            # Online Retail II files use slightly different column names
            df_new = df_new.rename(columns=COLUMN_ALIASES)

            st.success(f"File read successfully — {df_new.shape[0]:,} rows, {df_new.shape[1]} columns")
            st.dataframe(df_new.head(5), use_container_width=True)

            ok, errors, warns = validate_data(df_new)
            for msg in warns:
                st.warning(msg)
            if not ok:
                for msg in errors:
                    st.error(msg)
                st.info(f"Expected columns: {', '.join(REQUIRED_COLUMNS)}. Your current data was not changed.")
                st.stop()

            os.makedirs("data/raw", exist_ok=True)
            df_new.to_csv("data/raw/retail_sales.csv.gz", index=False)
            st.success("Validation passed. Saved to `data/raw/retail_sales.csv.gz`")

            st.markdown("---")
            st.subheader("Run Pipeline")
            st.caption("Run these in order: preprocessing, then clustering, then forecast retraining.")
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("1. Run Preprocessing", type="primary", use_container_width=True):
                    with st.spinner("Running preprocessing..."):
                        preprocess()
                    st.success("Preprocessing complete!")
                    st.cache_data.clear()
            with col2:
                if st.button("2. Run Clustering", use_container_width=True):
                    with st.spinner("Running clustering..."):
                        run_clustering()
                    st.success("Clustering complete!")
                    st.cache_data.clear()
            with col3:
                if st.button("3. Retrain Forecasts", use_container_width=True):
                    retrain_forecasts()

        except Exception as e:
            st.error(f"Upload failed: {e}")

# ============================================================
# PAGE 7 — ADMIN PANEL (ADMIN ONLY)
# ============================================================
elif page == "Admin Panel":
    admin_only()

    st.title("Admin Control Panel")
    st.markdown("---")
    st.success(f"Logged in as {st.session_state.user} — Full Admin Access")

    st.subheader("Pipeline Controls")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Re-run Preprocessing", use_container_width=True):
            with st.spinner("Running..."):
                preprocess()
            st.success("Done!")
            st.cache_data.clear()
    with col2:
        if st.button("Re-run Clustering", use_container_width=True):
            with st.spinner("Running..."):
                run_clustering()
            st.success("Done!")
            st.cache_data.clear()
    with col3:
        if st.button("Retrain Forecasts", use_container_width=True):
            retrain_forecasts()

    if st.button("Check File Status"):
        check_required_files()

    st.markdown("---")

    st.subheader("User Management")

    pending_requests = get_pending_requests()

    if pending_requests:
        st.markdown(f"Pending Requests ({len(pending_requests)})")
        for req in pending_requests:
            st.markdown(f"""
            <div class="pending-card">
                <strong>{html.escape(req['username'])}</strong> — wants to join as <em>{html.escape(req.get('role','employee'))}</em>
            </div>
            """, unsafe_allow_html=True)
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                assigned_role = st.selectbox(
                    "Assign role",
                    ["employee", "admin"],
                    key=f"role_sel_{req['username']}",
                    label_visibility="collapsed"
                )
            with col2:
                if st.button("Approve", key=f"approve_{req['username']}", use_container_width=True):
                    approve_user(req["username"], assigned_role)
                    st.success(f"{req['username']} approved as {assigned_role}!")
                    st.rerun()
            with col3:
                if st.button("Reject", key=f"reject_{req['username']}", use_container_width=True):
                    reject_user(req["username"])
                    st.warning(f"{req['username']} rejected.")
                    st.rerun()
    else:
        st.info("No pending access requests.")

    st.markdown("---")

    st.markdown("Existing Users")
    users = load_users()

    if not users:
        st.warning("No users found.")
    else:
        for username, data in users.items():
            role_badge = "admin" if data["role"] == "admin" else "employee"
            col1, col2, col3 = st.columns([3, 2, 2])
            with col1:
                st.markdown(f"""
                <div class="user-card">
                    <strong>{html.escape(username)}</strong><br>
                    <small>{role_badge}</small>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown("")
                st.markdown("")
                st.caption(f"Role: {data['role'].upper()}")
            with col3:
                st.markdown("")
                st.markdown("")
                if username == st.session_state.user:
                    st.caption("(You — cannot delete)")
                else:
                    if st.button(f"Remove {username}", key=f"del_{username}", use_container_width=True):
                        delete_user(username)
                        st.error(f"{username} has been removed.")
                        st.rerun()
