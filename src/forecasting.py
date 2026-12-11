# src/forecasting.py
# Revenue forecasting: Linear/Ridge/Lasso, Random Forest, Gradient Boosting,
# XGBoost, Prophet and ARIMA, trained on monthly revenue.

import os
import pickle
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from prophet import Prophet
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

def load_clean_data():
    """Load the preprocessed dataset."""
    df = pd.read_csv("data/processed/retail_clean.csv.gz", parse_dates=["InvoiceDate"])
    print(f"Loaded clean data: {df.shape[0]} rows")
    return df

def prepare_monthly_data(df):
    """Prepare monthly aggregated data for forecasting."""
    print("\nPreparing monthly data...")
    df["MonthYear"] = pd.to_datetime(df["InvoiceDate"]).dt.to_period("M")
    # Drop the last month if the data stops before it ends (a partial month
    # looks like a revenue crash and distorts both training and testing).
    last_day = pd.to_datetime(df["InvoiceDate"]).max()
    if last_day.day < last_day.days_in_month:
        df = df[df["MonthYear"] < last_day.to_period("M")]
    monthly = df.groupby("MonthYear")["TotalPrice"].sum().reset_index()
    monthly.columns = ["MonthYear", "Revenue"]
    monthly["MonthYear"] = monthly["MonthYear"].dt.to_timestamp()
    monthly = monthly.sort_values("MonthYear").reset_index(drop=True)
    monthly["MonthIndex"] = range(len(monthly))
    return monthly

def create_time_features(monthly):
    """Create time-based features for ML models."""
    df = monthly.copy()
    df["Month"] = df["MonthYear"].dt.month
    df["Quarter"] = df["MonthYear"].dt.quarter
    df["Year"] = df["MonthYear"].dt.year
    df["RevLag1"] = df["Revenue"].shift(1)
    df["RevLag2"] = df["Revenue"].shift(2)
    df["RevLag3"] = df["Revenue"].shift(3)
    df["RollingMean3"] = df["Revenue"].rolling(3).mean()
    df["MonthSin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["MonthCos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df = df.dropna().reset_index(drop=True)
    return df


# ============================================
# LINEAR, TREE AND ARIMA MODELS
# ============================================
def train_linear_regression_models(monthly):
    """Train Linear Regression, Ridge, and Lasso models."""
    print("\n" + "="*50)
    print("TRAINING LINEAR REGRESSION MODELS")
    print("="*50)
    
    # Prepare features
    X = monthly[["MonthIndex"]]
    y = monthly["Revenue"]
    
    # Split data (maintain time order)
    train_size = int(len(monthly) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    models = {}
    results = {}
    
    # 1. Simple Linear Regression
    print("\n1. Simple Linear Regression")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    
    results["LinearRegression"] = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred)
    }
    models["linear_regression"] = lr
    print(f"   R² Score: {results['LinearRegression']['r2']:.4f}")
    
    # 2. Polynomial Regression (degree 2)
    print("\n2. Polynomial Regression (degree 2)")
    poly = PolynomialFeatures(degree=2)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    lr_poly = LinearRegression()
    lr_poly.fit(X_train_poly, y_train)
    y_pred = lr_poly.predict(X_test_poly)
    
    results["PolynomialRegression"] = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred)
    }
    models["polynomial_regression"] = {"model": lr_poly, "poly": poly}
    print(f"   R² Score: {results['PolynomialRegression']['r2']:.4f}")
    
    # 3. Ridge Regression (L2 regularization)
    print("\n3. Ridge Regression (with cross-validation)")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_test)
    
    results["Ridge"] = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred)
    }
    models["ridge"] = ridge
    print(f"   R² Score: {results['Ridge']['r2']:.4f}")
    
    # 4. Lasso Regression (L1 regularization)
    print("\n4. Lasso Regression")
    lasso = Lasso(alpha=1.0)
    lasso.fit(X_train, y_train)
    y_pred = lasso.predict(X_test)
    
    results["Lasso"] = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred)
    }
    models["lasso"] = lasso
    print(f"   R² Score: {results['Lasso']['r2']:.4f}")
    
    # Select best model
    best_model_name = max(results, key=lambda x: results[x]["r2"])
    print(f"\nBest Linear Model: {best_model_name} (R²={results[best_model_name]['r2']:.4f})")
    
    return models, results, best_model_name

def train_random_forest_models(feature_df):
    """Train optimized Random Forest and Gradient Boosting models."""
    print("\n" + "="*50)
    print("TRAINING RANDOM FOREST MODELS")
    print("="*50)
    
    # Define features
    feature_cols = ["MonthIndex", "Month", "Quarter", "RevLag1", "RevLag2", 
                    "RevLag3", "RollingMean3", "MonthSin", "MonthCos"]
    
    X = feature_df[feature_cols]
    y = feature_df["Revenue"]
    
    # Time-based split
    train_size = int(len(feature_df) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    models = {}
    results = {}
    
    # 1. Random Forest with Hyperparameter Tuning
    print("\n1. Random Forest (with GridSearchCV)")
    
    rf_params = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=3)
    
    print("   Performing grid search...")
    rf_grid = GridSearchCV(
        rf_base, rf_params, 
        cv=tscv, 
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=0
    )
    rf_grid.fit(X_train, y_train)
    
    best_rf = rf_grid.best_estimator_
    y_pred = best_rf.predict(X_test)
    
    results["RandomForest"] = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
        "best_params": rf_grid.best_params_
    }
    models["random_forest"] = best_rf
    print(f"   Best params: {rf_grid.best_params_}")
    print(f"   R² Score: {results['RandomForest']['r2']:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': best_rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n   Feature Importance (Top 5):")
    for _, row in feature_importance.head(5).iterrows():
        print(f"   - {row['feature']}: {row['importance']:.3f}")
    
    # Save feature columns for dashboard use
    models["feature_cols"] = feature_cols
    
    # 2. Gradient Boosting (simplified)
    print("\n2. Gradient Boosting Regressor")
    gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    y_pred = gb.predict(X_test)
    
    results["GradientBoosting"] = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred)
    }
    models["gradient_boosting"] = gb
    print(f"   R² Score: {results['GradientBoosting']['r2']:.4f}")
    
    # Select best model
    best_model_name = max(results, key=lambda x: results[x]["r2"])
    print(f"\nBest Tree Model: {best_model_name} (R²={results[best_model_name]['r2']:.4f})")
    
    return models, results, best_model_name, feature_cols

def train_arima_model(monthly):
    """Train ARIMA model with auto-selection of parameters."""
    print("\n" + "="*50)
    print("TRAINING ARIMA MODEL")
    print("="*50)
    
    series = monthly.set_index("MonthYear")["Revenue"]
    
    # Check stationarity
    print("\n1. Testing stationarity...")
    result = adfuller(series)
    print(f"   ADF Statistic: {result[0]:.4f}")
    print(f"   p-value: {result[1]:.4f}")
    
    if result[1] > 0.05:
        print("   Series is not stationary. Applying differencing...")
        series_diff = series.diff().dropna()
        result_diff = adfuller(series_diff)
        print(f"   After differencing - p-value: {result_diff[1]:.4f}")
        d = 1
    else:
        print("   Series is stationary")
        d = 0
    
    # Try different ARIMA configurations
    print("\n2. Trying different ARIMA configurations...")
    
    configurations = [
        (1, d, 1), (1, d, 2), (2, d, 1), (2, d, 2),
        (1, d, 0), (0, d, 1)
    ]
    
    best_aic = float('inf')
    best_model = None
    best_order = None
    
    for order in configurations:
        try:
            model = ARIMA(series, order=order)
            fitted = model.fit()
            if fitted.aic < best_aic:
                best_aic = fitted.aic
                best_model = fitted
                best_order = order
                print(f"   Order {order}: AIC={fitted.aic:.1f}")
        except:
            continue
    
    print(f"\nBest ARIMA Order: {best_order} (AIC={best_aic:.1f})")
    
    # Evaluate on test set
    train_size = int(len(series) * 0.8)
    train, test = series[:train_size], series[train_size:]
    
    model_test = ARIMA(train, order=best_order)
    fitted_test = model_test.fit()
    forecast = fitted_test.forecast(steps=len(test))
    
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    r2 = r2_score(test, forecast)
    
    print(f"\nTest Set Performance:")
    print(f"   MAE: £{mae:,.2f}")
    print(f"   RMSE: £{rmse:,.2f}")
    print(f"   R²: {r2:.4f}")
    
    return best_model, best_order, {"mae": mae, "rmse": rmse, "r2": r2}

# ============================================
# MODEL SAVING
# ============================================

def save_models(models, results, feature_cols=None):
    """Save all trained models with metadata."""
    os.makedirs("models", exist_ok=True)
    
    # Save Linear Regression models
    if "linear_regression" in models:
        joblib.dump(models["linear_regression"], "models/linear_regression.pkl")
        print("Saved: models/linear_regression.pkl")
    
    if "ridge" in models:
        joblib.dump(models["ridge"], "models/ridge_regression.pkl")
    
    if "lasso" in models:
        joblib.dump(models["lasso"], "models/lasso_regression.pkl")
    
    if "polynomial_regression" in models:
        joblib.dump(models["polynomial_regression"], "models/polynomial_regression.pkl")
    
    # Save Random Forest model (with feature names)
    if "random_forest" in models:
        joblib.dump(models["random_forest"], "models/random_forest.pkl")
        print("Saved: models/random_forest.pkl")
        
        # Save feature names separately
        if feature_cols:
            with open("models/rf_features.pkl", "wb") as f:
                pickle.dump(feature_cols, f)
            print("Saved: models/rf_features.pkl")
    
    if "gradient_boosting" in models:
        joblib.dump(models["gradient_boosting"], "models/gradient_boosting.pkl")
    
    # Save model comparison results
    results_df = pd.DataFrame(results).T
    results_df.to_csv("models/model_comparison.csv")
    print("Saved: models/model_comparison.csv")
    
    return results_df

def save_arima_model(model, order):
    """Save ARIMA model and parameters."""
    os.makedirs("models", exist_ok=True)
    
    # Save model parameters
    arima_info = {
        "order": order,
        "params": model.params.to_dict() if hasattr(model, 'params') else {},
        "aic": model.aic if hasattr(model, 'aic') else None,
        "bic": model.bic if hasattr(model, 'bic') else None
    }
    
    with open("models/arima_info.pkl", "wb") as f:
        pickle.dump(arima_info, f)
    
    # Save the fitted model safely
    try:
        joblib.dump(model, "models/arima_model.pkl")
        print("Saved: models/arima_model.pkl")
    except:
        print(" Could not save ARIMA model (using params only)")
    
    print("Saved: models/arima_info.pkl")

# ============================================
# VISUALIZATION
# ============================================

def plot_forecast_comparison(monthly, models, feature_cols=None):
    """Plot actual revenue against each model's fitted values."""
    os.makedirs("reports/figures", exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Actual data
    ax.plot(monthly["MonthYear"], monthly["Revenue"], 
            marker='o', linewidth=3, label='Actual Revenue', 
            color='black', markersize=6, markerfacecolor='white', markeredgewidth=1)
    
    # Linear Regression
    if "linear_regression" in models:
        X = monthly[["MonthIndex"]]
        lr_pred = models["linear_regression"].predict(X)
        ax.plot(monthly["MonthYear"], lr_pred, '--', 
                label='Linear Regression', alpha=0.8, linewidth=2.5, color='blue')
    
    # Random Forest (if available)
    if "random_forest" in models and feature_cols is not None:
        try:
            feature_df = create_time_features(monthly)
            X_rf = feature_df[feature_cols]
            rf_pred = models["random_forest"].predict(X_rf)
            ax.plot(feature_df["MonthYear"], rf_pred, '--', 
                    label='Random Forest', alpha=0.8, linewidth=2.5, color='green')
        except Exception as e:
            print(f"RF plotting skipped: {e}")
    
    ax.set_title('Model Forecast Comparison', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=14)
    ax.set_ylabel('Revenue (£)', fontsize=14)
    ax.legend(fontsize=12, loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("reports/figures/model_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Professional chart saved: reports/figures/model_comparison.png")

# ============================================
# MAIN PIPELINE

# ============================================
# XGBOOST AND PROPHET
# ============================================
def train_xgboost_model(feature_df):
    """Train XGBoost with hyperparameter tuning."""
    print("\n" + "="*50)
    print(" TRAINING XGBOOST MODEL")
    print("="*50)
    
    feature_cols = ["MonthIndex", "Month", "Quarter", "RevLag1", "RevLag2", 
                    "RevLag3", "RollingMean3", "MonthSin", "MonthCos"]
    
    X = feature_df[feature_cols]
    y = feature_df["Revenue"]
    
    train_size = int(len(feature_df) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # XGBoost with GridSearch
    xgb_params = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0]
    }
    
    xgb_base = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=3)
    
    print("   Tuning XGBoost...")
    xgb_grid = GridSearchCV(xgb_base, xgb_params, cv=tscv, 
                           scoring='neg_mean_squared_error', n_jobs=-1)
    xgb_grid.fit(X_train, y_train)
    
    best_xgb = xgb_grid.best_estimator_
    y_pred = best_xgb.predict(X_test)
    
    results = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
        "best_params": xgb_grid.best_params_
    }
    
    print(f"   Best params: {xgb_grid.best_params_}")
    print(f"   R² Score: {results['r2']:.4f}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': best_xgb.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n   Top Features:")
    for _, row in importance.head(5).iterrows():
        print(f"   - {row['feature']}: {row['importance']:.3f}")
    
    return best_xgb, results, feature_cols

# ============================================
# PROPHET
# ============================================
def train_prophet_model(monthly):
    """Train Facebook Prophet model."""
    print("\n" + "="*50)
    print(" TRAINING PROPHET (Meta) MODEL")
    print("="*50)
    
    # Prepare Prophet data
    prophet_df = monthly[['MonthYear', 'Revenue']].rename(columns={
        'MonthYear': 'ds',
        'Revenue': 'y'
    })
    
    # Train/test split
    train_size = int(len(prophet_df) * 0.8)
    train_df = prophet_df[:train_size]
    test_df = prophet_df[train_size:]
    
    # Train Prophet
    prophet_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05
    )
    prophet_model.fit(train_df)
    
    # Forecast test period
    future = prophet_model.make_future_dataframe(periods=len(test_df), freq='MS')
    forecast = prophet_model.predict(future)
    y_pred = forecast['yhat'][-len(test_df):].values
    y_true = test_df['y'].values
    
    results = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred)
    }
    
    print(f"   MAE: £{results['mae']:,.0f}")
    print(f"   RMSE: £{results['rmse']:,.0f}")
    print(f"   R²: {results['r2']:.4f}")
    
    return prophet_model, results

# ============================================
# TRAIN EVERYTHING
# ============================================
def train_all_models(monthly):
    """Train every forecasting model and collect their metrics."""
    print("\n Training ALL forecasting models...")
    
    # 1. Linear models
    lr_models, lr_results, _ = train_linear_regression_models(monthly)
    
    # 2. Tree models + features
    feature_df = create_time_features(monthly)
    rf_models, rf_results, _, feature_cols = train_random_forest_models(feature_df)
    
    # 3. XGBoost
    xgb_model, xgb_results, _ = train_xgboost_model(feature_df)
    
    # 4. Prophet
    prophet_model, prophet_results = train_prophet_model(monthly)
    
    # 5. ARIMA
    arima_model, arima_order, arima_results = train_arima_model(monthly)
    
    # Combine ALL results
    all_results = {
        **lr_results, **rf_results, 
        "XGBoost": xgb_results,
        "Prophet": prophet_results,
        "ARIMA": arima_results
    }
    
    all_models = {**lr_models, **rf_models}
    all_models["xgboost"] = xgb_model
    all_models["prophet"] = prophet_model
    all_models["arima"] = arima_model
    all_models["feature_cols"] = feature_cols
    
    return all_models, all_results, feature_cols

# ============================================
# ============================================
def save_all_models(models, results, feature_cols):
    """Save ALL models."""
    os.makedirs("models", exist_ok=True)
    
    # Existing models
    save_models(models, results, feature_cols)
    
    # XGBoost
    if "xgboost" in models:
        joblib.dump(models["xgboost"], "models/xgboost.pkl")
        print("Saved: models/xgboost.pkl")
    
    # Prophet
    if "prophet" in models:
        joblib.dump(models["prophet"], "models/prophet.pkl")
        print("Saved: models/prophet.pkl")
    
    # Save comparison
    results_df = pd.DataFrame(results).T
    results_df.to_csv("models/model_comparison.csv")
    print("Updated: models/model_comparison.csv")
    
    return results_df


# ============================================
# MAIN PIPELINE
# ============================================
# ============================================
# ROLLING BACKTEST
# ============================================
# Each test month is forecast using only the months before it, the same
# way the forecast would be used in practice. Simple seasonal baselines are
# included, because a model is only useful if it beats them.

BACKTEST_MONTHS = 6
MIN_MONTHS_FOR_BACKTEST = 12 + 3 + BACKTEST_MONTHS  # a year of history + growth window + test months


def _seasonal_features(series):
    """Features for the ML models: last month, same month last year, trend, month of year."""
    f = pd.DataFrame({"y": series})
    f["last_month"] = f["y"].shift(1)
    f["last_year"] = f["y"].shift(12)
    f["trend"] = np.arange(len(f))
    f["month_sin"] = np.sin(2 * np.pi * f.index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * f.index.month / 12)
    return f


def _forecast_one(method, hist, target):
    """Forecast revenue for month `target` using only `hist` (earlier months)."""
    last_year = hist[target - pd.DateOffset(years=1)]

    if method == "Naive (same as last month)":
        return hist.iloc[-1]
    if method == "Same month last year":
        return last_year
    if method == "Same month last year x recent growth":
        recent = hist.iloc[-3:]
        year_before = sum(hist[m - pd.DateOffset(years=1)] for m in recent.index)
        return last_year * recent.sum() / year_before
    if method == "Prophet":
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.fit(pd.DataFrame({"ds": hist.index, "y": hist.values}))
        return model.predict(pd.DataFrame({"ds": [target]}))["yhat"].iloc[0]
    if method == "ARIMA (1,1,1)":
        return ARIMA(hist.values, order=(1, 1, 1)).fit().forecast(1)[0]

    # ML models trained on seasonal features
    feats = _seasonal_features(pd.concat([hist, pd.Series([np.nan], index=[target])]))
    cols = ["last_month", "last_year", "trend", "month_sin", "month_cos"]
    train, row = feats.iloc[:-1].dropna(), feats.iloc[[-1]][cols]
    if method == "Linear Regression":
        model = LinearRegression()
        cols_used = ["last_year", "trend"]
        return model.fit(train[cols_used], train["y"]).predict(row[cols_used])[0]
    if method == "Random Forest":
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)
    elif method == "XGBoost":
        model = xgb.XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.1, random_state=42)
    else:
        raise ValueError(method)
    return model.fit(train[cols], train["y"]).predict(row[cols])[0]


BACKTEST_METHODS = [
    "Naive (same as last month)",
    "Same month last year",
    "Same month last year x recent growth",
    "Linear Regression",
    "Random Forest",
    "XGBoost",
    "Prophet",
    "ARIMA (1,1,1)",
]


def rolling_backtest(monthly, n_test=BACKTEST_MONTHS):
    """One-month-ahead forecasts for the last `n_test` months.

    Returns (results, predictions): error metrics per method, and every forecast.
    """
    series = monthly.set_index("MonthYear")["Revenue"].asfreq("MS")
    if len(series) < MIN_MONTHS_FOR_BACKTEST:
        raise ValueError(f"Backtest needs at least {MIN_MONTHS_FOR_BACKTEST} months, got {len(series)}")

    targets = series.index[-n_test:]
    preds = pd.DataFrame({"Actual": series[targets]})
    for method in BACKTEST_METHODS:
        values = []
        for t in targets:
            try:
                values.append(_forecast_one(method, series[series.index < t], t))
            except Exception as e:
                print(f"   {method} failed for {t:%b %Y}: {e}")
                values.append(np.nan)
        preds[method] = values

    rows = []
    for method in BACKTEST_METHODS:
        ok = preds[method].notna()
        a, p = preds.loc[ok, "Actual"], preds.loc[ok, method]
        rows.append({
            "Method": method,
            "MAPE": np.mean(np.abs((a - p) / a)) if ok.any() else np.nan,
            "MAE": mean_absolute_error(a, p) if ok.any() else np.nan,
            "R2": r2_score(a, p) if ok.sum() > 1 else np.nan,
        })
    results = pd.DataFrame(rows).sort_values("MAPE").reset_index(drop=True)
    return results, preds


def forecast_next_months(monthly, method, n_ahead=3):
    """Forecast the next `n_ahead` months with `method`, feeding forecasts forward."""
    series = monthly.set_index("MonthYear")["Revenue"].asfreq("MS")
    out = []
    for _ in range(n_ahead):
        target = series.index[-1] + pd.DateOffset(months=1)
        value = _forecast_one(method, series, target)
        out.append({"Month": target, "Forecast": value})
        series = pd.concat([series, pd.Series([value], index=[target])])
    return pd.DataFrame(out)


def save_backtest(results, preds, next_forecast):
    """Save backtest outputs for the dashboard and draw the comparison chart."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    results.to_csv("models/backtest_results.csv", index=False)
    preds.to_csv("models/backtest_predictions.csv")
    next_forecast.to_csv("models/next_forecast.csv", index=False)

    best = results["Method"].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(preds.index, preds["Actual"] / 1000, "o-", color="black", linewidth=2, label="Actual")
    others = [m for m in ["Naive (same as last month)"] if m != best]
    for method, style in zip([best] + others, ["s--", "^:"]):
        ax.plot(preds.index, preds[method] / 1000, style, label=method)
    ax.set_title("One-month-ahead forecasts vs actual revenue")
    ax.set_ylabel("Revenue (£ thousands)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("reports/figures/backtest.png", dpi=120)
    plt.close(fig)
    print("Saved: models/backtest_results.csv, models/next_forecast.csv, reports/figures/backtest.png")


def run_forecasting():
    """Run the full forecasting pipeline and save all models."""
    print("\n" + "="*70)
    print(" FORECASTING PIPELINE")
    print("="*70)
    
    df = load_clean_data()
    monthly = prepare_monthly_data(df)
    
    # Train ALL models
    all_models, all_results, feature_cols = train_all_models(monthly)
    
    # Save everything
    print("\nSaving models...")
    results_df = save_all_models(all_models, all_results, feature_cols)
    save_arima_model(all_models["arima"], (1,1,1))  # Default order
    
    # Plot comparison
    plot_forecast_comparison(monthly, all_models, feature_cols)
    
    # FINAL SUMMARY
    print("\n" + "="*70)
    print(" MODEL PERFORMANCE RANKING")
    print("="*70)
    top_models = results_df.sort_values('r2', ascending=False)[['r2', 'rmse', 'mae']]
    print(top_models.round(4))
    
    # Rolling backtest against simple baselines
    print("\n" + "="*70)
    print(f" ROLLING BACKTEST (last {BACKTEST_MONTHS} months, one month ahead)")
    print("="*70)
    results, preds = rolling_backtest(monthly)
    best = results["Method"].iloc[0]
    next_forecast = forecast_next_months(monthly, best)
    save_backtest(results, preds, next_forecast)
    print(results.round(3).to_string(index=False))
    print(f"\nBest method: {best}")
    
    return all_models, all_results

# ============================================

if __name__ == "__main__":
    run_forecasting()
