# Smart Retail Analytics

A retail analytics dashboard built with Python and Streamlit. It cleans transactional sales data, segments customers with RFM + K-Means, and forecasts monthly revenue with several models, all behind a role-based login.

**Live demo:** https://smart-retail-analytics-qocztyepypvuaxxkmhesal.streamlit.app/

![Monthly sales trend](reports/figures/monthly_sales_trend.png)

## Features

- **Revenue forecasting**: Linear / Ridge / Lasso, Random Forest, Gradient Boosting, XGBoost, Prophet and ARIMA, compared against a naive baseline
- **Customer segmentation**: RFM (Recency, Frequency, Monetary) scoring clustered with K-Means
- **Sales analysis**: monthly trend, top products, revenue by country, order patterns by weekday, month-over-month growth
- **Role-based access**: admin and employee roles, admin approval for new accounts, bcrypt password hashing, login rate limiting
- **Data upload**: upload a new dataset from the dashboard; it is checked for missing columns, unreadable values and too few usable rows before it replaces the current data, then preprocessing, clustering and forecast retraining run from buttons

## Results

### Revenue forecasting: a simple seasonal method wins

Each of the last 6 months (June to November) was forecast one month ahead, using only the months before it, the way a forecast is used in practice. Every model is compared against simple baselines, because a model is only useful if it beats them.

| Method | Average error (MAPE) | Average miss |
|---|---|---|
| Same month last year | 4.2% | £34,347 |
| Same month last year x recent growth | 6.6% | £59,445 |
| Linear Regression | 6.7% | £59,631 |
| Naive (same as last month) | 11.8% | £106,705 |
| ARIMA (1,1,1) | 13.3% | £126,791 |
| XGBoost | 14.4% | £123,936 |
| Random Forest | 19.2% | £185,582 |
| Prophet | 92.3% | £690,382 |

"Same month last year" predicts monthly revenue within 4.2% on average, including the September to November holiday ramp-up. None of the machine learning models beat it. This business repeats its yearly pattern closely, and 24 months of history is too little for the models to learn anything beyond that. Prophet in particular is unstable with only two years of data.

![One-month-ahead forecasts vs actual revenue](reports/figures/backtest.png)

The dashboard's Demand Forecast page shows this comparison and uses the best method for the next 3 months.

### Customer segmentation

K-Means on RFM scores separates the 5,878 customers into four segments (silhouette score 0.59).

<p>
  <img src="reports/figures/cluster_scatter.png" width="49%" />
  <img src="reports/figures/segment_distribution.png" width="49%" />
</p>

### Correction to earlier results

An earlier version of this project reported R² = 0.79 for Prophet. That number was wrong: preprocessing gave every sale a random year between 2021 and 2025, which scrambled the monthly series. Dates are now shifted by the same number of years for every row, which keeps the real order of sales. The project also moved from the one-year Online Retail dataset to the two-year Online Retail II, so the models can see a full holiday season before being tested on one.

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): transactions from a UK-based online gift retailer, December 2009 to December 2011 (about 1 million rows). The two yearly sheets overlap for 1 to 9 December 2010; the 22,523 duplicated rows are removed. Dates are shifted forward 14 years so the dashboard shows recent dates.

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Tech stack

Python · Pandas · NumPy · scikit-learn · XGBoost · Prophet · statsmodels · Streamlit · Plotly · Matplotlib · SQLite

## Project structure

```
smart-retail-analytics/
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── src/
│   ├── data_preprocessing.py   # cleaning + feature engineering
│   ├── analysis.py             # EDA and charts
│   ├── clustering.py           # RFM + K-Means
│   ├── forecasting.py          # model training + rolling backtest against baselines
│   ├── train_models.py         # retraining after a new upload
│   ├── auth.py                 # login, roles, approvals (SQLite + bcrypt)
│   └── utils.py
├── data/
│   ├── raw/                    # source sales data (compressed CSV)
│   ├── processed/              # cleaned data + RFM segments
│   └── sample/                 # 5,701-row sample (25 months) for testing uploads
├── models/                     # trained models (.pkl)
├── reports/figures/            # generated charts
├── main.py                     # runs the full pipeline
└── requirements.txt
```

## Run locally

```bash
git clone https://github.com/SanskaarChauhan/smart-retail-analytics.git
cd smart-retail-analytics
pip install -r requirements.txt

# optional: rebuild processed data, charts and models
python main.py

# set the initial admin password, then start the app
export ADMIN_PASSWORD="choose-a-password"     # Windows: set ADMIN_PASSWORD=...
streamlit run dashboard/app.py
```

Log in as `admin` with the password you set. If `ADMIN_PASSWORD` is not set, a random password is generated and printed in the terminal on first run. On Streamlit Cloud, set `ADMIN_PASSWORD` under **App settings → Secrets**.

## Future work

- Move auth and data storage to a hosted database
- Scheduled data ingestion instead of manual upload
- Product recommendations from purchase history
