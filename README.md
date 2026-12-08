# Smart Retail Analytics

A retail analytics dashboard built with Python and Streamlit. It cleans transactional sales data, segments customers with RFM + K-Means, and forecasts monthly revenue with several models, all behind a role-based login.

**Live demo:** https://smart-retail-analytics-qocztyepypvuaxxkmhesal.streamlit.app/

![Monthly sales trend](reports/figures/monthly_sales_trend.png)

## Features

- **Revenue forecasting**: Linear / Ridge / Lasso, Random Forest, Gradient Boosting, XGBoost, Prophet and ARIMA, compared on R², RMSE and MAE
- **Customer segmentation**: RFM (Recency, Frequency, Monetary) scoring clustered with K-Means
- **Sales analysis**: monthly trend, top products, revenue by country, order patterns by weekday, month-over-month growth
- **Role-based access**: admin and employee roles, admin approval for new accounts, bcrypt password hashing, login rate limiting
- **Data upload**: upload a new dataset from the dashboard; it is validated, then the models are retrained

## Results

Model comparison on monthly revenue (hold-out set):

| Model | R² |
|---|---|
| Prophet | 0.79 |
| Random Forest | 0.72 |
| Gradient Boosting | 0.60 |

Prophet and Random Forest handled the seasonality best. Linear models and ARIMA underfit on the short monthly series.

<p>
  <img src="reports/figures/rf_forecast.png" width="49%" />
  <img src="reports/figures/cluster_scatter.png" width="49%" />
</p>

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
│   ├── forecasting.py          # model training and comparison
│   ├── train_models.py         # retraining after a new upload
│   ├── auth.py                 # login, roles, approvals (SQLite + bcrypt)
│   └── utils.py
├── data/
│   ├── raw/                    # source Excel file
│   ├── processed/              # cleaned data + RFM segments
│   └── sample/                 # small sample file for testing uploads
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
