"""
Run the full offline pipeline:

    python main.py

1. Clean the raw Excel data      -> data/processed/retail_clean.csv.gz
2. Exploratory analysis + charts  -> reports/figures/
3. RFM + K-Means segmentation     -> data/processed/rfm_segments.csv, models/
4. Train forecasting models       -> models/

Then start the dashboard with:

    streamlit run dashboard/app.py
"""

from src.analysis import run_analysis
from src.clustering import run_clustering
from src.data_preprocessing import preprocess
from src.forecasting import run_forecasting


def main():
    preprocess()
    run_analysis()
    run_clustering()
    run_forecasting()


if __name__ == "__main__":
    main()
