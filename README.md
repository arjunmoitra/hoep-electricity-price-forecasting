# HOEP Electricity Price Forecasting

This project forecasts Ontario electricity prices and now runs as a live system on Databricks. It started as an offline research project comparing several forecasting models on the old Hourly Ontario Electricity Price market, and was later rebuilt into a system that ingests data, trains and scores models and publishes results on its own, with no manual step after a push to this repository.

## Live dashboard

The current state of the system is here.

https://arjunmoitra.github.io/hoep-electricity-price-forecasting/

The page updates on its own every hour. It shows the current champion model for each forecast horizon when one exists, the latest forecasts, a chart of recent actual prices, and the rolling accuracy of the forecasts once enough of them have settled against real outcomes. If a horizon has no promoted champion yet, the page says so plainly instead of hiding it.

## What the live system does

The pipeline runs on Databricks Free Edition and deploys through GitHub Actions. Every part of it, including the reasoning behind each design choice, is written up in full in PLAN.md.

Ingestion runs hourly. It pulls the latest Ontario electricity market data straight from IESO and writes it into Delta tables, first as raw data and then cleaned into hourly series.

Training runs weekly. It builds features from the cleaned data and trains a set of models for each forecast horizon.

Promotion decides which model is used. A newly trained model only becomes the champion for a horizon if it beats both the current champion and the IESO predispatch benchmark on data it was not trained on. Every promotion decision is logged, including the ones where nothing changes.

Scoring runs hourly, right after ingestion. Once a horizon has a champion, this is what produces that horizon's new forecast.

Monitoring runs daily. It checks the tables for duplicate rows and reports rolling RMSE and MAE for any forecasts old enough to compare against real outcomes. A failed job sends an email.

Publishing runs hourly, on GitHub Actions rather than Databricks. It reads the latest results straight from the Databricks SQL warehouse and writes a small JSON file into this repository, which GitHub Pages serves as the dashboard above.

All of this is defined as code. The Databricks jobs are declared as an Asset Bundle in `databricks.yml` and `resources/`, and a push to `main` redeploys them automatically through GitHub Actions. Nothing about the live jobs is set up by hand in the Databricks workspace.

## Where this came from

The live system grew out of an earlier research project, kept in `notebooks/`, which compared statistical, machine learning and deep learning models, specifically ARIMA, SARIMA, linear regression, random forest, XGBoost, LSTM and GRU, on the Hourly Ontario Electricity Price market using data from January 2023 to April 2025. In that study the GRU model had the lowest error of the models tried, including against IESO's own predispatch forecast, over that specific test window.

That market has since been retired by IESO and replaced with the Ontario Zonal Price, which is what the live system above actually forecasts. The original result describes a different, no longer active market over a fixed historical period. It is not a claim about how the live system performs now. The live system reports its own current accuracy on the dashboard instead, which starts empty and fills in honestly as real forecasts settle against real outcomes.

The original notebooks and their setup instructions are kept further down for anyone who wants to reproduce that original study.

## Repository layout

`src/` holds the live system's code, organized by stage, with ingestion, features, training, promotion, scoring and monitoring each in their own folder.

`resources/` and `databricks.yml` define the Databricks Asset Bundle.

`.github/workflows/` holds the CI pipeline, the CD pipeline that redeploys the Asset Bundle, and the hourly dashboard export job.

`docs/` is the static dashboard served by GitHub Pages.

`tests/` holds unit tests for the pure Python logic in `src/`.

`notebooks/` holds the original offline research described above.

`PLAN.md` is the full build log for the live system. It records the reasoning behind every design choice and what was checked against the live workspace at each stage.

## Running the tests

```bash
pip install pytest pandas numpy
pytest
```

The tests cover the pure Python and pandas logic only, things like feature engineering, inference helpers, promotion rules and accuracy calculations. They do not need a Databricks workspace or Spark to run.

---

## Original offline research

Everything below this point documents the original notebook based study that the live system grew out of.

A forecasting project for the Hourly Ontario Electricity Price, comparing statistical, machine learning and deep learning approaches across forecast horizons of 1, 2 and 3 hours.

### Overview

This part of the project forecasts the retired Hourly Ontario Electricity Price market using data from the Independent Electricity System Operator (IESO). The final models are benchmarked against IESO's own official predispatch forecasts. The GRU deep learning model had the best performance of the models tried.

Data range. January 2023 to April 2025.

Granularity. Hourly observations.

Horizons. 1, 2 and 3 hours ahead.

### Project structure

```
hoep-electricity-price-forecasting/
├── notebooks/          # 01 to 07, run in order, see below
├── artifacts/scalers/  # MinMax scalers fitted on the training window
├── results/            # GRU predictions and comparison figures
├── data.dvc            # DVC pointer, data/ is pulled, not committed
├── requirements.txt
└── README.md
```

The `data/` directory (raw IESO CSVs, cleaned Parquet, splits ready for modeling) is tracked with DVC and is created by `dvc pull`. Trained model files are written by the notebooks and are not committed.

### Data sources

All data is sourced from the [IESO](https://reports-public.ieso.ca/public/).

| Dataset | Description |
|---------|-------------|
| `PUB_PriceHOEPPredispOR_*.csv` | Hourly Ontario Electricity Prices (HOEP) |
| `PUB_Demand_*.csv` | Hourly Ontario electricity demand |
| `generation_*.csv` | Hourly generation by fuel type |

### Models

| Category | Models |
|----------|--------|
| Statistical | ARIMA, SARIMA |
| Machine Learning | Linear Regression, Random Forest, XGBoost |
| Deep Learning | LSTM, GRU (PyTorch) |

Each model is trained separately for each forecast horizon (1, 2 and 3 hours ahead).

Evaluation metrics. MAE, RMSE.

### Notebooks

Run in order.

| Notebook | Description |
|----------|-------------|
| `01_data_ingestion.ipynb` | Load and clean raw IESO CSVs using PySpark, output cleaned Parquet files |
| `02_data_merging_and_eda.ipynb` | Merge datasets, ACF/PACF analysis, stationarity tests |
| `03_feature_engineering.ipynb` | Lag features, rolling stats, calendar features, train/val/test splits |
| `04_statistical_models.ipynb` | Train and evaluate ARIMA and SARIMA models |
| `05_ml_models.ipynb` | Train and tune Linear Regression, Random Forest, XGBoost |
| `06_dl_models.ipynb` | Train LSTM and GRU models with a hyperparameter search |
| `07_comparison_with_IESO.ipynb` | Benchmark all models against the IESO official predispatch forecast |

### Setup

Requirements. Python 3.10 or newer, about 20 GB of disk space, 8 GB or more of RAM.

```bash
# Clone the repository
git clone https://github.com/arjunmoitra/hoep-electricity-price-forecasting.git
cd hoep-electricity-price-forecasting

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Data (DVC)

Large data files are tracked with [DVC](https://dvc.org) using a Google Cloud Storage remote (`gs://hoep_data6300/dvc-store`).

Install the DVC GCS plugin.

```bash
pip install "dvc-gs"
```

Authenticate using a GCP service account key.

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-key.json
```

Then pull the data.

```bash
dvc pull
```

Check sync status.

```bash
dvc status --cloud
```

#### PySpark and HDFS

PySpark is used for data ingestion and EDA (notebooks 01 and 02). HDFS is used as an intermediate storage layer between these two notebooks, for educational purposes.

PySpark is installed through `requirements.txt` and runs in local mode, no cluster needed.

HDFS requires a local Hadoop installation. The expected namenode is `hdfs://localhost:9000`.

Install Hadoop if it is not already installed.

```bash
# Download and extract Hadoop (3.x recommended)
wget https://downloads.apache.org/hadoop/common/hadoop-3.3.6/hadoop-3.3.6.tar.gz
tar -xzf hadoop-3.3.6.tar.gz

# Set environment variables in ~/.bashrc
export HADOOP_HOME=/path/to/hadoop-3.3.6
export PATH=$PATH:$HADOOP_HOME/bin:$HADOOP_HOME/sbin
```

Start HDFS, running as a single machine instead of a real cluster.

```bash
hdfs namenode -format   # only on first run
start-dfs.sh
```

Create the required HDFS directory.

```bash
hdfs dfs -mkdir -p hdfs://localhost:9000/hoep_project/interim
```

Notebook 01 exports cleaned Parquet files to HDFS on its own after saving them locally. Notebook 02 then reads directly from HDFS.

#### GPU (optional)

TensorFlow and PyTorch are configured to use NVIDIA CUDA 12.x when available. Training on CPU works without any extra setup.

### Train, validation and test split

| Split | Period |
|-------|--------|
| Train | Jan 2023 to Dec 2024 |
| Validation | Jan 2025 to Mar 2025 |
| Test | Final 4 weeks of April 2025 |

Splits are strictly temporal to prevent data leakage.

### Results

The GRU model outperformed all other models tried and IESO's own official predispatch forecasts across all three horizons, over this specific test window on the now retired HOEP market. Predictions and comparison figures are stored in `results/`.

### Tech stack

| Area | Libraries |
|------|-----------|
| Data processing | pandas, numpy, PySpark, Hadoop HDFS |
| Statistical modeling | statsmodels |
| Machine learning | scikit-learn, XGBoost |
| Deep learning | PyTorch, TensorFlow/Keras |
| Visualization | matplotlib, seaborn |
| Data versioning | DVC |
