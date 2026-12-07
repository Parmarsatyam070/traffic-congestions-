# Metro Interstate Traffic Volume Prediction

An end-to-end Machine Learning system that predicts hourly **traffic volume** on westbound I-94 using historical traffic records, weather conditions, holidays, and calendar/time features, and classifies predicted volume into configurable traffic intensity levels (**Low Traffic**, **Moderate Traffic**, and **Heavy Traffic**) via an interactive **Streamlit** dashboard.

> **Important Scope Note:**  
> The UCI Metro Interstate Traffic Volume dataset measures hourly traffic volume (number of vehicles/hour), not road speed or physical lane density. Accordingly, traffic categories (**Low**, **Moderate**, and **Heavy Traffic**) are derived from configurable **traffic volume thresholds** rather than directly measured road congestion or travel speed.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives](#project-objectives)
- [Dataset Information & Download Instructions](#dataset-information--download-instructions)
- [Technologies Used](#technologies-used)
- [Data Preprocessing & Feature Engineering](#data-preprocessing--feature-engineering)
- [Chronological Split & Machine Learning Algorithms](#chronological-split--machine-learning-algorithms)
- [Model Evaluation Metrics & Results](#model-evaluation-metrics--results)
- [Project Folder Structure](#project-folder-structure)
- [Installation Instructions](#installation-instructions)
- [Running the Pipeline & Streamlit Application](#running-the-pipeline--streamlit-application)

---

## Project Overview

This project implements a complete, leakage-free Machine Learning workflow:
- Raw data cleaning and timestamp consolidation (`src/data_preprocessing.py`)
- Exploratory Data Analysis with saved charts (`notebooks/EDA.ipynb`)
- Calendar, cyclical, and full-day holiday feature engineering (`src/feature_engineering.py`)
- Both a **from-scratch NumPy Batch Gradient Descent Linear Regression** implementation and tree-based models (`src/train.py`, `notebooks/model_training.ipynb`)
- Chronological evaluation and artifact persistence (`src/evaluate.py`)
- Reusable inference and volume-based classification (`src/predict.py`)
- A 5-page interactive **Streamlit + Plotly** web dashboard (`app/app.py`)

---

## Project Objectives

1. **Clean Historical Traffic Data:** Parse timestamps, deduplicate exact rows, verify and consolidate repeated hourly timestamps, and flag physically invalid sensor readings without data leakage.
2. **Explore Traffic & Weather Patterns:** Analyze hourly, daily, monthly, rush-hour, and weather relationships in `notebooks/EDA.ipynb` and save figures to `reports/figures/`.
3. **Engineer Leakage-Free Features:** Extract temporal, cyclical (`hour_sin`, `hour_cos`), rush-hour, full-day holiday, and Celsius temperature features shared identically across training and inference.
4. **Train & Compare Regression Models:** Implement Manual Linear Regression (NumPy Batch Gradient Descent) alongside Decision Tree, Random Forest, and XGBoost regressors on a chronological 80/20 split.
5. **Interactive Prediction & Analytics Dashboard:** Serve live predictions, historical analytics, model comparisons, and insights via Streamlit.

---

## Dataset Information & Download Instructions

This project uses the **UCI Metro Interstate Traffic Volume** dataset:

- **Source URL:** [UCI Machine Learning Repository — Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
- **Raw Dimensions:** `48,204` rows × `9` columns (`2012-10-02 09:00:00` to `2018-09-30 23:00:00`)
- **Cleaned Hourly Dimensions:** `40,575` unique hourly records × `9` columns
- **Target Variable:** `traffic_volume` (hourly westbound I-94 traffic volume in vehicles/hour)
- **Input Columns:**
  - `date_time` — Timestamp of observation (local CST)
  - `holiday` — US National holidays plus Minnesota State Fair (`"None"` for non-holidays)
  - `temp` — Average temperature in Kelvin
  - `rain_1h` — Hourly rainfall in mm
  - `snow_1h` — Hourly snowfall in mm
  - `clouds_all` — Cloud cover percentage (`0–100`)
  - `weather_main` — Short weather category (e.g., `Clear`, `Clouds`, `Rain`, `Snow`)
  - `weather_description` — Detailed weather description

### How to Download and Place the Dataset

Raw CSV datasets and large trained `.joblib` binaries are excluded from Git tracking. Before running preprocessing or training locally:

1. Download the dataset from the [UCI dataset page](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume).
2. Extract `Metro_Interstate_Traffic_Volume.csv` into `data/raw/`:
   ```text
   Traffic-Congestion-Prediction/data/raw/Metro_Interstate_Traffic_Volume.csv
   ```
   *(If you downloaded `Metro_Interstate_Traffic_Volume.csv.gz` on Windows PowerShell, you can extract it with Python:)*
   ```powershell
   python -c "import gzip, shutil; f_in=gzip.open('Metro_Interstate_Traffic_Volume.csv.gz','rb'); f_out=open('data/raw/Metro_Interstate_Traffic_Volume.csv','wb'); shutil.copyfileobj(f_in, f_out); f_in.close(); f_out.close()"
   ```

---

## Technologies Used

- **Language:** Python 3.10+
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Persistence:** Joblib
- **Web Dashboard:** Streamlit
- **Notebooks:** Jupyter, IPyKernel

---

## Data Preprocessing & Feature Engineering

### Data Preprocessing (`src/data_preprocessing.py`)
- **Safe Loading:** Reads the raw CSV with `keep_default_na=False` so literal `"None"` values in `holiday` are preserved.
- **Deduplication & Timestamp Consolidation:** Removes `17` exact duplicate rows (`48,204 -> 48,187`), confirms `0` conflicting `traffic_volume` values across repeated timestamps, and consolidates `7,612` multi-weather rows into `40,575` unique hourly records (`temp`: median, `rain_1h`: max, `snow_1h`: max, `clouds_all`: median, `weather_main` & `weather_description`: mode, `holiday`: non-`"None"` preserved).
- **Sensor Outliers & Zero-Volume Check:** Flags `10` readings with `temp == 0.0` K and `1` extreme reading with `rain_1h == 9831.3` mm (`> 500` mm/h) as `NaN` for train-only median imputation. Retains `2` verified `traffic_volume == 0` records (`2016-07-23`) that occurred during a low-flow window.

### Feature Engineering (`src/feature_engineering.py`)
- **Engineered Features (`13` inputs in `X`):**
  - **Numerical (`12`):** `temp_c` (Kelvin converted to Celsius), `rain_1h`, `snow_1h`, `clouds_all`, `hour`, `day_of_week`, `month`, `is_weekend`, `is_rush_hour` (weekday `07:00–09:00` and `16:00–18:00`), `is_holiday` (propagated across all 24 hours of holiday dates while preserving raw `holiday`), `hour_sin`, and `hour_cos`.
  - **Categorical (`1`):** `weather_main` (`weather_description`, raw `temp`, raw `holiday`, and `date_time` are excluded from `X`).
- **Leakage-Safe Pipelines:** `SimpleImputer(strategy="median")` (plus `StandardScaler()` for Manual Linear Regression only) on numerical features, and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` on `weather_main`, fitted strictly on `X_train`.

---

## Chronological Split & Machine Learning Algorithms

- **Chronological 80/20 Split:** Data is sorted chronologically by `date_time` without random shuffling:
  - **Training set:** `32,460` rows (`2012-10-02 09:00:00` to `2017-10-26 17:00:00`)
  - **Testing set:** `8,115` rows (`2017-10-26 18:00:00` to `2018-09-30 23:00:00`)
- **Models Implemented & Compared (`src/train.py`):**
  1. **Manual Linear Regression** — Implemented from scratch with NumPy Batch Gradient Descent (`learning_rate=0.1`, `n_iterations=2000`) on standardized numeric features + one-hot weather features.
  2. **Decision Tree Regressor** (`max_depth=12`, `min_samples_leaf=5`, `random_state=42`)
  3. **Random Forest Regressor** (`n_estimators=150`, `max_depth=18`, `min_samples_leaf=3`, `random_state=42`)
  4. **XGBoost Regressor** (`n_estimators=200`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`)

---

## Model Evaluation Metrics & Results

Models are evaluated on the chronological `8,115`-row test set using **MAE**, **MSE**, **RMSE**, and **$R^2$ Score**:

| Model | MAE | MSE | RMSE | R² Score |
| :--- | ---: | ---: | ---: | ---: |
| **XGBoost Regressor (Best Model)** | **232.42** | **146,529.77** | **382.79** | **0.9622** |
| Random Forest Regressor | 243.83 | 171,851.19 | 414.55 | 0.9557 |
| Decision Tree Regressor | 260.53 | 194,412.67 | 440.92 | 0.9499 |
| Manual Linear Regression | 643.45 | 763,535.91 | 873.81 | 0.8033 |

---

## Project Folder Structure

```text
Traffic-Congestion-Prediction/
│
├── app/
│   ├── __init__.py
│   └── app.py                      # 5-page interactive Streamlit dashboard
│
├── data/
│   ├── raw/                        # Place Metro_Interstate_Traffic_Volume.csv here (git-ignored)
│   └── processed/                  # Cleaned dataset generated by pipeline (git-ignored)
│
├── models/                         # Saved metrics/JSON/CSV; .joblib binaries generated locally (git-ignored)
│
├── notebooks/
│   ├── EDA.ipynb                   # Exploratory Data Analysis notebook
│   └── model_training.ipynb        # Interactive model training & evaluation notebook
│
├── reports/
│   └── figures/                    # Saved EDA, loss curve, and model comparison charts
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py       # Data loading, cleaning, and timestamp consolidation
│   ├── feature_engineering.py      # Temporal/holiday features, chronological split, pipelines
│   ├── train.py                    # Manual Linear Regression (GD) + tree model training
│   ├── evaluate.py                 # MAE, MSE, RMSE, R² metrics and evaluation plots
│   └── predict.py                  # Inference and configurable volume-based classification
│
├── .gitignore
├── main.py                         # End-to-end training and evaluation entry point
├── README.md
└── requirements.txt
```

---

## Installation Instructions

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone https://github.com/Parmarsatyam070/traffic-congestions-.git
   cd traffic-congestions-
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Pipeline & Streamlit Application

1. **Place the raw UCI dataset** at `data/raw/Metro_Interstate_Traffic_Volume.csv`.
2. **Train all four models and generate local `.joblib` artifacts, metrics, and figures:**
   ```bash
   python main.py
   ```
   *(To run only Manual Linear Regression via NumPy Gradient Descent: `python main.py --mode manual-lr`.)*
3. **Launch the interactive Streamlit dashboard:**
   ```bash
   streamlit run app/app.py
   ```
4. **Explore the Jupyter notebooks (optional):**
   ```bash
   jupyter notebook notebooks/EDA.ipynb
   jupyter notebook notebooks/model_training.ipynb
   ```
