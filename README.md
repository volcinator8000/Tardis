# TARDIS – Predicting the Unpredictable

Train delay prediction dashboard for the SNCF Data Analysis Service.

## Setup

```bash
pip install -r requirements.txt
```

> **Arch Linux note:** if your Python is managed system-wide, add `--break-system-packages`:
> ```bash
> pip install -r requirements.txt --break-system-packages
> ```

## Usage

### 1. Data cleaning & EDA
Open and run all cells in `tardis_eda.ipynb`. This produces `cleaned_dataset.csv`.

### 2. Train the models
Run all cells in `tardis_model.ipynb` → produces `model.joblib` (Random Forest).  
Run all cells in `tardis_model2.ipynb` → produces `model2.joblib` (HistGradientBoosting).  
Run all cells in `tardis_model3.ipynb` → produces `model3.joblib` (XGBoost).

All three files must be present before launching the dashboard.

### 3. Launch the dashboard
```bash
streamlit run tardis_dashboard.py
```
Then open http://localhost:8501.

## Project structure

| File | Description |
|---|---|
| `tardis_eda.ipynb` | Data cleaning, EDA, and visualizations |
| `tardis_model.ipynb` | Random Forest model training |
| `tardis_model2.ipynb` | HistGradientBoosting model training |
| `tardis_model3.ipynb` | XGBoost model training |
| `tardis_dashboard.py` | Interactive Streamlit dashboard |
| `cleaned_dataset.csv` | Processed dataset (output of EDA notebook) |
| `model.joblib` | Trained Random Forest + encoders |
| `model2.joblib` | Trained HistGradientBoosting + encoders |
| `model3.joblib` | Trained XGBoost + encoders |
| `requirements.txt` | Python dependencies |

## Models

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | ~3.02 min | ~1.77 min | ~0.52 |
| HistGradientBoosting | ~2.94 min | ~1.67 min | ~0.55 |
| XGBoost | ~2.90 min | ~1.64 min | ~0.56 |

## Features used

- Departure / arrival station (label-encoded)
- Year, Month
- Average journey time
- Number of scheduled trains
- **Average departure delay** ← added in v2, biggest R² driver

## Dashboard sections

1. **Summary statistics** — avg delay, total trains, cancellation rate (all filter-aware)
2. **Delay distribution** — histogram + monthly trend line
3. **Station-level analysis** — top-N worst stations + monthly boxplot
4. **Correlations & causes** — heatmap + delay cause breakdown
5. **Journey predictor** — per-journey prediction + feature importance chart
