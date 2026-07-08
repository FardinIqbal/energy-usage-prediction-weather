# Energy Demand Forecasting

Weather-driven residential energy-demand modelling. One year of hourly smart-meter data fused with co-located weather observations, aggregated to daily resolution, and pushed through two supervised learners: OLS regression for continuous load forecasting and logistic regression for demand-response classification.

- Records: 365 daily rows (1 Jan 2014 - 31 Dec 2014)
- Missingness: 0
- Linear Regression RMSE: 10.73 kW
- Logistic Regression F1: 0.5909
- Language: Python 3.11+
- Status: archived academic release, reproducible end-to-end

---

## What it is

An end-to-end pipeline that quantifies how residential electricity consumption responds to local weather. The project answers two questions:

1. How well can daily total load be predicted from weather alone? (regression)
2. Can the same feature set discriminate high-temperature days at a useful rate? (classification, proxy for demand-response dispatch)

A third module disaggregates appliance-level telemetry (refrigerator, dryer) into day/night profiles, surfacing load-shifting candidates for time-of-use tariffs.

---

## Data pipeline

| Stream  | Source          | Cadence          | Period                 | Aggregation     |
| ------- | --------------- | ---------------- | ---------------------- | --------------- |
| Energy  | Hourly smart meter (`use [kW]`) | 1 h | 2014-01-01 to 2014-12-31 | sum to daily    |
| Weather | DarkSky API snapshots           | 5 min | 2014-01-01 to 2014-12-31 | mean to daily   |

Steps:

1. Load raw CSVs, validate path safety, coerce Unix timestamps to dates.
2. Collapse hourly energy to daily totals, 5-min weather to daily means.
3. Outer-merge on `date`. Result: 365 rows, zero nulls.
4. Engineer predictors: temperature, dew point, pressure, humidity, cloud cover, precipitation intensity + probability, visibility, wind speed, wind bearing, Unix epoch time.
5. Optional sine-cosine decomposition of wind bearing (tested, discarded - no gain).
6. Z-standardise continuous predictors where required by the estimator.

---

## Models

### Linear regression - continuous load

| Item        | Value                          |
| ----------- | ------------------------------ |
| Estimator   | Ordinary Least Squares         |
| Train split | 334 days (Jan - Nov)           |
| Test split  | 31 days (Dec, forward hold-out)|
| Target      | Daily total `use [kW]`         |
| Metric      | RMSE                           |
| Result      | **10.73 kW**                   |

December residuals concentrate around holiday weeks, suggesting missing calendar covariates.

### Logistic regression - demand-response classification

| Item            | Value                                  |
| --------------- | -------------------------------------- |
| Positive class  | `temperature >= 35 C`                  |
| Train prior     | 24% low / 76% high (preserved, no SMOTE) |
| Estimator       | Logistic Regression (`liblinear`, `max_iter=1000`) |
| Metric          | F1-score                               |
| Result          | **0.5909**                             |

The high-temperature label is a proxy for peak-demand dispatch windows. F1 was chosen over accuracy because the class prior is skewed; accuracy would reward the majority-class trivial classifier.

---

## Appliance load profiling

Per-circuit sub-meter aggregation over the full year, partitioned into day (06:00 - 18:00) vs night (19:00 - 05:00).

| Device       | Day kWh | Night kWh | Day : Night |
| ------------ | ------- | --------- | ----------- |
| Refrigerator | 721.76  | 567.04    | 1.27        |
| Dryer        | 981.84  | 228.77    | 4.29        |

The dryer's 4.29x daytime skew is the headline demand-response candidate: shifting even 20% of dryer cycles to off-peak hours is a measurable grid-side win.

---

## Results

| Task              | Metric | Value      |
| ----------------- | ------ | ---------- |
| Daily load forecast | RMSE | 10.73 kW   |
| High-temp day classification | F1 | 0.5909 |
| Fridge day:night ratio | ratio | 1.27    |
| Dryer day:night ratio  | ratio | 4.29    |

Generated CSVs land in `results/`:
- `energy_usage_predictions_linear.csv` - held-out December predictions vs actuals
- `high_temperature_classification_logistic.csv` - per-day class probabilities and labels

---

## Build and run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

Run the full pipeline (merge -> train -> predict -> export):

```bash
python script/predict_energy_usage.py
```

Interactive exploration:

```bash
jupyter lab notebook/energy_weather_analysis.ipynb
```

All artefacts under `results/` are regenerated deterministically on each run.

---

## Repository layout

```text
.
├── notebook/
│   └── energy_weather_analysis.ipynb
├── script/
│   └── predict_energy_usage.py
├── results/
│   ├── energy_usage_predictions_linear.csv
│   └── high_temperature_classification_logistic.csv
├── report/
│   └── energy_weather_report.pdf
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Tech stack

- Python 3.11+
- pandas >= 2.2
- numpy >= 1.26
- scikit-learn >= 1.5
- matplotlib >= 3.9
- jupyterlab >= 4.1

---

## Academic context

Coursework artefact from CSE 353 / Data Science & ML at Stony Brook University. Scope was deliberately constrained to linear methods to isolate the weather-to-load signal before introducing non-linear or sequence estimators. Deliverables: peer-reviewed report (`report/energy_weather_report.pdf`), reproducible script, and a notebook-first walkthrough for external readers.

Natural extensions:

- Non-linear learners: Gradient Boosting, Random Forest, XGBoost
- Calendar covariates: holidays, school schedule, day-of-week interactions
- Hourly sequence models: LSTM, N-BEATS, Temporal Fusion Transformer
- Cost-sensitive or beta-F1 optimisation for the imbalanced classification task

---

## Citation

Iqbal, F. (2025). *Quantifying Residential Energy Demand via Weather-Driven Statistical Learning*. GitHub: https://github.com/FardinIqbal/energy-usage-prediction-weather

---

## License

MIT. See `LICENSE`.
