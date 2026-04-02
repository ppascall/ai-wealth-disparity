# Migrant Perception & Wealth Disparity

Predicting public attitudes toward migrants based on host country GDP per capita, using European Social Survey data and World Bank economic indicators.

## Key Finding

**Wealthier countries tend to have more restrictive attitudes toward migrants.** This inverse relationship between GDP and openness to migration is consistent across 39 European countries and 535,324 survey respondents.

| Perception Category | Respondents | Avg GDP per Capita |
|---------------------|------------:|--------------------|
| Negative (1–2)      | 357,836 (67%) | $40,295          |
| Neutral (3–4)       | 160,042 (30%) | $34,516          |
| Positive (7–9)      | 17,446 (3%)   | $30,914          |

## Project Structure

```
├── analysis/                        Main pipeline (run in order)
│   ├── 01_data_analysis.py          Clean & analyze ESS + GDP data
│   ├── 02_train_model.py            Train Gradient Boosting model
│   └── 03_predict.py                Make predictions
│
├── gui_app.py                       Tkinter GUI for interactive predictions
├── run_gui.sh                       Launch script for the GUI
│
├── data/                            Raw data (ESS survey + World Bank GDP)
├── processed_data/                  Cleaned datasets
│   ├── clean_perception_gdp.csv     535k merged records
│   ├── country_stats.csv            Per-country survey statistics
│   └── world_gdp_2019.csv           GDP snapshot used for predictions
│
├── models/                          Trained artifacts
│   ├── perception_model.pkl         Gradient Boosting Regressor
│   ├── scaler.pkl                   StandardScaler for GDP normalization
│   └── model_info.txt               Performance metrics
│
├── plots/                           Generated visualizations
├── REQUIREMENTS.txt                 Python dependencies
└── .gitignore
```

## Quick Start

```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r REQUIREMENTS.txt

# Run the pipeline (in order)
python analysis/01_data_analysis.py    # Step 1: Clean & analyze data
python analysis/02_train_model.py      # Step 2: Train model
python analysis/03_predict.py          # Step 3: Test predictions

# Launch the GUI
./run_gui.sh
```

## Model

- **Algorithm**: Gradient Boosting Regressor (200 estimators, learning rate 0.05)
- **Feature**: Host country GDP per capita (single variable)
- **Target**: Perception percentage (0–100% scale, converted from ESS 1–4 immigration question)
- **Training set**: 414,302 samples
- **Test set**: 103,576 samples

### Performance

| Metric | Value |
|--------|-------|
| R²     | 0.069 |
| MAE    | ±22.6% |
| RMSE   | 28.4% |

The low R² reflects that GDP alone explains a small share of attitude variance — culture, media, policy, and demographics matter too. The model captures the directional GDP–perception relationship reliably.

## Data Sources

- **European Social Survey (ESS)**: Rounds 1–11 (2002–2022), 540,671 respondents across 39 countries. Variable `imsmetn` (allow migrants of same ethnic group) on a 1–4 scale.
- **World Bank**: GDP per capita (current USD), 1960–2025, 266 countries.

## Usage

### Python API

```python
from analysis.predict import PerceptionPredictor

p = PerceptionPredictor()

# Predict by GDP value
result = p.predict(50000)
print(f"{result['perception_percentage']:.1f}% — {result['sentiment']}")

# Predict by country code
result = p.predict_country('DE')
print(f"Germany: {result['perception_percentage']:.1f}%")
```

### GUI

```bash
./run_gui.sh
```

Two tabs:
1. **Predict** — Compare origin vs. host country with survey-backed statistics
2. **Wealth Disparity Theory** — Explore how the GDP gap drives perception

## Dependencies

- pandas ≥ 2.0
- numpy ≥ 1.24
- scikit-learn ≥ 1.3
- matplotlib ≥ 3.7
- seaborn ≥ 0.12
- tkinter (system package, included with most Python installations)
