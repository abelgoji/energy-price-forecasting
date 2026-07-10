# Day-Ahead Energy Price Forecasting & Scenario Analysis

Live dashboard: [energyprice-project.netlify.app](https://energyprice-project.netlify.app/)

## Business Question

Energy markets are structurally volatile, which makes day-ahead price forecasts hard to trust for procurement, hedging, and risk decisions. This project asks two questions that matter more than raw accuracy alone: how much model complexity actually improves forecasting reliability before it starts overfitting, and how sensitive are those forecasts to the amount of historical data available for training?

## Data

[Hourly Energy Demand, Generation, Pricing & Weather (Kaggle)](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather) — four years of hourly Spanish electricity market data (2015–2018), covering generation mix by source, total load, and actual day-ahead prices. After dropping forecast-leakage and near-zero-signal columns, the cleaned feature set includes 15+ generation and load variables.

## Approach

- Cleaned and profiled the dataset (violin plots, correlation heatmap) to confirm three structural properties that hold across every scenario: right-skewed/volatile prices, seasonal regime shifts, and multicollinearity among fossil generation types.
- Rather than optimizing for a single "best" model, ran a **scenario analysis**: three Random Forest configurations at increasing complexity (Simple / Medium / Complex), then stress-tested the best configuration against a reduced training window.
- Evaluated every scenario on MAPE and R² across train/validation/test splits, plus calibration plots, feature importance, and partial dependence to understand *why* performance changed, not just *that* it changed.

## Key Findings

| Scenario | Config | Test MAPE | Test R² | Behavior |
|---|---|---|---|---|
| RF–Simple | 100 trees, depth 10 | 11.53% | 0.69 | Underfitting — near-identical train/test error |
| **RF–Medium** | **200 trees, depth 20** | **8.02%** | **0.83** | **Best bias-variance balance** |
| RF–Complex | 500 trees, depth 30 | 7.84% | 0.83 | Marginal gain, early overfitting signal |
| Split–StressTest | RF-Medium, 70% training data | 8.84% | 0.80 | Meaningful degradation from less data |

1. **Complexity has diminishing returns.** Moving from Simple to Medium cut Test MAPE from 11.53% to 8.02%. Nearly tripling the trees again (Medium → Complex) bought only 0.18 points of MAPE while training error collapsed to near-zero — a classic overfitting signature, not a real improvement.
2. **Training data depth matters more than model tuning.** Cutting the training window from 85% to 70% of the data raised Test MAPE by ~10% relative and dropped R² from 0.83 to 0.80 — a bigger swing than anything gained by adding model complexity.
3. **All models underestimate extreme price spikes**, regardless of configuration. This is a structural limit (tail events are rare in the training history), not a tuning problem.

## Recommendation

Deploy the RF–Medium configuration (200 trees, depth 20) rather than a more complex model — it gives the best generalization with the lowest overfitting risk. Prioritize maintaining a long, continuous historical dataset over further hyperparameter tuning, since data depth had a larger effect on reliability than model complexity did. Because every configuration underestimates tail-risk price spikes, forecasts should be paired with a stress-scenario or percentile buffer for risk management use cases rather than used as a point estimate on their own.

## Tech Stack

Python (pandas, seaborn, matplotlib, scikit-learn), Random Forest regression, Netlify (dashboard hosting)

## Repo Structure (suggested)

```
energy-price-forecasting/
├── README.md
├── requirements.txt
├── data/
│   └── README.md          # instructions to download dataset from Kaggle (not committed — large file)
├── src/
│   └── energy_price_model.py
└── docs/
    └── project_memo.pdf   # full written scenario-analysis memo
```

## Setup Notes

The dataset is not included in this repo (Kaggle's terms + file size). Download `energy_dataset.csv` from the [Kaggle link above](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather) and place it in `data/`. Update the `pd.read_csv(...)` path in `src/energy_price_model.py` to `"data/energy_dataset.csv"` before running (currently points to a local machine path — fix this before pushing).

## Credits

Completed as part of the MSc in Digital Business & Data Management at Audencia Business School, in collaboration with Menghung Chen and Jose Morales. Full written memo available in `docs/`.
