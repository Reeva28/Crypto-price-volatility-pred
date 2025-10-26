# Cryptocurrency-price-volatility-prediction

## Overview

This project is a small end-to-end pipeline to compute, model and visualize short-term cryptocurrency price volatility. It includes:

- data fetching (yfinance / CoinGecko),
- feature engineering (returns, rolling volatility, RSI, lagged features, normalized volume),
- three modeling approaches (RandomForest, Linear Regression, Multivariate LSTM),
- evaluation and plotting of actual vs predicted volatility, and
- a Streamlit dashboard shell for visualization.

The repository contains a training script (`train.py`) that builds features, trains models, evaluates them, saves trained models, and writes prediction plots and evaluation metrics for each run.

## Changes and features implemented (summary)

The codebase was extended with a small, reproducible ML pipeline. Key edited/added files:

- `model.py` (replaced/extended):
	- Rolling volatility calculation (annualized) from returns.
	- Feature engineering: returns, rolling volatility, RSI (default 14), normalized volume (`volume_norm`).
	- Lagged features for time-series modeling: `rolling_vol_lag_*`, `returns_lag_*`, `rsi_lag_*`, `volume_norm_lag_*`.
	- Functions to prepare training sets (`prepare_training_set`) that emit X (features) and y (next-day rolling volatility target).
	- Models & training utilities:
		- RandomForest training (`train_model`) and evaluation (`evaluate_model`).
		- Linear Regression baseline (`train_linear_model`).
		- Multivariate LSTM training (`train_lstm_model`) that builds sequences from the lagged features and supports configurable units/layers/dropout, validation split, EarlyStopping and ReduceLROnPlateau.
		- LSTM prediction helper (`lstm_predict`) which uses the scaler and metadata attached to the trained model.
	- Model save/load helpers using `joblib` for scikit-learn models and Keras `model.save()` for LSTM.

- `train.py` (added/extended):
	- Command-line interface to download OHLCV data (via `yfinance`), create features, train and evaluate three models: RandomForest, LinearRegression, and LSTM.
	- Optional RandomForest hyperparameter tuning with `RandomizedSearchCV` and `TimeSeriesSplit` (`--tune`).
	- Saves trained models under `models/` and LSTM under `models/lstm_models/` (.keras format).
	- Writes model evaluation metrics and prediction plots to the `outputs/` folder (now stores per-model metrics and plots).
	- CLI flags added: `--ticker`, `--days`, `--vol-window`, `--n-lags`, `--rsi-period`, `--tune`, `--rf-n-estimators`, `--lstm-epochs`.

- `requirements.txt` (updated):
	- Added `yfinance` and `joblib` and `tensorflow` (for LSTM). Note: TensorFlow is large — if you only want CPU installs consider `tensorflow-cpu` or skip LSTM.

Other small utilities remain in the repo (`fetch_data.py`, `app.py`, `utils.py`) and can be integrated with the training pipeline as needed.

## Features used (details)

- Returns: daily percent change of the close/price column (used by all models).
- Rolling volatility: std of returns over a window (7 by default) annualized using sqrt(365). Used as both a target (next-day rolling volatility) and as an input (lagged).
- Lagged features: previous values of rolling volatility, returns, RSI and normalized volume — these are stacked into multivariate sequences for the LSTM and included as tabular features for tree/linear models.
- RSI: Relative Strength Index (default 14-day) computed from close prices and included as both current and lagged features.
- Volume normalization: rolling-mean/std normalized volume (`volume_norm`) to make volume comparable across time windows.

## Models and how they are used

- RandomForest (scikit-learn)
	- Default: RandomForestRegressor (100 trees). Optional randomized hyperparameter search (`--tune`) searches `n_estimators`, `max_depth`, and `min_samples_split` using `TimeSeriesSplit`.
	- Trained on tabular features (lagged vols/returns, RSI, volume_norm). Produces a point forecast for next-day volatility.

- Linear Regression (scikit-learn)
	- A simple baseline trained on the same tabular features as the RandomForest.

- LSTM (Keras / TensorFlow)
	- Multivariate sequence model that consumes stacked lagged features per timestep: (rolling_vol_lag_i, returns_lag_i, rsi_lag_i, volume_norm_lag_i).
	- Configurable: number of layers, units, dropout, bidirectional, and uses validation split with EarlyStopping and ReduceLROnPlateau callbacks.
	- The model and its preprocessing scaler are saved together so predictions can be run later with `lstm_predict`.

## Outputs and where they are stored

- `models/` — saved scikit-learn models (`<TICKER>_rf.joblib`, `<TICKER>_lr.joblib`) and LSTM models under `models/lstm_models/` (`<TICKER>_lstm.keras`).
- `outputs/` — plots and metrics for each training run. Each training now writes per-model actual vs predicted volatility plots and a metrics JSON file (e.g., `outputs/BTC-USD_metrics.json`).

Example saved artifacts produced by the training script:

- `models/BTC-USD_rf.joblib`
- `models/BTC-USD_lr.joblib`
- `models/lstm_models/BTC-USD_lstm.keras`
- `outputs/BTC-USD_rf_pred.png`
- `outputs/BTC-USD_lr_pred.png`
- `outputs/BTC-USD_lstm_pred.png`
- `outputs/BTC-USD_metrics.json`

## How to run (quick)

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\requirements.txt
```

2. Train models for a ticker (example for Bitcoin, 365 days):

```powershell
python .\train.py --ticker BTC-USD --days 365 --tune --lstm-epochs 30 --rsi-period 14
```

3. Check `models/` and `outputs/` for saved models, metrics, and plots.

Notes:
- LSTM training requires TensorFlow; if you cannot or do not want to install TensorFlow, omit LSTM training or run the script without LSTM-related options.
- The training script uses `yfinance` tickers (e.g., `BTC-USD`, `ETH-USD`, `DOGE-USD`). The repo also includes `fetch_data.py` which uses CoinGecko — you can adapt `train.py` to use that if you prefer.

## Storing evaluation metrics and prediction graphs

The training script saves per-model evaluation metrics (RMSE, MAE, directional accuracy) into a JSON file in `outputs/` named `<TICKER>_metrics.json`. It also saves actual vs predicted volatility plots for each model in `outputs/` named `<TICKER>_<model>_pred.png`.

If you want to push results to a database or external dashboard, those JSON files are an easy place to hook a sync script.

## Training multiple coins (Dogecoin, Ethereum, etc.)

Options:

- CLI (recommended for training): Run `train.py` per ticker, e.g. `--ticker ETH-USD` and `--ticker DOGE-USD`. This trains separate models and stores separate artifacts.
- Streamlit dashboard: The existing `app.py` is a dashboard that can switch coins for visualization. You can extend the Streamlit app to:
	- Load saved models for a selected coin and show forecasts without retraining.
	- Add a "retrain" button that calls the training pipeline for the selected coin (careful: retraining is compute-intensive and may block the UI unless run asynchronously).

So yes — you can either retrain models for additional coins via CLI (fast and reproducible) or add Streamlit controls to switch coins and load pre-trained models dynamically (recommended for user interaction). For maintainability I recommend training models via CLI or a scheduled job and using Streamlit only to load and visualize saved models.

## Next steps implemented / available

- Save per-model metrics and plots to `outputs/` (implemented).
- Multivariate LSTM training and improved LSTM architecture (implemented).

Planned / recommended next work (I can implement any of these):

- Add more technical indicators (ATR, Bollinger Band width, EMA, RSI variants) to `create_features` and compare impact.
- Add LightGBM/XGBoost models and a stacking ensemble.
- Add SHAP explanations for tree models to understand feature importance.
- Add unit tests for feature creation and small smoke tests for model training.
- Add a small REST API or Streamlit action to trigger asynchronous retraining for selected coins.

If you'd like, I can now (1) extend `train.py` to store metrics & per-model plots (if you want those saved differently than the current outputs), and (2) train the pipeline for ETH-USD and DOGE-USD and commit/store their artifacts. Which would you like me to do next?

