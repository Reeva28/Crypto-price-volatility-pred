import argparse
import os
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
import numpy as np

from model import (
    prepare_training_set,
    train_model,
    evaluate_model,
    save_model,
    train_linear_model,
    train_lstm_model,
    lstm_predict,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor


def download_crypto(ticker: str, days: int) -> pd.DataFrame:
    # yfinance ticker examples: BTC-USD, ETH-USD, SOL-USD, DOGE-USD
    period = f"{days}d"
    data = yf.download(tickers=ticker, period=period, interval='1d', progress=False)
    if data.empty:
        raise RuntimeError(f"No data downloaded for {ticker}")
    data = data.reset_index()
    data = data.rename(columns={'Date': 'timestamp', 'Close': 'close', 'Volume': 'volume'})
    return data


def time_train_test_split(X: pd.DataFrame, y: pd.Series, test_fraction: float = 0.2):
    split = int(len(X) * (1 - test_fraction))
    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]
    return X_train, X_test, y_train, y_test


def main():
    parser = argparse.ArgumentParser(description="Train volatility model for a crypto ticker")
    parser.add_argument('--ticker', type=str, default='BTC-USD', help='yfinance ticker (e.g. BTC-USD)')
    parser.add_argument('--days', type=int, default=365, help='how many days of history to fetch')
    parser.add_argument('--vol-window', type=int, default=7, help='rolling volatility window (days)')
    parser.add_argument('--n-lags', type=int, default=3, help='number of lagged volatility features')
    parser.add_argument('--rsi-period', type=int, default=14, help='period for RSI indicator')
    parser.add_argument('--test-fraction', type=float, default=0.2, help='fraction of data to hold out for testing')
    parser.add_argument('--tune', action='store_true', help='perform a small randomized hyperparameter search for RandomForest')
    parser.add_argument('--rf-n-estimators', type=int, default=100, help='n_estimators for RandomForest (used if not tuning)')
    parser.add_argument('--lstm-epochs', type=int, default=50, help='epochs for LSTM training')
    args = parser.parse_args()

    print(f"Downloading {args.ticker} last {args.days} days...")
    df = download_crypto(args.ticker, args.days)
    print(f"Downloaded {len(df)} rows")

    X, y = prepare_training_set(df, vol_window=args.vol_window, n_lags=args.n_lags, rsi_period=args.rsi_period)
    if X.empty:
        raise RuntimeError("No training rows after feature creation; try increasing 'days' or reducing vol-window")

    X_train, X_test, y_train, y_test = time_train_test_split(X, y, test_fraction=args.test_fraction)

    print(f"Training on {len(X_train)} rows, evaluating on {len(X_test)} rows")

    # 1) RandomForest (with optional tuning)
    if args.tune:
        print("Tuning RandomForest (this may take a short while)...")
        param_dist = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 5, 10, 20],
            'min_samples_split': [2, 5, 10],
        }
        tscv = TimeSeriesSplit(n_splits=3)
        rf = RandomForestRegressor(random_state=42)
        rnd = RandomizedSearchCV(rf, param_distributions=param_dist, n_iter=8, cv=tscv, random_state=42, n_jobs=-1)
        rnd.fit(X_train, y_train)
        model_rf = rnd.best_estimator_
        print(f"Best RF params: {rnd.best_params_}")
    else:
        model_rf = train_model(X_train, y_train, n_estimators=args.rf_n_estimators)

    metrics_rf = evaluate_model(model_rf, X_test, y_test)
    print("RandomForest evaluation metrics:")
    for k, v in metrics_rf.items():
        print(f"  {k}: {v}")

    out_dir = os.path.join('models')
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, f"{args.ticker.replace(':', '_')}_rf.joblib")
    save_model(model_rf, model_path)
    print(f"Saved RandomForest model to {model_path}")

    # ensure outputs directory exists for plots/metrics
    plot_dir = os.path.join('outputs')
    os.makedirs(plot_dir, exist_ok=True)

    # save RF predictions and metrics
    rf_preds = model_rf.predict(X_test)
    rf_plot_path = os.path.join(plot_dir, f"{args.ticker.replace(':', '_')}_rf_pred.png")
    fig_rf, ax_rf = plt.subplots(figsize=(8, 4))
    ax_rf.plot(y_test.values, label='true_vol')
    ax_rf.plot(rf_preds, label='rf_pred_vol')
    ax_rf.set_title(f"RF Predicted vs True Volatility - {args.ticker}")
    ax_rf.legend()
    fig_rf.savefig(rf_plot_path, bbox_inches='tight')
    print(f"Saved RF plot to {rf_plot_path}")

    # store metrics for this run
    import json
    metrics = {
        'random_forest': metrics_rf,
    }

    # plot predictions vs true on test set
    preds = model_rf.predict(X_test)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(y_test.values, label='true_vol')
    ax.plot(preds, label='rf_pred_vol')
    ax.set_title(f"Predicted vs True Volatility - {args.ticker}")
    ax.legend()
    plot_dir = os.path.join('outputs')
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f"{args.ticker.replace(':', '_')}_pred.png")
    fig.savefig(plot_path, bbox_inches='tight')
    print(f"Saved plot to {plot_path}")
    # 2) Linear Regression baseline
    lr = train_linear_model(X_train, y_train)
    metrics_lr = evaluate_model(lr, X_test, y_test)
    print("LinearRegression evaluation metrics:")
    for k, v in metrics_lr.items():
        print(f"  {k}: {v}")
    lr_path = os.path.join(out_dir, f"{args.ticker.replace(':', '_')}_lr.joblib")
    save_model(lr, lr_path)
    print(f"Saved LinearRegression model to {lr_path}")

    # save LR predictions and metrics
    lr_preds = lr.predict(X_test)
    lr_plot_path = os.path.join(plot_dir, f"{args.ticker.replace(':', '_')}_lr_pred.png")
    fig_lr, ax_lr = plt.subplots(figsize=(8, 4))
    ax_lr.plot(y_test.values, label='true_vol')
    ax_lr.plot(lr_preds, label='lr_pred_vol')
    ax_lr.set_title(f"LR Predicted vs True Volatility - {args.ticker}")
    ax_lr.legend()
    fig_lr.savefig(lr_plot_path, bbox_inches='tight')
    print(f"Saved LR plot to {lr_plot_path}")

    metrics['linear_regression'] = metrics_lr

    # 3) LSTM model (uses lagged rolling_vols as timesteps)
    try:
        lstm = train_lstm_model(
            X_train,
            y_train,
            n_lags=args.n_lags,
            epochs=args.lstm_epochs,
            verbose=1,
            units=64,
            layers=2,
            dropout=0.15,
            recurrent_dropout=0.0,
            bidirectional=False,
            val_fraction=0.1,
            reduce_lr=True,
        )
        preds_lstm = lstm_predict(lstm, X_test)
        # evaluate LSTM predictions
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        mse_l = mean_squared_error(y_test, preds_lstm)
        rmse_l = float(np.sqrt(mse_l))
        mae_l = mean_absolute_error(y_test, preds_lstm)
        direction_l = ((np.sign(preds_lstm[1:] - preds_lstm[:-1]) == np.sign(y_test.values[1:] - y_test.values[:-1]))).mean() if len(preds_lstm) > 1 else float('nan')
        print("LSTM evaluation metrics:")
        print(f"  rmse: {rmse_l}")
        print(f"  mae: {mae_l}")
        print(f"  directional_accuracy: {direction_l}")
        # save keras model
        lstm_dir = os.path.join(out_dir, 'lstm_models')
        os.makedirs(lstm_dir, exist_ok=True)
        lstm_path = os.path.join(lstm_dir, f"{args.ticker.replace(':', '_')}_lstm")
        # Keras requires a file extension for the native format; append .keras if absent
        root, ext = os.path.splitext(lstm_path)
        if ext == "":
            lstm_path = lstm_path + ".keras"
        lstm.save(lstm_path)
        print(f"Saved LSTM model to {lstm_path}")

        # save LSTM predictions and metrics
        lstm_plot_path = os.path.join(plot_dir, f"{args.ticker.replace(':', '_')}_lstm_pred.png")
        fig_lstm, ax_lstm = plt.subplots(figsize=(8, 4))
        ax_lstm.plot(y_test.values, label='true_vol')
        ax_lstm.plot(preds_lstm, label='lstm_pred_vol')
        ax_lstm.set_title(f"LSTM Predicted vs True Volatility - {args.ticker}")
        ax_lstm.legend()
        fig_lstm.savefig(lstm_plot_path, bbox_inches='tight')
        print(f"Saved LSTM plot to {lstm_plot_path}")

        metrics['lstm'] = {'rmse': rmse_l, 'mae': mae_l, 'directional_accuracy': float(direction_l)}
    except ImportError as e:
        print("Skipping LSTM training: ", e)
    except Exception as e:
        print("LSTM training failed:", e)

    # finally, write metrics JSON with metrics for all models
    metrics_path = os.path.join(plot_dir, f"{args.ticker.replace(':', '_')}_metrics.json")
    with open(metrics_path, 'w') as mf:
        json.dump(metrics, mf, indent=2)
    print(f"Saved metrics JSON to {metrics_path}")


if __name__ == '__main__':
    main()
