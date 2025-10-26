import os
import math
import joblib
import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

try:
    # TensorFlow is optional at import time; if missing, LSTM functions will raise informative error when used
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
except Exception:
    tf = None


def calculate_rolling_volatility(df: pd.DataFrame, window: int = 7) -> pd.Series:
    """Calculate rolling historical volatility (annualized) from returns.

    Args:
        df: DataFrame with a 'returns' column (pct change, e.g. 0.01 for 1%).
        window: rolling window in days for volatility.

    Returns:
        pd.Series of rolling volatility (annualized using sqrt(365)).
    """
    return df['returns'].rolling(window).std() * math.sqrt(365)


def create_features(df: pd.DataFrame, vol_window: int = 7, n_lags: int = 3) -> pd.DataFrame:
    """Create features for volatility prediction.

    Produces: returns, rolling_vol, lagged rolling_vol features, normalized volume (if present).
    """
    df = df.copy()
    # Normalize column names: flatten tuples/MultiIndex and lowercase strings
    new_cols = []
    for c in df.columns:
        if isinstance(c, tuple):
            new_c = "_".join([str(x) for x in c if x is not None and str(x) != ""]).strip()
        else:
            new_c = str(c)
        new_cols.append(new_c.lower())
    df.columns = new_cols

    # Find a suitable close/price column (allow 'adj close', 'close', 'price', etc.)
    close_col = None
    for c in df.columns:
        if 'close' in c:
            close_col = c
            break
    if close_col is None:
        for c in df.columns:
            if 'price' in c:
                close_col = c
                break

    if close_col is None:
        raise ValueError("DataFrame must contain a column with 'close' or 'price' in its name")

    df['returns'] = df[close_col].pct_change()

    df['rolling_vol'] = calculate_rolling_volatility(df, window=vol_window)

    # RSI (Relative Strength Index)
    def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        up = delta.clip(lower=0)
        down = -1 * delta.clip(upper=0)
        ma_up = up.rolling(window=period, min_periods=period).mean()
        ma_down = down.rolling(window=period, min_periods=period).mean()
        rs = ma_up / ma_down.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    # compute RSI from the close/price column we already detected
    df['rsi'] = compute_rsi(df[close_col], period=14)

    # normalize volume if available
    if 'volume' in df.columns:
        df['volume_norm'] = (df['volume'] - df['volume'].rolling(vol_window).mean()) / (
            df['volume'].rolling(vol_window).std().replace(0, 1)
        )

    # create lagged features for time-series models (rolling_vol, returns, rsi, volume_norm)
    for lag in range(1, n_lags + 1):
        df[f'rolling_vol_lag_{lag}'] = df['rolling_vol'].shift(lag)
        df[f'returns_lag_{lag}'] = df['returns'].shift(lag)
        df[f'rsi_lag_{lag}'] = df['rsi'].shift(lag)
        if 'volume_norm' in df.columns:
            df[f'volume_norm_lag_{lag}'] = df['volume_norm'].shift(lag)

    # drop rows without complete features
    df = df.dropna().reset_index(drop=True)
    return df


def prepare_training_set(df: pd.DataFrame, vol_window: int = 7, n_lags: int = 3, rsi_period: int = 14) -> Tuple[pd.DataFrame, pd.Series]:
    """Create X and y for training: predict next-day rolling volatility.

    y is the rolling_vol shifted -1 (next day). X contains current features.
    """
    feat = create_features(df, vol_window=vol_window, n_lags=n_lags)
    feat['target_vol'] = feat['rolling_vol'].shift(-1)
    feat = feat.dropna().reset_index(drop=True)

    # start with rolling_vol lag columns (tabular features)
    feature_cols = [c for c in feat.columns if c.startswith('rolling_vol') and 'lag' in c]
    # also include lagged versions of returns, rsi, and volume_norm (for LSTM sequence building and optional tabular use)
    feature_cols += [c for c in feat.columns if (c.startswith('returns_lag_') or c.startswith('rsi_lag_') or c.startswith('volume_norm_lag_'))]
    # include current returns/rsi/volume_norm as non-lag tabular features as well
    feature_cols += ['returns']
    if 'rsi' in feat.columns:
        feature_cols.append('rsi')
    if 'volume_norm' in feat.columns:
        feature_cols.append('volume_norm')

    X = feat[feature_cols]
    y = feat['target_vol']
    return X, y


def train_model(X: pd.DataFrame, y: pd.Series, n_estimators: int = 100, random_state: int = 42):
    """Train a RandomForestRegressor on time-ordered train/test split.

    The caller should perform a time-series-aware split; this function just fits the model.
    """
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    model.fit(X, y)
    return model


def train_linear_model(X: pd.DataFrame, y: pd.Series):
    """Train a simple Linear Regression baseline."""
    lr = LinearRegression()
    lr.fit(X, y)
    return lr


def train_lstm_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_lags: int = 3,
    epochs: int = 50,
    batch_size: int = 16,
    verbose: int = 0,
    units: int = 32,
    layers: int = 1,
    dropout: float = 0.0,
    recurrent_dropout: float = 0.0,
    bidirectional: bool = False,
    val_fraction: float = 0.1,
    reduce_lr: bool = True,
):
    """Train an LSTM using multivariate sequences built from lagged features.

    The function looks for lagged columns with suffixes like '_lag_1' .. '_lag_n' for these base features:
      - rolling_vol
      - returns
      - rsi
      - volume_norm (optional)

    It builds sequences shaped (samples, timesteps=n_lags, features=num_features) and scales them per-sample
    using a single StandardScaler applied to flattened sequences. Uses validation split (no shuffle) and
    callbacks (EarlyStopping, optional ReduceLROnPlateau).
    """
    if tf is None:
        raise ImportError("TensorFlow is required for LSTM training. Install 'tensorflow' in your environment.")

    # helper to collect lagged columns for a base name
    def collect_lags(base: str):
        cols = [c for c in X.columns if c.startswith(f"{base}_lag_")]
        try:
            cols_sorted = sorted(cols, key=lambda x: int(x.rsplit('_', 1)[-1]))
        except Exception:
            cols_sorted = cols
        return cols_sorted

    bases = ['rolling_vol', 'returns', 'rsi']
    if any(c.startswith('volume_norm_lag_') for c in X.columns):
        bases.append('volume_norm')

    lag_col_groups = [collect_lags(b) for b in bases]
    # ensure every base has n_lags columns (if a base has fewer, raise)
    for grp in lag_col_groups:
        if len(grp) < n_lags:
            raise ValueError(f"Not enough lagged columns for sequence building: expected {n_lags}, got {len(grp)} in group {grp}")

    # build sequence array by stacking features: for each base, take its first n_lags columns
    seq_parts = []
    for grp in lag_col_groups:
        seq_parts.append(X[grp[:n_lags]].values)

    # seq_parts is list of arrays shape (samples, timesteps)
    # stack along last axis to get (samples, timesteps, features)
    seq = np.stack(seq_parts, axis=2)

    # scale inputs
    scaler = StandardScaler()
    n_samples, timesteps, n_features = seq.shape
    seq_2d = seq.reshape((n_samples, timesteps * n_features))
    seq_scaled = scaler.fit_transform(seq_2d)
    seq = seq_scaled.reshape((n_samples, timesteps, n_features))

    # train/val split (time-series aware)
    if val_fraction and 0.0 < val_fraction < 1.0:
        split = int(n_samples * (1 - val_fraction))
        X_train_seq, X_val_seq = seq[:split], seq[split:]
        y_train, y_val = y.values[:split], y.values[split:]
    else:
        X_train_seq, X_val_seq, y_train, y_val = seq, None, y.values, None

    # build model
    model = Sequential()
    for i in range(layers):
        is_last = (i == layers - 1)
        if i == 0:
            layer_input = (timesteps, n_features)
            lstm_layer = LSTM(units, activation='tanh', return_sequences=(not is_last), recurrent_dropout=recurrent_dropout)
        else:
            lstm_layer = LSTM(units, activation='tanh', return_sequences=(not is_last), recurrent_dropout=recurrent_dropout)

        if bidirectional:
            from tensorflow.keras.layers import Bidirectional

            model.add(Bidirectional(lstm_layer, input_shape=layer_input if i == 0 else None))
        else:
            # when adding non-first layers, Keras infers shape
            if i == 0:
                model.add(lstm_layer)
            else:
                model.add(lstm_layer)

        if dropout and dropout > 0.0:
            from tensorflow.keras.layers import Dropout

            model.add(Dropout(dropout))

    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    callbacks = [EarlyStopping(monitor='val_loss' if X_val_seq is not None else 'loss', patience=5, restore_best_weights=True)]
    if reduce_lr and X_val_seq is not None:
        from tensorflow.keras.callbacks import ReduceLROnPlateau

        callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3))

    # fit without shuffling to preserve time order
    model.fit(X_train_seq, y_train, epochs=epochs, batch_size=batch_size, verbose=verbose, callbacks=callbacks, validation_data=(X_val_seq, y_val) if X_val_seq is not None else None, shuffle=False)

    # attach scaler and metadata for later predictions
    model._custom_scaler = scaler
    model._timesteps = timesteps
    model._n_features = n_features
    model._lag_bases = bases
    model._n_lags = n_lags
    return model


def lstm_predict(model, X: pd.DataFrame):
    """Predict with a trained LSTM model saved by train_lstm_model."""
    if tf is None:
        raise ImportError("TensorFlow is required for LSTM prediction. Install 'tensorflow' in your environment.")
    # build multivariate sequence from lagged columns stored on the model
    bases = getattr(model, '_lag_bases', None)
    n_lags = getattr(model, '_n_lags', None)
    if bases is None or n_lags is None:
        # fallback to previous single-feature behavior
        lag_cols = [c for c in X.columns if c.startswith('rolling_vol_lag_')]
        if lag_cols:
            try:
                lag_cols_sorted = sorted(lag_cols, key=lambda x: int(x.rsplit('_', 1)[-1]))
            except Exception:
                lag_cols_sorted = lag_cols
            seq_data = X[lag_cols_sorted].values
            seq = seq_data.reshape((seq_data.shape[0], seq_data.shape[1], 1))
        else:
            data = X.values
            seq = data.reshape((data.shape[0], 1, data.shape[1]))
    else:
        seq_parts = []
        for base in bases:
            cols = [f"{base}_lag_{i}" for i in range(1, n_lags + 1)]
            seq_parts.append(X[cols].values)
        seq = np.stack(seq_parts, axis=2)

    scaler = getattr(model, '_custom_scaler', None)
    if scaler is not None:
        n_samples, timesteps, n_features = seq.shape
        seq_2d = seq.reshape((n_samples, timesteps * n_features))
        seq_scaled = scaler.transform(seq_2d)
        seq = seq_scaled.reshape((n_samples, timesteps, n_features))

    preds = model.predict(seq).reshape(-1)
    return preds


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_test, preds)
    # directional accuracy
    direction = ((np.sign(preds[1:] - preds[:-1]) == np.sign(y_test.values[1:] - y_test.values[:-1]))).mean() if len(preds) > 1 else np.nan
    return {"rmse": rmse, "mae": mae, "directional_accuracy": float(direction)}


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)


def calculate_volatility(df: pd.DataFrame) -> float:
    """Return a simple historical volatility estimate (annualized) for the dataframe's returns."""
    return float(df['returns'].std() * math.sqrt(365))
