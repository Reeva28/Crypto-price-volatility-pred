import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import os
import json
from fetch_data import fetch_crypto_data
from model import prepare_training_set, load_model
import joblib


st.set_page_config(layout='wide')
st.title("📊 Cryptocurrency Volatility Dashboard")

# Sidebar
available_tickers = ['BTC-USD', 'ETH-USD', 'DOGE-USD']
ticker = st.sidebar.selectbox('Select cryptocurrency', available_tickers)
days = st.sidebar.slider('Historical days', 90, 1095, 365)
model_choice = st.sidebar.selectbox('Model', ['random_forest', 'linear_regression', 'lstm'])
show_feature_importance = st.sidebar.checkbox('Show feature importance / model details', value=True)
vol_window_1 = st.sidebar.selectbox('Rolling vol window 1', [7, 14], index=0)
vol_window_2 = st.sidebar.selectbox('Rolling vol window 2', [14, 30], index=0)

st.markdown(f"## {ticker} — last {days} days")

# Fetch data
df = fetch_crypto_data(ticker.split('-')[0].lower(), days)
if df.empty:
    st.error('Failed to fetch data for selected ticker.')
    st.stop()

# compute rolling vol series
df = df.sort_values('timestamp').reset_index(drop=True)
df['returns'] = df['price'].pct_change()
df['rolling_vol_1'] = df['returns'].rolling(vol_window_1).std() * (365 ** 0.5)
df['rolling_vol_2'] = df['returns'].rolling(vol_window_2).std() * (365 ** 0.5)

# Stack the first two charts vertically (Historical Prices above Rolling Volatility)
st.subheader('Historical Prices')
st.line_chart(df.set_index('timestamp')['price'])

st.subheader('Rolling Volatility')
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(df['timestamp'], df['rolling_vol_1'], label=f'{vol_window_1}-day')
ax.plot(df['timestamp'], df['rolling_vol_2'], label=f'{vol_window_2}-day')
ax.set_title('Rolling Volatility (annualized)')
ax.legend()
st.pyplot(fig)

st.markdown('---')

metrics_path = os.path.join('outputs', f"{ticker.replace(':', '_')}_metrics.json")
plot_base = os.path.join('outputs', f"{ticker.replace(':', '_')}")

col3, col4 = st.columns([2, 1])
with col3:
    st.subheader('Model Predictions (Actual vs Predicted)')
    # prefer to show saved plot for chosen model if available
    # map UI model choice to filename suffix used by the training script
    model_suffix_map = {
        'random_forest': 'rf',
        'linear_regression': 'lr',
        'lstm': 'lstm'
    }
    suffix = model_suffix_map.get(model_choice, model_choice)
    model_plot = os.path.join('outputs', f"{ticker.replace(':', '_')}_{suffix}_pred.png")
    # fallback to generic prediction plot saved as <TICKER>_pred.png
    generic_plot = os.path.join('outputs', f"{ticker.replace(':', '_')}_pred.png")
    if os.path.exists(model_plot):
        st.image(model_plot, use_container_width=True)
    elif os.path.exists(generic_plot):
        st.image(generic_plot, use_container_width=True)
    else:
        st.info('Model prediction plot not found. Try training the model via the CLI (train.py)')

with col4:
    st.subheader('Evaluation Metrics')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as mf:
            metrics = json.load(mf)
        if model_choice in metrics:
            md = metrics[model_choice]
            st.metric('RMSE', f"{md.get('rmse', 'n/a')}")
            st.metric('MAE', f"{md.get('mae', 'n/a')}")
            st.metric('Directional Accuracy', f"{md.get('directional_accuracy', 'n/a')}")
        else:
            st.info('No metrics for chosen model in metrics JSON.')
    else:
        st.info('Metrics JSON not found. Train the models to generate metrics.')

st.markdown('---')

if show_feature_importance:
    st.subheader('Feature importance / Model details')
    if model_choice == 'random_forest':
        rf_path = os.path.join('models', f"{ticker.replace(':', '_')}_rf.joblib")
        if os.path.exists(rf_path):
            rf = joblib.load(rf_path)
            if hasattr(rf, 'feature_importances_'):
                import numpy as _np

                fi = rf.feature_importances_
                # try to recover feature names from training pipeline by building features for the full df
                try:
                    X_all, y_all = prepare_training_set(df, vol_window=vol_window_1, n_lags=3)
                    names = X_all.columns.tolist()
                except Exception:
                    names = [f'feature_{i}' for i in range(len(fi))]
                fi_sorted_idx = _np.argsort(fi)[::-1]
                fi_names = [names[i] if i < len(names) else f'feature_{i}' for i in fi_sorted_idx]
                fi_vals = fi[fi_sorted_idx]
                fig2, ax2 = plt.subplots(figsize=(6, 3))
                ax2.barh(fi_names[:15][::-1], fi_vals[:15][::-1])
                ax2.set_title('Top feature importances (RF)')
                st.pyplot(fig2)
            else:
                st.write('RF model has no feature_importances_ attribute.')
        else:
            st.info('RandomForest model not found. Train via `train.py`')
    elif model_choice == 'linear_regression':
        lr_path = os.path.join('models', f"{ticker.replace(':', '_')}_lr.joblib")
        if os.path.exists(lr_path):
            lr = joblib.load(lr_path)
            try:
                X_all, y_all = prepare_training_set(df, vol_window=vol_window_1, n_lags=3)
                names = X_all.columns.tolist()
                coefs = lr.coef_
                sorted_idx = list(sorted(range(len(coefs)), key=lambda i: abs(coefs[i]), reverse=True))
                coef_names = [names[i] for i in sorted_idx[:20]]
                coef_vals = [coefs[i] for i in sorted_idx[:20]]
                fig3, ax3 = plt.subplots(figsize=(6, 3))
                ax3.barh(coef_names[::-1], coef_vals[::-1])
                ax3.set_title('Top coefficients (Linear Regression)')
                st.pyplot(fig3)
            except Exception as e:
                st.write('Could not compute coefficients:', e)
        else:
            st.info('LinearRegression model not found. Train via `train.py`')
    else:
        st.write('LSTM model details are not shown as feature importances by default. You can view the saved model file under `models/lstm_models`.')

st.markdown('---')
st.subheader('Volatility clustering (highlight high-volatility periods)')
fig4, ax4 = plt.subplots(figsize=(10, 3))
ax4.plot(df['timestamp'], df['rolling_vol_1'], label=f'{vol_window_1}-day vol')
th = df['rolling_vol_1'].quantile(0.75)
ax4.fill_between(df['timestamp'], 0, df['rolling_vol_1'], where=df['rolling_vol_1'] >= th, color='red', alpha=0.2, label='High vol (75th pct)')
ax4.set_title('Volatility clustering (shaded = high volatility)')
ax4.legend()
st.pyplot(fig4)

st.markdown('---')
st.write('Notes: Use the CLI to retrain models for a coin or explore the saved artifacts in `models/` and `outputs/`.')
