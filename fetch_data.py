import requests
import pandas as pd
from requests.exceptions import RequestException


def fetch_crypto_data(crypto_id='bitcoin', days=30):
    """Fetch OHLC price series from CoinGecko market_chart endpoint.

    Accepts either a CoinGecko id (e.g. 'bitcoin', 'ethereum') or a short symbol
    like 'btc', 'eth', 'doge'. The function maps common symbols to their
    CoinGecko ids before making the request.

    Returns an empty DataFrame on any failure.
    """
    # map common symbols to CoinGecko ids
    mapping = {
        'btc': 'bitcoin',
        'eth': 'ethereum',
        'doge': 'dogecoin',
        'ltc': 'litecoin',
        'xrp': 'ripple'
    }

    # if user provided a short symbol like 'eth' map it, otherwise assume it's an id
    key = str(crypto_id).lower()
    cg_id = mapping.get(key, key)

    url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart"
    params = {"vs_currency": "usd", "days": days}

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        prices = data.get('prices')
        if prices:
            df = pd.DataFrame(prices, columns=["timestamp", "price"])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['returns'] = df['price'].pct_change()  # calculate returns
            return df.dropna()
        else:
            print(f"fetch_crypto_data: no price data from CoinGecko for id={cg_id}")
    except RequestException as e:
        # don't fail immediately — try a yfinance fallback below
        print(f"fetch_crypto_data: CoinGecko request failed for id={cg_id} error={e}")

    # Fallback: try yfinance (useful if CoinGecko is rate-limited or returns errors)
    try:
        import yfinance as yf

        # map coin id -> yfinance tickers when possible
        yf_map = {
            'bitcoin': 'BTC-USD',
            'ethereum': 'ETH-USD',
            'dogecoin': 'DOGE-USD',
            'litecoin': 'LTC-USD',
            'ripple': 'XRP-USD',
        }
        yf_ticker = yf_map.get(cg_id)
        if yf_ticker is None:
            # try using the short symbol (e.g. 'btc', 'eth') uppercased
            yf_ticker = f"{key.upper()}-USD"

        print(f"fetch_crypto_data: attempting yfinance fallback for {yf_ticker}")
        period = f"{days}d"
        data = yf.download(tickers=yf_ticker, period=period, interval='1d', progress=False)
        if data is None or data.empty:
            print(f"fetch_crypto_data: yfinance returned no data for {yf_ticker}")
            return pd.DataFrame()

        df = data.reset_index()
        # unify column names to 'timestamp' and 'price' to match CoinGecko format
        if 'Date' in df.columns:
            df = df.rename(columns={'Date': 'timestamp'})
        if 'Close' in df.columns:
            df = df.rename(columns={'Close': 'price'})
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df[['timestamp', 'price']].copy()
        df['returns'] = df['price'].pct_change()
        return df.dropna()
    except Exception as e:
        print(f"fetch_crypto_data: yfinance fallback failed: {e}")
        return pd.DataFrame()
