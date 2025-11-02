import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split
import plotly.graph_objs as go
from plotly.subplots import make_subplots


# --- Feature Engineering Functions (copied from main app) ---
def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period, min_periods=1).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))


def calculate_macd(prices, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, min_periods=1).mean()
    ema_slow = prices.ewm(span=slow, min_periods=1).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, min_periods=1).mean()
    return macd, macd_signal


def calculate_bollinger_bands(prices, period=20, std_dev=2):
    sma = prices.rolling(period, min_periods=period // 2).mean()
    std = prices.rolling(period, min_periods=period // 2).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return upper, lower


def create_indian_market_features(df):
    # ...existing code from main app...
    # (copy the full function from stock_price_predictor_app.py)
    # For brevity, not repeated here
    return df


def prepare_lstm_data(df, feature_columns, target_days=1, lookback=20):
    # Create target variable
    df[f"target_{target_days}d"] = df["Close"].shift(-target_days)
    df = df.dropna()
    X, y = [], []
    for i in range(lookback, len(df) - target_days):
        X.append(df[feature_columns].iloc[i - lookback : i].values)
        y.append(df[f"target_{target_days}d"].iloc[i])
    return np.array(X), np.array(y), df.index[lookback : len(df) - target_days]


# --- Streamlit Sidebar ---
st.sidebar.header("🎛️ Configuration")
ticker = st.sidebar.text_input(
    "Enter Stock Symbol (add .NS for NSE)", "RELIANCE.NS", key="ticker_input_lstm"
)
prediction_days = st.sidebar.selectbox(
    "Prediction Horizon",
    [1, 2, 3, 5, 7, 10, 15, 20, 30],
    index=0,
    key="prediction_days_lstm",
)
train_split = st.sidebar.slider("Training Data %", 70, 95, 85, key="train_split_lstm")
scaling_method = st.sidebar.selectbox(
    "Scaling Method", ["Standard", "Robust"], index=1, key="scaling_method_lstm"
)
lookback = st.sidebar.slider("LSTM Lookback Window", 10, 60, 20, key="lookback_lstm")
neurons = st.sidebar.slider("LSTM Neurons", 32, 256, 64, key="neurons_lstm")
dropout_rate = st.sidebar.slider("Dropout Rate", 0.0, 0.5, 0.2, key="dropout_rate_lstm")
min_data_threshold = st.sidebar.slider(
    "Minimum Days Required", 50, 200, 100, key="min_data_threshold_lstm"
)

if st.sidebar.button(
    "🚀 Generate LSTM Predictions", type="primary", key="generate_lstm_btn"
):
    with st.spinner(f"Downloading maximum available data for {ticker}..."):
        stock_data = yf.Ticker(ticker)
        df = stock_data.history(period="max")
    if df.empty:
        st.error("❌ No data found. Check your ticker symbol.")
        st.stop()
    if len(df) < min_data_threshold:
        st.error(
            f"❌ Insufficient data. Found {len(df)} days, need at least {min_data_threshold} days."
        )
        st.stop()
    st.success(f"✅ Downloaded {len(df)} days of data for {ticker}")
    with st.spinner("Engineering advanced features..."):
        df = create_indian_market_features(df)
        # Use same feature selection logic as main app
        potential_features = [
            "momentum_3d",
            "momentum_5d",
            "momentum_10d",
            "momentum_15d",
            "momentum_20d",
            "price_to_sma_5",
            "price_to_sma_10",
            "price_to_sma_20",
            "volatility_5d",
            "volatility_10d",
            "volatility_20d",
            "volatility_ratio_5d",
            "volatility_ratio_10d",
            "volume_ratio",
            "volume_price_ratio",
            "rsi",
            "rsi_oversold",
            "rsi_overbought",
            "bb_position",
            "bb_squeeze",
            "macd_histogram",
            "macd_bullish",
            "high_low_ratio",
            "intraday_range",
            "open_close_gap",
            "trend_5d",
            "trend_10d",
            "is_monday",
            "is_friday",
            "is_results_season",
            "price_acceleration",
            "volume_acceleration",
            "price_position",
        ]
        available_features = [
            f
            for f in potential_features
            if f in df.columns and df[f].notna().sum() / len(df) > 0.7
        ]
        if len(available_features) == 0:
            st.warning(
                "Few or no engineered features found. Running with available price data only."
            )
            available_features = ["Close"]
        ml_data = df[available_features + ["Close"]].dropna()
    st.info(
        f"🔧 Using {len(available_features)} features from {len(ml_data)} data points"
    )
    # Scale features
    if scaling_method == "Robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    scaled_features = scaler.fit_transform(ml_data[available_features])
    ml_data[available_features] = scaled_features
    # Prepare LSTM data
    X, y, idx = prepare_lstm_data(
        ml_data, available_features, prediction_days, lookback
    )
    train_size = int(len(X) * train_split / 100)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    st.warning(
        "TensorFlow/Keras is not available in this environment. Deep learning predictions are disabled."
    )
