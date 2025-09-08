import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import RobustScaler
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import warnings
from typing import Tuple, List
import gc

warnings.filterwarnings("ignore")

# Check if MPS (Metal Performance Shaders) is available for M1/M2/M4 Macs
device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
st.sidebar.info(f"Using device: {device}")

st.set_page_config(page_title="🇮🇳 LSTM Stock Predictor (PyTorch)", layout="wide")
st.title("🇮🇳 LSTM-based Indian Stock Price Predictor (PyTorch)")

POPULAR_INDIAN_STOCKS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "HCLTECH.NS",
    "AXISBANK.NS",
    "MARUTI.NS",
    "ASIANPAINT.NS",
    "ULTRACEMCO.NS",
    "WIPRO.NS",
    "ADANIPORTS.NS",
    "TATAMOTORS.NS",
    "POWERGRID.NS",
    "NTPC.NS",
]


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
    # Calculate returns for target
    df[f"target_{target_days}d"] = df["Close"].shift(-target_days) / df["Close"] - 1
    
    # Handle NaN values
    df = df.fillna(method='ffill').fillna(0)
    
    # Normalize Close price relative to the start of each sequence
    df["norm_close"] = df["Close"] / df["Close"].shift(1)
    
    # Add Close price to features for better predictions
    if "norm_close" not in feature_columns:
        feature_columns = feature_columns + ["norm_close"]
    
    X, y = [], []
    for i in range(lookback, len(df) - target_days):
        # Get sequence of features
        sequence = df[feature_columns].iloc[i - lookback : i].values
        X.append(sequence)
        # Get target return
        target = df[f"target_{target_days}d"].iloc[i]
        y.append(target)
    
    return np.array(X), np.array(y), df.index[lookback : len(df) - target_days]


class LSTMHuber(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()
        # Deeper LSTM with two layers
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True)
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_size // 2, 1)
        
        # Dropout for regularization
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout/2)
        
        # Deeper feedforward network
        self.fc1 = nn.Linear(hidden_size // 2, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        # Activation functions
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(64)
    
    def forward(self, x):
        # First LSTM layer
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        
        # Second LSTM layer
        out, _ = self.lstm2(out)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(out), dim=1)
        out = torch.sum(attention_weights * out, dim=1)
        
        # Apply batch normalization and dropout
        out = self.bn1(out)
        out = self.dropout2(out)
        
        # Feedforward layers with skip connections
        identity = out
        out = self.relu(self.fc1(out))
        out = self.bn2(out)
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        
        return out.squeeze(-1)


def huber_loss(y_pred, y_true, delta=1.0):
    error = y_true - y_pred
    is_small_error = torch.abs(error) < delta
    squared_loss = 0.5 * error**2
    linear_loss = delta * (torch.abs(error) - 0.5 * delta)
    return torch.where(is_small_error, squared_loss, linear_loss).mean()


st.sidebar.header("🎛️ Configuration")
stock_input = st.sidebar.selectbox(
    "Select Indian Stock",
    ["Custom"] + POPULAR_INDIAN_STOCKS,
    index=1,
    key="stock_input_pytorch",
)
if stock_input == "Custom":
    ticker = st.sidebar.text_input(
        "Enter Stock Symbol (add .NS for NSE)", "EIEL.NS", key="ticker_pytorch"
    )
else:
    ticker = stock_input
prediction_days = st.sidebar.selectbox(
    "Prediction Horizon",
    [1, 2, 3, 5, 7, 10, 15, 20, 30],
    index=0,
    key="prediction_days_pytorch",
)
train_split = st.sidebar.slider(
    "Training Data %", 70, 95, 85, key="train_split_pytorch"
)
scaling_method = st.sidebar.selectbox(
    "Scaling Method", ["Standard", "Robust"], index=1, key="scaling_method_pytorch"
)
lookback = st.sidebar.slider("LSTM Lookback Window", 10, 60, 20, key="lookback_pytorch")
neurons = st.sidebar.slider("LSTM Neurons", 32, 256, 64, key="neurons_pytorch")
dropout_rate = st.sidebar.slider(
    "Dropout Rate", 0.0, 0.5, 0.2, key="dropout_rate_pytorch"
)
min_data_threshold = st.sidebar.slider(
    "Minimum Days Required", 50, 200, 100, key="min_data_threshold_pytorch"
)
epochs = st.sidebar.slider("Epochs", 10, 100, 40, key="epochs_pytorch")
lr = st.sidebar.slider("Learning Rate", 0.0001, 0.01, 0.001, key="lr_pytorch")

if st.sidebar.button(
    "🚀 Generate LSTM Predictions (PyTorch)", type="primary", key="generate_pytorch_btn"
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
    with st.spinner("Engineering features..."):
        # Always add basic price and volume features
        df['Returns'] = df['Close'].pct_change()
        df['Volume_Change'] = df['Volume'].pct_change()
        df['High_Low_Range'] = (df['High'] - df['Low']) / df['Close']
        df['Close_Open_Range'] = (df['Close'] - df['Open']) / df['Open']
        
        # Add rolling means for different windows
        for window in [5, 10, 20]:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'Volume_SMA_{window}'] = df['Volume'].rolling(window=window).mean()
        
        # Add RSI
        df['RSI'] = calculate_rsi(df['Close'])
        
        # Add MACD
        macd, signal = calculate_macd(df['Close'])
        df['MACD'] = macd
        df['MACD_Signal'] = signal
        
        # Try to add advanced features if possible
        try:
            df = create_indian_market_features(df)
        except Exception as e:
            st.warning(f"Could not create some advanced features: {str(e)}")
        
        # Define potential features including our basic ones
        potential_features = [
            'Returns', 'Volume_Change', 'High_Low_Range', 'Close_Open_Range',
            'SMA_5', 'SMA_10', 'SMA_20',
            'Volume_SMA_5', 'Volume_SMA_10', 'Volume_SMA_20',
            'RSI', 'MACD', 'MACD_Signal'
        ] + [
            "momentum_3d", "momentum_5d", "momentum_10d",
            "price_to_sma_5", "price_to_sma_10", "price_to_sma_20",
            "volatility_5d", "volatility_10d", "volatility_20d",
            "volume_ratio", "volume_price_ratio",
            "bb_position", "bb_squeeze", "macd_histogram",
            "high_low_ratio", "intraday_range", "open_close_gap",
            "trend_5d", "trend_10d",
            "price_acceleration", "volume_acceleration"
        ]
        
        # Get available features (more lenient check)
        available_features = [
            f for f in potential_features
            if f in df.columns and df[f].notna().sum() / len(df) > 0.5
        ]
        
        # Ensure we always have some features
        if len(available_features) == 0:
            st.warning("Using only price and basic features for prediction.")
            available_features = ['Returns', 'High_Low_Range', 'Close_Open_Range']
        
        ml_data = df[available_features + ["Close"]].fillna(method='ffill').fillna(0)
    st.info(
        f"🔧 Using {len(available_features)} features from {len(ml_data)} data points"
    )
    if scaling_method == "Robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    scaled_features = scaler.fit_transform(ml_data[available_features])
    ml_data[available_features] = scaled_features
    X, y, idx = prepare_lstm_data(
        ml_data, available_features, prediction_days, lookback
    )
    train_size = int(len(X) * train_split / 100)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMHuber(len(available_features), neurons, dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Training
    st.spinner("Training LSTM model (Huber loss, PyTorch)...")
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(X_train_tensor)
        loss = huber_loss(output, y_train_tensor)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == epochs - 1:
            st.write(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    st.success("LSTM training complete!")
    # Predict
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).cpu().numpy()
    # Metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100
    accuracy = max(0, 100 - mape)
    st.header("📊 LSTM Model Performance (PyTorch)")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("MAE", f"₹{mae:.2f}")
    col2.metric("RMSE", f"₹{rmse:.2f}")
    col3.metric("R² Score", f"{r2:.3f}")
    col4.metric("MAPE", f"{mape:.2f}%")
    col5.metric("Accuracy", f"{accuracy:.1f}%")
    # Plot predictions
    st.subheader("📈 LSTM Prediction Analysis (PyTorch)")
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Actual vs Predicted", "Prediction Error"),
        row_heights=[0.7, 0.3],
    )
    fig.add_trace(
        go.Scatter(
            x=idx[train_size:], y=y_test, name="Actual Price", line=dict(color="blue")
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx[train_size:],
            y=y_pred,
            name="LSTM Prediction",
            line=dict(color="red", dash="dash"),
        ),
        row=1,
        col=1,
    )
    error = y_pred - y_test
    fig.add_trace(
        go.Scatter(
            x=idx[train_size:],
            y=error,
            name="Prediction Error",
            line=dict(color="orange"),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    # Future prediction (next N days)
    st.subheader(f"🎯 Future Price Forecast ({prediction_days} days ahead)")
    last_seq = (
        ml_data[available_features]
        .iloc[-lookback:]
        .values.reshape(1, lookback, len(available_features))
    )
    last_seq_tensor = torch.tensor(last_seq, dtype=torch.float32).to(device)
    with torch.no_grad():
        future_pred = model(last_seq_tensor).cpu().numpy()[0]
    current_price = ml_data["Close"].iloc[-1]
    price_change = future_pred - current_price
    price_change_pct = (price_change / current_price) * 100
    col1, col2, col3 = st.columns(3)
    col1.metric(
        f"Predicted Price",
        f"₹{future_pred:.2f}",
        delta=f"₹{price_change:.2f} ({price_change_pct:+.2f}%)",
    )
    col2.metric("Current Price", f"₹{current_price:.2f}")
    col3.metric("Model Confidence", f"{accuracy:.0f}%")
    # Trading signal
    if price_change_pct > 5:
        st.success("🟢 STRONG BUY - Expected significant upward movement (>5%)")
    elif price_change_pct > 2:
        st.success("🟢 BUY - Expected upward movement (2-5%)")
    elif price_change_pct > 0.5:
        st.info("🟡 WEAK BUY - Slight upward movement expected (0.5-2%)")
    elif price_change_pct < -5:
        st.error("🔴 STRONG SELL - Expected significant downward movement (<-5%)")
    elif price_change_pct < -2:
        st.warning("🟡 SELL - Expected downward movement (-2% to -5%)")
    elif price_change_pct < -0.5:
        st.info("🟡 WEAK SELL - Slight downward movement expected (-0.5% to -2%)")
    else:
        st.info("⚪ HOLD - Minimal expected movement (-0.5% to +0.5%)")
