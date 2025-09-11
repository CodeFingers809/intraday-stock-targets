# stock_price_lstm_pytorch_app.py
# Streamlit LSTM Stock Predictor (clean, robust, and more accurate)

import warnings

warnings.filterwarnings("ignore")

import streamlit as st

st.set_page_config(page_title="🇮🇳 LSTM Stock Predictor (PyTorch)", layout="wide")

import pandas as pd
import numpy as np
import yfinance as yf
from typing import Tuple, List
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import plotly.graph_objs as go
from plotly.subplots import make_subplots

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import gc
import math
import random


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seeds(42)

# --------------------------------------------------------------------------------------
# Device (MPS for Apple Silicon, else CUDA, else CPU)
# --------------------------------------------------------------------------------------
device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
st.sidebar.info(f"Using device: {device}")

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

EPS = 1e-8


# --------------------------------------------------------------------------------------
# Safe math helpers (avoid inf/NaN)
# --------------------------------------------------------------------------------------
def safe_div(a: pd.Series, b: pd.Series, eps: float = EPS) -> pd.Series:
    return a / (b.replace(0, np.nan))  # keep NaNs, fill later


def pct_change_safe(s: pd.Series) -> pd.Series:
    base = s.shift(1)
    out = (s - base) / base.replace(0, np.nan)
    return out


# --------------------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------------------
def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / (loss + EPS)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(prices: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return macd, macd_signal


def calculate_bollinger_bands(prices: pd.Series, period=20, std_dev=2):
    sma = prices.rolling(period).mean()
    std = prices.rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    return upper, lower, sma


# --------------------------------------------------------------------------------------
# Advanced feature engineering (all features your list expects)
# --------------------------------------------------------------------------------------
def create_indian_market_features(df: pd.DataFrame) -> pd.DataFrame:
    # Momentum (k-day returns)
    for w in [3, 5, 10]:
        df[f"momentum_{w}d"] = df["Close"].pct_change(w)

    # Simple moving averages & volume SMAs (5/10/20 already below too, but ensure present)
    for w in [5, 10, 20]:
        df[f"SMA_{w}"] = df["Close"].rolling(w).mean()
        df[f"Volume_SMA_{w}"] = df["Volume"].rolling(w).mean()

    # Price-to-SMA ratios
    for w in [5, 10, 20]:
        df[f"price_to_sma_{w}"] = df["Close"] / (df[f"SMA_{w}"] + EPS) - 1

    # Volatility (rolling std of daily returns)
    ret = df["Close"].pct_change()
    for w in [5, 10, 20]:
        df[f"volatility_{w}d"] = ret.rolling(w).std()

    # Volume ratios
    df["volume_ratio"] = df["Volume"] / (df["Volume_SMA_20"] + EPS)
    df["volume_price_ratio"] = pct_change_safe(df["Volume"]) / (ret + EPS)

    # Bollinger features
    upper, lower, sma = calculate_bollinger_bands(df["Close"], 20, 2)
    bb_width = (upper - lower) / (sma + EPS)
    df["bb_position"] = (df["Close"] - lower) / ((upper - lower) + EPS)  # 0..1
    df["bb_squeeze"] = bb_width

    # MACD histogram
    macd, macd_signal = calculate_macd(df["Close"])
    df["MACD"] = macd
    df["MACD_Signal"] = macd_signal
    df["macd_histogram"] = macd - macd_signal

    # High/Low/Open/Close derived
    df["high_low_ratio"] = df["High"] / (df["Low"] + EPS) - 1
    df["intraday_range"] = (df["Close"] - df["Open"]) / (df["Open"] + EPS)
    df["open_close_gap"] = (df["Open"] - df["Close"].shift(1)) / (
        df["Close"].shift(1) + EPS
    )

    # Trend over k days (close vs close k days ago)
    for w in [5, 10]:
        df[f"trend_{w}d"] = df["Close"] / (df["Close"].shift(w) + EPS) - 1

    # Acceleration (2nd diff) normalized
    df["price_acceleration"] = (df["Close"].diff() - df["Close"].diff().shift(1)) / (
        df["Close"].shift(1) + EPS
    )
    df["volume_acceleration"] = (df["Volume"].diff() - df["Volume"].diff().shift(1)) / (
        df["Volume"].shift(1) + EPS
    )

    return df


# --------------------------------------------------------------------------------------
# Data pipeline
# --------------------------------------------------------------------------------------
def clean_financial_df(df: pd.DataFrame) -> pd.DataFrame:
    # Basic sanity
    df = df.copy()
    # Replace obviously bad values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Forward/backward fill, then zeros for still-missing volume-only fields
    df = df.ffill().bfill()
    return df


def prepare_lstm_data(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_days: int = 1,
    lookback: int = 20,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    df = df.copy()

    # Predict future return over target_days
    df[f"target_{target_days}d"] = df["Close"].shift(-target_days) / df["Close"] - 1

    # Normalize close ratio (can help)
    df["norm_close"] = df["Close"] / (df["Close"].shift(1) + EPS)
    if "norm_close" not in feature_columns:
        feature_columns = feature_columns + ["norm_close"]

    # Final clean (avoid NaNs/Infs before sequencing)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.ffill().bfill()

    # Build sequences
    X, y = [], []
    idxs = []
    for i in range(lookback, len(df) - target_days):
        seq = df[feature_columns].iloc[i - lookback : i].values
        tgt = df[f"target_{target_days}d"].iloc[i]
        if np.isfinite(seq).all() and np.isfinite(tgt):
            X.append(seq)
            y.append(tgt)
            idxs.append(df.index[i])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    idx = pd.DatetimeIndex(idxs)
    return X, y, idx, feature_columns


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class LSTMHuber(nn.Module):
    def __init__(self, input_size, hidden_size=64, dropout=0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True)

        self.attention = nn.Linear(hidden_size // 2, 1)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout / 2)

        # Use LayerNorm (stable with small batches)
        self.ln1 = nn.LayerNorm(hidden_size // 2)

        self.fc1 = nn.Linear(hidden_size // 2, 64)
        self.ln2 = nn.LayerNorm(64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

        self.relu = nn.ReLU()

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)

        attn = torch.softmax(self.attention(out), dim=1)  # (B,T,1)
        out = torch.sum(attn * out, dim=1)  # (B,H2)

        out = self.ln1(out)
        out = self.dropout2(out)

        out = self.fc1(out)
        out = self.ln2(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out.squeeze(-1)


def huber_loss(y_pred, y_true, delta=1.0):
    error = y_true - y_pred
    abs_err = torch.abs(error)
    quadratic = torch.clamp(abs_err, max=delta)
    linear = abs_err - quadratic
    return 0.5 * quadratic**2 + delta * linear


# --------------------------------------------------------------------------------------
# Sidebar UI
# --------------------------------------------------------------------------------------
st.sidebar.header("🎛️ Configuration")
stock_input = st.sidebar.selectbox(
    "Select Indian Stock",
    ["Custom"] + POPULAR_INDIAN_STOCKS,
    index=1,
    key="stock_input_pytorch",
)
if stock_input == "Custom":
    ticker = st.sidebar.text_input(
        "Enter Stock Symbol (add .NS for NSE)", "EICHERMOT.NS", key="ticker_pytorch"
    )
else:
    ticker = stock_input

prediction_days = st.sidebar.selectbox(
    "Prediction Horizon (days ahead)", [1, 2, 3, 5, 7, 10, 15, 20, 30], index=0
)
train_split = st.sidebar.slider("Training Data %", 70, 95, 85)
scaling_method = st.sidebar.selectbox("Scaling Method", ["Robust", "Standard"], index=0)
lookback = st.sidebar.slider("LSTM Lookback Window", 10, 120, 40)
neurons = st.sidebar.slider("LSTM Hidden Units", 32, 256, 96)
dropout_rate = st.sidebar.slider("Dropout Rate", 0.0, 0.6, 0.2)
min_data_threshold = st.sidebar.slider("Minimum Days Required", 100, 2000, 500)
epochs = st.sidebar.slider("Epochs", 10, 300, 120)
lr = st.sidebar.select_slider(
    "Learning Rate", options=[1e-4, 3e-4, 1e-3, 3e-3], value=3e-4
)
batch_size = st.sidebar.select_slider(
    "Batch Size", options=[32, 64, 128, 256], value=128
)
patience = st.sidebar.slider("Early Stopping Patience (epochs)", 5, 30, 10)
clip_grad = st.sidebar.checkbox("Use Gradient Clipping (1.0)", value=True)
use_adv = st.sidebar.checkbox("Use Advanced Features", value=True)


# --------------------------------------------------------------------------------------
# Data Fetch (cache)
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_history(ticker_sym: str) -> pd.DataFrame:
    stock = yf.Ticker(ticker_sym)
    df_hist = stock.history(period="max", auto_adjust=False)
    # Ensure expected columns exist
    needed = ["Open", "High", "Low", "Close", "Volume"]
    for c in needed:
        if c not in df_hist.columns:
            df_hist[c] = np.nan
    return df_hist


if st.sidebar.button(
    "🚀 Generate LSTM Predictions (PyTorch)", type="primary", use_container_width=True
):
    with st.spinner(f"Downloading maximum available data for {ticker}..."):
        df = fetch_history(ticker)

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
        df = df.copy()
        df = clean_financial_df(df)

        # Core features
        df["Returns"] = pct_change_safe(df["Close"])
        df["Volume_Change"] = pct_change_safe(df["Volume"])
        df["High_Low_Range"] = (df["High"] - df["Low"]) / (df["Close"] + EPS)
        df["Close_Open_Range"] = (df["Close"] - df["Open"]) / (df["Open"] + EPS)

        for window in [5, 10, 20]:
            df[f"SMA_{window}"] = df["Close"].rolling(window=window).mean()
            df[f"Volume_SMA_{window}"] = df["Volume"].rolling(window=window).mean()

        df["RSI"] = calculate_rsi(df["Close"])
        macd, signal = calculate_macd(df["Close"])
        df["MACD"], df["MACD_Signal"] = macd, signal

        if use_adv:
            df = create_indian_market_features(df)

        # Potential features
        potential_features = [
            "Returns",
            "Volume_Change",
            "High_Low_Range",
            "Close_Open_Range",
            "SMA_5",
            "SMA_10",
            "SMA_20",
            "Volume_SMA_5",
            "Volume_SMA_10",
            "Volume_SMA_20",
            "RSI",
            "MACD",
            "MACD_Signal",
            "momentum_3d",
            "momentum_5d",
            "momentum_10d",
            "price_to_sma_5",
            "price_to_sma_10",
            "price_to_sma_20",
            "volatility_5d",
            "volatility_10d",
            "volatility_20d",
            "volume_ratio",
            "volume_price_ratio",
            "bb_position",
            "bb_squeeze",
            "macd_histogram",
            "high_low_ratio",
            "intraday_range",
            "open_close_gap",
            "trend_5d",
            "trend_10d",
            "price_acceleration",
            "volume_acceleration",
        ]

        # Keep features that exist and have at least 70% non-NaN
        available_features = [
            f
            for f in potential_features
            if (f in df.columns) and (df[f].notna().mean() >= 0.7)
        ]
        if len(available_features) == 0:
            st.warning(
                "Using minimal features because advanced features were not available."
            )
            available_features = ["Returns", "High_Low_Range", "Close_Open_Range"]

        # Clean and cap extreme outliers on returns-like columns
        for f in available_features:
            if (
                "return" in f.lower()
                or "ratio" in f.lower()
                or "volatility" in f.lower()
                or "momentum" in f.lower()
            ):
                df[f] = df[f].clip(lower=-0.5, upper=0.5)

        # Final pass: replace infs, fill gaps
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df = df.ffill().bfill()

        # Ensure norm_close exists for later selection if added during sequencing
        df["norm_close"] = df["Close"] / (df["Close"].shift(1) + EPS)

        # Build ML frame containing features + Close for later price plots
        ml_df = df[available_features + ["Close", "norm_close"]].copy()

    st.info(
        f"🔧 Using {len(available_features)} features from {len(ml_df)} data points"
    )

    # Sequence data (no scaling yet)
    X_all, y_all, idx_all, available_features = prepare_lstm_data(
        ml_df, available_features, prediction_days, lookback
    )
    if len(X_all) < 100:
        st.error(
            "❌ Not enough sequences after preprocessing. Try reducing lookback or target days."
        )
        st.stop()

    # Train/Test split
    train_size = int(len(X_all) * (train_split / 100.0))
    X_train_raw, X_test_raw = X_all[:train_size], X_all[train_size:]
    y_train, y_test = y_all[:train_size], y_all[train_size:]
    idx_train, idx_test = idx_all[:train_size], idx_all[train_size:]

    # Fit scaler ONLY on train (avoid leakage)
    if scaling_method == "Robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    # Reshape to 2D for scaler: (N*T, F) by stacking sequences
    Ntr, T, F = X_train_raw.shape
    Nte = X_test_raw.shape[0]
    X_train_2d = X_train_raw.reshape(-1, F)
    X_test_2d = X_test_raw.reshape(-1, F)

    # Safe scaling (drop/replace bad values)
    X_train_2d = (
        pd.DataFrame(X_train_2d)
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .bfill()
        .values
    )
    X_test_2d = (
        pd.DataFrame(X_test_2d)
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .bfill()
        .values
    )

    X_train_scaled = scaler.fit_transform(X_train_2d)
    X_test_scaled = scaler.transform(X_test_2d)

    X_train = X_train_scaled.reshape(Ntr, T, F).astype(np.float32)
    X_test = X_test_scaled.reshape(Nte, T, F).astype(np.float32)

    # Tensors & loaders
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_split = max(1, int(0.1 * len(train_ds)))
    # Simple split: last val_split batches used for validation by slicing each epoch; or do an index split
    # We'll do a fixed split on tensors for simplicity:
    n_val = max(1, int(0.1 * len(train_ds)))
    n_train = len(train_ds) - n_val
    train_subset, val_subset = torch.utils.data.random_split(
        train_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    model = LSTMHuber(input_size=F, hidden_size=neurons, dropout=dropout_rate).to(
        device
    )
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 2)
    )

    # Training loop with early stopping
    best_val = float("inf")
    best_state = None
    wait = 0

    with st.spinner("Training LSTM model (Huber loss, PyTorch)..."):
        for epoch in range(1, epochs + 1):
            model.train()
            train_losses = []
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(xb)
                loss = huber_loss(out, yb).mean()
                loss.backward()
                if clip_grad:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(loss.detach().item())

            # Validation
            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    out = model(xb)
                    loss = huber_loss(out, yb).mean()
                    val_losses.append(loss.item())

            train_loss = float(np.mean(train_losses))
            val_loss = float(np.mean(val_losses)) if len(val_losses) else train_loss
            scheduler.step(val_loss)

            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                st.write(
                    f"Epoch {epoch}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}"
                )

            # Early stopping
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    st.info(
                        f"Early stopping at epoch {epoch} (no val improvement for {patience} epochs)."
                    )
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    st.success("LSTM training complete!")

    # Predict on test
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_test, device=device)).cpu().numpy()

    # -------------------- Metrics (on returns) --------------------
    # All are on FRACTIONAL returns, not rupees.
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Directional accuracy
    dir_acc = np.mean((y_pred >= 0) == (y_test >= 0)) * 100.0

    # Convert to % for display
    mae_pct = mae * 100
    rmse_pct = rmse * 100

    st.header("📊 LSTM Model Performance (PyTorch)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE (return, %)", f"{mae_pct:.2f}%")
    c2.metric("RMSE (return, %)", f"{rmse_pct:.2f}%")
    c3.metric("R² Score", f"{r2:.3f}")
    c4.metric("Directional Accuracy", f"{dir_acc:.1f}%")

    # -------------------- Plots --------------------
    st.subheader("📈 Prediction Analysis (returns and reconstructed prices)")

    # 1) Returns plot
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Actual vs Predicted Returns", "Prediction Error (returns)"),
        row_heights=[0.7, 0.3],
        shared_xaxes=True,
    )
    fig.add_trace(
        go.Scatter(x=idx_test, y=y_test, name="Actual Return", line=dict(width=1)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx_test,
            y=y_pred,
            name="Predicted Return",
            line=dict(width=1, dash="dash"),
        ),
        row=1,
        col=1,
    )
    err = y_pred - y_test
    fig.add_trace(
        go.Scatter(x=idx_test, y=err, name="Error", line=dict(width=1)), row=2, col=1
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    # 2) Reconstruct price paths to visualize effect (start from last train price)
    # Price at the point right before test begins:
    # idx_all aligns to y_all; the price for step (train_size-1) aligns with previous day
    # So use close at (idx_test[0] - 1 day) if available, else the first test day
    close_series = ml_df["Close"]
    p0_idx = idx_test[0]
    # previous available date
    prev_loc = (
        close_series.index.get_loc(p0_idx) - 1 if p0_idx in close_series.index else None
    )
    if prev_loc is not None and prev_loc >= 0:
        P0 = float(close_series.iloc[prev_loc])
    else:
        P0 = float(close_series.loc[idx_test[0]])

    # Build price paths
    actual_prices = [P0]
    pred_prices = [P0]
    for a, p in zip(y_test, y_pred):
        actual_prices.append(actual_prices[-1] * (1 + float(a)))
        pred_prices.append(pred_prices[-1] * (1 + float(p)))

    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=[idx_test[0]] + list(idx_test),
            y=actual_prices,
            name="Actual Price Path",
            line=dict(width=2),
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=[idx_test[0]] + list(idx_test),
            y=pred_prices,
            name="Predicted Price Path",
            line=dict(width=2, dash="dash"),
        )
    )
    fig2.update_layout(
        height=450, title="Reconstructed Price Paths (from last train price)"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # -------------------- Future Forecast --------------------
    st.subheader(f"🎯 {prediction_days}-Day Ahead Forecast")
    last_seq = (
        ml_df[available_features]
        .iloc[-lookback:]
        .values.reshape(1, lookback, len(available_features))
        .astype(np.float32)
    )
    # Scale last sequence with SAME scaler
    last_seq_2d = last_seq.reshape(-1, len(available_features))
    last_seq_scaled = scaler.transform(last_seq_2d).reshape(
        1, lookback, len(available_features)
    )

    with torch.no_grad():
        future_ret = (
            model(torch.tensor(last_seq_scaled, device=device)).cpu().numpy().item()
        )

    current_price = float(ml_df["Close"].iloc[-1])
    future_price = current_price * (1 + future_ret)
    price_change = future_price - current_price
    price_change_pct = (price_change / current_price) * 100.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Return", f"{future_ret*100:+.2f}%")
    c2.metric("Current Price", f"₹{current_price:.2f}")
    c3.metric(
        "Predicted Price",
        f"₹{future_price:.2f}",
        delta=f"₹{price_change:+.2f} ({price_change_pct:+.2f}%)",
    )

    # Signal (purely informational, NOT advice)
    if price_change_pct > 5:
        st.success("🟢 STRONG BUY (model expects >5% up)")
    elif price_change_pct > 2:
        st.success("🟢 BUY (model expects 2–5% up)")
    elif price_change_pct > 0:
        st.info("🟡 HOLD (model expects slight upward movement)")
    elif price_change_pct > -2:
        st.warning("🔴 SELL (model expects slight downward movement)")
    else:
        st.error("🔴 STRONG SELL (model expects >2% down)")

    st.caption(
        "⚠️ Disclaimer: This tool is for educational and research purposes only. "
        "It does not constitute financial advice. Stock markets are volatile and predictions "
        "can be inaccurate. Do your own research before making investment decisions."
    )

    # -------------------- Memory cleanup --------------------
    del model, optimizer, scheduler, train_loader, val_loader, train_ds, test_ds
    gc.collect()
    torch.cuda.empty_cache()
