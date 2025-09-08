import streamlit as st
import importlib.util
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import TimeSeriesSplit
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import warnings
import multiprocessing

warnings.filterwarnings("ignore")

# Optimize for M4 MacBook - use all available cores
N_CORES = multiprocessing.cpu_count()

st.set_page_config(page_title="🇮🇳 Indian Stock Predictor", layout="wide")

# --- Multi-tab interface ---
tabs = st.tabs(["Ensemble Predictor", "LSTM Predictor"])

with tabs[0]:
    st.title("🇮🇳 Advanced Indian Stock Price Predictor")
    # ...existing code for ensemble predictor...

with tabs[1]:
    st.title("🇮🇳 LSTM-based Indian Stock Price Predictor")
    # Dynamically import and run the LSTM app file
    lstm_app_path = "stock_price_lstm_app.py"
    spec = importlib.util.spec_from_file_location("lstm_app", lstm_app_path)
    lstm_app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lstm_app)

# Indian stock suggestions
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


def create_indian_market_features(df):
    """Create features optimized for Indian market behavior - FIXED VERSION"""

    # Ensure we have enough data
    if len(df) < 50:
        st.error("Need at least 50 days of data for feature engineering")
        return df

    # Basic price features
    df["returns"] = df["Close"].pct_change()
    df["log_returns"] = np.log(df["Close"] / df["Close"].shift(1))

    # Multi-timeframe momentum (Indian markets are momentum-driven)
    momentum_periods = [3, 5, 10, 15, 20]
    for period in momentum_periods:
        if len(df) > period:
            df[f"momentum_{period}d"] = (
                df["Close"] / df["Close"].shift(period) - 1
            ) * 100
            df[f"sma_{period}"] = df["Close"].rolling(period, min_periods=1).mean()
            df[f"price_to_sma_{period}"] = (df["Close"] / df[f"sma_{period}"] - 1) * 100

    # Volatility features (FIXED - proper error handling)
    volatility_periods = [5, 10, 20]
    for period in volatility_periods:
        if len(df) > period:
            df[f"volatility_{period}d"] = (
                df["returns"].rolling(period, min_periods=max(1, period // 2)).std()
                * np.sqrt(252)
                * 100
            )

    # Fix volatility ratio calculation
    if "volatility_20d" in df.columns and "volatility_5d" in df.columns:
        df["volatility_ratio_5d"] = df["volatility_5d"] / (
            df["volatility_20d"] + 1e-8
        )  # Avoid division by zero
    if "volatility_20d" in df.columns and "volatility_10d" in df.columns:
        df["volatility_ratio_10d"] = df["volatility_10d"] / (
            df["volatility_20d"] + 1e-8
        )

    # Volume analysis (crucial for Indian stocks)
    df["volume_sma_10"] = df["Volume"].rolling(10, min_periods=1).mean()
    df["volume_sma_20"] = df["Volume"].rolling(20, min_periods=1).mean()
    df["volume_ratio"] = df["Volume"] / (df["volume_sma_20"] + 1e-8)
    df["price_volume_trend"] = (
        (df["Close"] * df["Volume"]).rolling(5, min_periods=1).mean()
    )
    df["volume_price_ratio"] = df["Volume"] / (df["Close"] + 1e-8)

    # Advanced technical indicators
    df["rsi"] = calculate_rsi(df["Close"], 14)
    df["rsi_oversold"] = (df["rsi"] < 30).astype(int)
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)

    # Bollinger Bands
    if len(df) > 20:
        df["bb_upper"], df["bb_lower"] = calculate_bollinger_bands(df["Close"])
        df["bb_position"] = (df["Close"] - df["bb_lower"]) / (
            (df["bb_upper"] - df["bb_lower"]) + 1e-8
        )
        df["bb_squeeze"] = (df["bb_upper"] - df["bb_lower"]) / (df["Close"] + 1e-8)

    # MACD
    df["macd"], df["macd_signal"] = calculate_macd(df["Close"])
    df["macd_histogram"] = df["macd"] - df["macd_signal"]
    df["macd_bullish"] = (df["macd"] > df["macd_signal"]).astype(int)

    # Market structure
    df["high_low_ratio"] = (df["High"] / (df["Low"] + 1e-8) - 1) * 100
    df["open_close_gap"] = (df["Open"] / (df["Close"].shift(1) + 1e-8) - 1) * 100
    df["intraday_range"] = (df["High"] - df["Low"]) / (df["Open"] + 1e-8) * 100

    # Trend strength (with proper error handling)
    if len(df) > 5:
        df["trend_5d"] = (
            df["Close"]
            .rolling(5, min_periods=3)
            .apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 3 else 0)
        )
    if len(df) > 10:
        df["trend_10d"] = (
            df["Close"]
            .rolling(10, min_periods=5)
            .apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 5 else 0)
        )

    # Indian market specific: Day of week effect
    df["day_of_week"] = pd.to_datetime(df.index).dayofweek
    df["is_monday"] = (df["day_of_week"] == 0).astype(int)
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)

    # Month effects (bonus season, results season)
    df["month"] = pd.to_datetime(df.index).month
    df["is_results_season"] = df["month"].isin([1, 4, 7, 10]).astype(int)

    # Additional features for better prediction
    df["price_acceleration"] = df["Close"].diff().diff()  # Second derivative
    df["volume_acceleration"] = df["Volume"].diff().diff()

    # Support/Resistance levels
    if len(df) > 20:
        df["resistance_20d"] = df["High"].rolling(20, min_periods=10).max()
        df["support_20d"] = df["Low"].rolling(20, min_periods=10).min()
        df["price_position"] = (df["Close"] - df["support_20d"]) / (
            (df["resistance_20d"] - df["support_20d"]) + 1e-8
        )

    return df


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


def prepare_ml_data(df, target_days=1):
    """Prepare data for ML models with robust feature selection"""
    # Create target variable (future price)
    df[f"target_{target_days}d"] = df["Close"].shift(-target_days)

    # Select features dynamically based on what's available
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

    # Keep only available features that have sufficient data
    available_features = []
    for feature in potential_features:
        if feature in df.columns:
            # Check if feature has enough non-null values
            non_null_ratio = df[feature].notna().sum() / len(df)
            if non_null_ratio > 0.7:  # At least 70% non-null values
                available_features.append(feature)

    if len(available_features) < 5:
        st.error("Insufficient features available. Need more historical data.")
        return None, None

    # Remove rows with NaN values in target or features
    ml_data = df[available_features + [f"target_{target_days}d", "Close"]].dropna()

    return ml_data, available_features


def train_optimized_ensemble(X_train, y_train, X_test, y_test):
    """Train ensemble models optimized for M4 MacBook"""

    # Models optimized for performance and M4 chip
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,  # More trees for better performance
            max_depth=12,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=N_CORES,  # Use all CPU cores
            bootstrap=True,
            max_features="sqrt",
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=N_CORES,  # Parallel processing
            bootstrap=False,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=7,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            subsample=0.9,
            max_features="sqrt",
        ),
        "Ridge (L2)": Ridge(alpha=1.5, solver="auto"),
    }

    predictions = {}
    scores = {}
    feature_importance = {}

    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()

    total_models = len(models)

    for idx, (name, model) in enumerate(models.items()):
        status_text.text(f"Training {name}...")

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        pred = model.predict(X_test)
        predictions[name] = pred

        # Calculate scores
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)

        scores[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "MAPE": np.mean(np.abs((y_test - pred) / (y_test + 1e-8))) * 100,
        }

        # Feature importance (for tree-based models)
        if hasattr(model, "feature_importances_"):
            feature_importance[name] = model.feature_importances_

        progress_bar.progress((idx + 1) / total_models)

    # Create ensemble prediction with advanced weighting
    weights = {}
    for name in models.keys():
        # Combine R2 and inverse MAPE for weighting
        r2_score_val = max(0, scores[name]["R2"])
        mape_weight = 1 / (1 + scores[name]["MAPE"])
        weights[name] = r2_score_val * mape_weight

    total_weight = sum(weights.values())
    if total_weight > 0:
        for name in weights.keys():
            weights[name] /= total_weight
    else:
        # Equal weights if all perform poorly
        for name in weights.keys():
            weights[name] = 1 / len(weights)

    # Create ensemble prediction
    ensemble_pred = np.zeros_like(list(predictions.values())[0])
    for name, pred in predictions.items():
        ensemble_pred += weights[name] * pred

    predictions["Ensemble"] = ensemble_pred
    scores["Ensemble"] = {
        "MAE": mean_absolute_error(y_test, ensemble_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, ensemble_pred)),
        "R2": r2_score(y_test, ensemble_pred),
        "MAPE": np.mean(np.abs((y_test - ensemble_pred) / (y_test + 1e-8))) * 100,
    }

    status_text.text("Training completed!")
    progress_bar.progress(1.0)

    return models, predictions, scores, weights, feature_importance


# Streamlit Interface
st.sidebar.header("🎛️ Configuration")

# Stock selection
stock_input = st.sidebar.selectbox(
    "Select Indian Stock", ["Custom"] + POPULAR_INDIAN_STOCKS, index=1
)

if stock_input == "Custom":
    ticker = st.sidebar.text_input(
        "Enter Stock Symbol (add .NS for NSE)", "RELIANCE.NS"
    )
else:
    ticker = stock_input

# Prediction settings
prediction_days = st.sidebar.selectbox(
    "Prediction Horizon", [1, 2, 3, 5, 7, 10, 15, 20, 30], index=0
)

train_split = st.sidebar.slider("Training Data %", 70, 95, 85)

# Scaling method
scaling_method = st.sidebar.selectbox("Scaling Method", ["Standard", "Robust"], index=1)

# Advanced options
with st.sidebar.expander("🔧 Advanced Options"):
    show_individual_models = st.checkbox("Show Individual Model Results", True)
    show_feature_importance = st.checkbox("Show Feature Importance", True)
    show_technical_analysis = st.checkbox("Show Technical Analysis", False)
    min_data_threshold = st.slider("Minimum Days Required", 50, 200, 100)

# Performance info
st.sidebar.markdown("---")
st.sidebar.info(
    f"🖥️ **M4 Optimized**: Using {N_CORES} CPU cores for parallel processing"
)

# Main prediction button
if st.sidebar.button("🚀 Generate Predictions", type="primary"):
    try:
        # Download MAX historical data
        with st.spinner(f"Downloading maximum available data for {ticker}..."):
            stock_data = yf.Ticker(ticker)
            df = stock_data.history(period="max")  # Always use maximum data

        if df.empty:
            st.error("❌ No data found. Check your ticker symbol.")
            st.stop()

        if len(df) < min_data_threshold:
            st.error(
                f"❌ Insufficient data. Found {len(df)} days, need at least {min_data_threshold} days."
            )
            st.stop()

        st.success(
            f"✅ Downloaded {len(df)} days of data for {ticker} (from {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')})"
        )

        # Create features
        with st.spinner("Engineering advanced features..."):
            df = create_indian_market_features(df)
            ml_result = prepare_ml_data(df, prediction_days)

            if ml_result[0] is None:
                st.stop()

            ml_data, feature_columns = ml_result

        st.info(
            f"🔧 Created {len(feature_columns)} features from {len(ml_data)} data points"
        )

        # Prepare training data
        train_size = int(len(ml_data) * train_split / 100)

        X = ml_data[feature_columns].values
        y = ml_data[f"target_{prediction_days}d"].values

        # Feature selection (keep top 20 features)
        selector = SelectKBest(f_regression, k=min(20, len(feature_columns)))
        X_selected = selector.fit_transform(X, y)
        selected_features = [
            feature_columns[i] for i in selector.get_support(indices=True)
        ]

        # Split train/test after feature selection
        X_train_selected, X_test_selected = (
            X_selected[:train_size],
            X_selected[train_size:],
        )
        y_train, y_test = y[:train_size], y[train_size:]

        # Scale only selected features
        if scaling_method == "Robust":
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train_selected)
        X_test_scaled = scaler.transform(X_test_selected)

        # Train models using selected features only
        with st.spinner("Training optimized ensemble models..."):
            models, predictions, scores, weights, feature_importance = (
                train_optimized_ensemble(
                    X_train_selected, y_train, X_test_selected, y_test
                )
            )

        # Display results
        st.header("📊 Model Performance Dashboard")

        # Performance metrics
        col1, col2, col3, col4, col5 = st.columns(5)

        ensemble_scores = scores["Ensemble"]
        current_price = df["Close"].iloc[-1]

        with col1:
            st.metric("Ensemble MAE", f"₹{ensemble_scores['MAE']:.2f}")
        with col2:
            st.metric("Ensemble RMSE", f"₹{ensemble_scores['RMSE']:.2f}")
        with col3:
            st.metric("R² Score", f"{ensemble_scores['R2']:.3f}")
        with col4:
            st.metric("MAPE", f"{ensemble_scores['MAPE']:.2f}%")
        with col5:
            accuracy = max(0, 100 - ensemble_scores["MAPE"])
            st.metric("Accuracy", f"{accuracy:.1f}%")

        # Model comparison
        if show_individual_models:
            st.subheader("🏆 Model Comparison")

            comparison_data = []
            for model_name, score_dict in scores.items():
                comparison_data.append(
                    {
                        "Model": model_name,
                        "MAE (₹)": f"{score_dict['MAE']:.2f}",
                        "RMSE (₹)": f"{score_dict['RMSE']:.2f}",
                        "R² Score": f"{score_dict['R2']:.3f}",
                        "MAPE (%)": f"{score_dict['MAPE']:.2f}",
                        "Weight": (
                            f"{weights.get(model_name, 0):.3f}"
                            if model_name != "Ensemble"
                            else "N/A"
                        ),
                    }
                )

            comparison_df = pd.DataFrame(comparison_data)

            # Color-code the best performing model
            def highlight_best(s):
                if s.name == "R² Score":
                    is_max = s == s.max()
                    return ["background-color: lightgreen" if v else "" for v in is_max]
                return [""] * len(s)

            st.dataframe(
                comparison_df.style.apply(highlight_best), use_container_width=True
            )

        # Predictions visualization
        st.subheader("📈 Prediction Analysis")

        test_dates = ml_data.index[train_size:]

        fig = make_subplots(
            rows=3,
            cols=1,
            subplot_titles=(
                f"{ticker} - {prediction_days} Day Predictions vs Actual",
                "Prediction Error Over Time",
                "Error Distribution",
            ),
            row_heights=[0.5, 0.3, 0.2],
            specs=[
                [{"secondary_y": False}],
                [{"secondary_y": False}],
                [{"secondary_y": False}],
            ],
        )

        # Main prediction plot
        fig.add_trace(
            go.Scatter(
                x=test_dates,
                y=y_test,
                name="Actual Price",
                line=dict(color="blue", width=2),
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=test_dates,
                y=predictions["Ensemble"],
                name="Ensemble Prediction",
                line=dict(color="red", width=2, dash="dash"),
            ),
            row=1,
            col=1,
        )

        # Add confidence band
        error_std = np.std(predictions["Ensemble"] - y_test)
        upper_band = predictions["Ensemble"] + 1.96 * error_std
        lower_band = predictions["Ensemble"] - 1.96 * error_std

        fig.add_trace(
            go.Scatter(
                x=test_dates,
                y=upper_band,
                fill=None,
                mode="lines",
                line_color="rgba(0,0,0,0)",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=test_dates,
                y=lower_band,
                fill="tonexty",
                mode="lines",
                line_color="rgba(0,0,0,0)",
                name="95% Confidence",
                fillcolor="rgba(255,0,0,0.1)",
            ),
            row=1,
            col=1,
        )

        # Error plot
        error = predictions["Ensemble"] - y_test
        fig.add_trace(
            go.Scatter(
                x=test_dates,
                y=error,
                name="Prediction Error",
                line=dict(color="orange", width=1),
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=2, col=1)

        # Error histogram
        fig.add_trace(
            go.Histogram(
                x=error,
                name="Error Distribution",
                nbinsx=20,
                marker_color="lightblue",
                opacity=0.7,
            ),
            row=3,
            col=1,
        )

        fig.update_layout(
            height=800, title_text=f"{ticker} - Comprehensive Prediction Analysis"
        )
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
        fig.update_yaxes(title_text="Error (₹)", row=2, col=1)
        fig.update_xaxes(title_text="Error (₹)", row=3, col=1)
        fig.update_yaxes(title_text="Frequency", row=3, col=1)

        st.plotly_chart(fig, use_container_width=True)

        # Future prediction
        st.subheader("🎯 Future Price Prediction")

        # Use the most recent data for prediction
        latest_features = ml_data[selected_features].iloc[-1:].values
        latest_features_scaled = scaler.transform(latest_features)

        future_predictions = {}
        for model_name, model in models.items():
            pred = model.predict(latest_features_scaled)[0]
            future_predictions[model_name] = pred

        # Ensemble prediction
        ensemble_future = 0
        for model_name, pred in future_predictions.items():
            ensemble_future += weights[model_name] * pred

        future_predictions["Ensemble"] = ensemble_future

        # Calculate prediction confidence intervals
        prediction_std = ensemble_scores["RMSE"]
        lower_bound = ensemble_future - (prediction_std * 1.96)
        upper_bound = ensemble_future + (prediction_std * 1.96)

        price_change = ensemble_future - current_price
        price_change_pct = (price_change / current_price) * 100

        # Display prediction with enhanced metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                f"{prediction_days}-Day Predicted Price",
                f"₹{ensemble_future:.2f}",
                delta=f"₹{price_change:.2f} ({price_change_pct:+.2f}%)",
            )

        with col2:
            st.metric("Current Price", f"₹{current_price:.2f}")

        with col3:
            confidence = max(60, min(95, accuracy))
            st.metric("Model Confidence", f"{confidence:.0f}%")

        with col4:
            volatility = (upper_bound - lower_bound) / ensemble_future * 100
            st.metric("Prediction Volatility", f"±{volatility:.1f}%")

        # Enhanced confidence interval display
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info(f"🎯 **Best Case**: ₹{upper_bound:.2f}")
        with col2:
            st.info(f"🎯 **Expected**: ₹{ensemble_future:.2f}")
        with col3:
            st.info(f"🎯 **Worst Case**: ₹{lower_bound:.2f}")

        # Enhanced trading signal
        if price_change_pct > 5:
            st.success("🟢 **STRONG BUY** - Expected significant upward movement (>5%)")
        elif price_change_pct > 2:
            st.success("🟢 **BUY** - Expected upward movement (2-5%)")
        elif price_change_pct > 0.5:
            st.info("🟡 **WEAK BUY** - Slight upward movement expected (0.5-2%)")
        elif price_change_pct < -5:
            st.error(
                "🔴 **STRONG SELL** - Expected significant downward movement (<-5%)"
            )
        elif price_change_pct < -2:
            st.warning("🟡 **SELL** - Expected downward movement (-2% to -5%)")
        elif price_change_pct < -0.5:
            st.info(
                "🟡 **WEAK SELL** - Slight downward movement expected (-0.5% to -2%)"
            )
        else:
            st.info("⚪ **HOLD** - Minimal expected movement (-0.5% to +0.5%)")

        # Feature importance analysis
        if show_feature_importance and feature_importance:
            st.subheader("🔍 Feature Importance Analysis")

            # Aggregate feature importance from tree models (only selected features)
            avg_importance = np.zeros(len(selected_features))
            count = 0

            for model_name, importance in feature_importance.items():
                # Only use importance for selected features
                if len(importance) == len(selected_features):
                    avg_importance += importance
                    count += 1

            if count > 0:
                avg_importance /= count

                importance_df = pd.DataFrame(
                    {"Feature": selected_features, "Importance": avg_importance}
                ).sort_values("Importance", ascending=False)

                fig_importance = go.Figure()

                # Top 15 features
                top_features = importance_df.head(15)

                fig_importance.add_trace(
                    go.Bar(
                        x=top_features["Importance"],
                        y=top_features["Feature"],
                        orientation="h",
                        marker_color="lightblue",
                        text=[f"{x:.3f}" for x in top_features["Importance"]],
                        textposition="auto",
                    )
                )

                fig_importance.update_layout(
                    title="Top 15 Most Important Features",
                    xaxis_title="Average Importance Score",
                    yaxis_title="Features",
                    height=500,
                )
                st.plotly_chart(fig_importance, use_container_width=True)

        # Individual model predictions table
        if show_individual_models:
            st.subheader("🔬 Individual Model Predictions")

            pred_data = []
            for model_name, pred in future_predictions.items():
                change = pred - current_price
                change_pct = (change / current_price) * 100
                pred_data.append(
                    {
                        "Model": model_name,
                        "Predicted Price (₹)": f"{pred:.2f}",
                        "Change (₹)": f"{change:+.2f}",
                        "Change (%)": f"{change_pct:+.2f}%",
                        "Weight": (
                            f"{weights.get(model_name, 0):.3f}"
                            if model_name != "Ensemble"
                            else "Final"
                        ),
                        "Model R²": f"{scores[model_name]['R2']:.3f}",
                    }
                )

            pred_df = pd.DataFrame(pred_data)
            st.dataframe(pred_df, use_container_width=True)

        # Technical analysis summary
        if show_technical_analysis:
            st.subheader("📉 Technical Analysis Summary")

            latest_data = df.iloc[-1]
            ta_summary = []

            # RSI analysis
            if "rsi" in df.columns:
                rsi_value = latest_data["rsi"]
                if rsi_value < 30:
                    ta_summary.append(
                        f"RSI ({rsi_value:.1f}): Oversold - Potential Buy Signal"
                    )
                elif rsi_value > 70:
                    ta_summary.append(
                        f"RSI ({rsi_value:.1f}): Overbought - Potential Sell Signal"
                    )
                else:
                    ta_summary.append(f"RSI ({rsi_value:.1f}): Neutral")

            # MACD analysis
            if "macd" in df.columns and "macd_signal" in df.columns:
                macd_value = latest_data["macd"]
                macd_signal = latest_data["macd_signal"]
                if macd_value > macd_signal:
                    ta_summary.append(
                        f"MACD ({macd_value:.2f}) above Signal ({macd_signal:.2f}): Bullish"
                    )
                else:
                    ta_summary.append(
                        f"MACD ({macd_value:.2f}) below Signal ({macd_signal:.2f}): Bearish"
                    )

            # Bollinger Bands
            if "bb_upper" in df.columns and "bb_lower" in df.columns:
                close_price = latest_data["Close"]
                bb_upper = latest_data["bb_upper"]
                bb_lower = latest_data["bb_lower"]
                if close_price > bb_upper:
                    ta_summary.append(
                        f"Price ({close_price:.2f}) above Upper BB ({bb_upper:.2f}): Overbought"
                    )
                elif close_price < bb_lower:
                    ta_summary.append(
                        f"Price ({close_price:.2f}) below Lower BB ({bb_lower:.2f}): Oversold"
                    )
                else:
                    ta_summary.append(
                        f"Price ({close_price:.2f}) within Bollinger Bands"
                    )

            # Volume analysis
            if "volume_ratio" in df.columns:
                volume_ratio = latest_data["volume_ratio"]
                if volume_ratio > 1.5:
                    ta_summary.append(
                        f"Volume Ratio ({volume_ratio:.2f}): High Volume - Confirming Trend"
                    )
                elif volume_ratio < 0.5:
                    ta_summary.append(
                        f"Volume Ratio ({volume_ratio:.2f}): Low Volume - Weak Trend"
                    )
                else:
                    ta_summary.append(
                        f"Volume Ratio ({volume_ratio:.2f}): Normal Volume"
                    )
            st.title("Technical Indicators Summary")
            for item in ta_summary:
                st.write(f"- {item}")

        # --- Improved Future Forecast Graph (Next 30 Days) ---
        st.subheader(f"📅 {ticker} - Next 30 Days Price Forecast")

        forecast_days = 30
        forecast_dates = pd.date_range(
            df.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq="B"
        )

        # Start with the last known row
        last_row_full = df.iloc[-1].copy()
        future_prices = []
        prev_prices = list(df["Close"].iloc[-20:])  # For rolling features

        for i in range(forecast_days):
            # Simulate next day's features
            simulated_row = last_row_full.copy()
            # Update price-dependent features
            simulated_row["Close"] = prev_prices[-1]
            simulated_row["returns"] = (
                prev_prices[-1] / prev_prices[-2] - 1 if len(prev_prices) > 1 else 0
            )
            simulated_row["log_returns"] = (
                np.log(prev_prices[-1] / prev_prices[-2]) if len(prev_prices) > 1 else 0
            )
            # Update rolling features
            for period in [3, 5, 10, 15, 20]:
                if len(prev_prices) >= period:
                    simulated_row[f"momentum_{period}d"] = (
                        prev_prices[-1] / prev_prices[-period] - 1
                    ) * 100
                    sma = np.mean(prev_prices[-period:])
                    simulated_row[f"sma_{period}"] = sma
                    simulated_row[f"price_to_sma_{period}"] = (
                        prev_prices[-1] / sma - 1
                    ) * 100
            # RSI
            simulated_row["rsi"] = calculate_rsi(pd.Series(prev_prices), 14).iloc[-1]
            # MACD
            macd, macd_signal = calculate_macd(pd.Series(prev_prices))
            simulated_row["macd"] = macd.iloc[-1]
            simulated_row["macd_signal"] = macd_signal.iloc[-1]
            simulated_row["macd_histogram"] = (
                simulated_row["macd"] - simulated_row["macd_signal"]
            )
            simulated_row["macd_bullish"] = int(
                simulated_row["macd"] > simulated_row["macd_signal"]
            )
            # Bollinger Bands
            if len(prev_prices) >= 20:
                bb_upper, bb_lower = calculate_bollinger_bands(pd.Series(prev_prices))
                simulated_row["bb_upper"] = bb_upper.iloc[-1]
                simulated_row["bb_lower"] = bb_lower.iloc[-1]
                simulated_row["bb_position"] = (prev_prices[-1] - bb_lower.iloc[-1]) / (
                    (bb_upper.iloc[-1] - bb_lower.iloc[-1]) + 1e-8
                )
                simulated_row["bb_squeeze"] = (
                    bb_upper.iloc[-1] - bb_lower.iloc[-1]
                ) / (prev_prices[-1] + 1e-8)
            # Volatility
            for period in [5, 10, 20]:
                if len(prev_prices) >= period:
                    simulated_row[f"volatility_{period}d"] = (
                        pd.Series(prev_prices)
                        .pct_change()
                        .rolling(period)
                        .std()
                        .iloc[-1]
                        * np.sqrt(252)
                        * 100
                    )
            # Use only selected features
            feature_vector = np.array(
                [simulated_row.get(f, 0) for f in selected_features]
            ).reshape(1, -1)
            # Replace any NaNs with 0
            feature_vector = np.nan_to_num(feature_vector, nan=0)
            feature_vector_scaled = scaler.transform(feature_vector)
            # Predict next price
            next_price = 0
            for model_name, model in models.items():
                next_price += (
                    weights[model_name] * model.predict(feature_vector_scaled)[0]
                )
            future_prices.append(next_price)
            prev_prices.append(next_price)

        forecast_df = pd.DataFrame(
            {"Date": forecast_dates, "Predicted Price": future_prices}
        )

        fig_forecast = go.Figure()
        fig_forecast.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Predicted Price"],
                mode="lines+markers",
                name="Forecasted Price",
                line=dict(color="green", width=2),
            )
        )
        fig_forecast.add_trace(
            go.Scatter(
                x=[df.index[-1]],
                y=[current_price],
                mode="markers",
                name="Current Price",
                marker=dict(color="blue", size=10, symbol="star"),
            )
        )
        fig_forecast.update_layout(
            title=f"{ticker} - Next 30 Days Forecast",
            xaxis_title="Date",
            yaxis_title="Predicted Price (₹)",
            height=400,
        )
        st.plotly_chart(fig_forecast, use_container_width=True)

    except Exception as e:
        st.error(f"❌ An error occurred: {e}")
