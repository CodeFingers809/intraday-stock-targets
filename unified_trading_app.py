# Unified Trading Analysis Platform
import marimo
import os

# Configure environment directories for serverless read-only environment
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.environ["NUMEXPR_CACHE_DIR"] = "/tmp/numexpr"
os.environ["HOME"] = "/tmp"

__generated_with = "0.15.2"
app = marimo.App(width="full")

@app.cell
def __():
    import numpy as np
    import pandas as pd
    import yfinance as yf
    import plotly.graph_objs as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    from scipy import stats
    from scipy.fft import fft
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import TimeSeriesSplit
    from datetime import datetime, timedelta
    import warnings
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import multiprocessing as mp
    from functools import lru_cache
    import os
    import time
    from typing import List, Dict, Optional, Tuple
    import logging
    import json
    import marimo as mo

    from dotenv import load_dotenv
    from groq import Groq
    load_dotenv()

    try:
        import networkx as nx
    except ImportError:
        nx = None

    try:
        import talib
    except ImportError:
        talib = None

    try:
        from arch import arch_model
    except ImportError:
        arch_model = None

    try:
        from hurst import compute_Hc
    except ImportError:
        compute_Hc = None

    try:
        import riskfolio as rp
    except ImportError:
        rp = None

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        plt.style.use('default')
    except ImportError:
        plt = None
        sns = None

    api_tracker = {'count': 0, 'limit': 25}

    warnings.filterwarnings("ignore")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    print("🚀 Unified Trading Analysis Platform Loaded")
    return (
        np, pd, yf, talib, plt, go, px, make_subplots, sns, stats, fft,
        arch_model, compute_Hc, rp, StandardScaler, RobustScaler,
        KMeans, RandomForestRegressor, GradientBoostingRegressor, Ridge,
        mean_absolute_error, mean_squared_error, r2_score, TimeSeriesSplit,
        nx, datetime, timedelta, warnings, ThreadPoolExecutor, as_completed,
        mp, lru_cache, os, time, List, Dict, Optional, Tuple, logging, json, mo, Groq, api_tracker
    )

@app.cell
def __(List, ThreadPoolExecutor, as_completed, mp, os, pd, time, yf):
    class FixedNSEPredictor:
        def __init__(self):
            self.equity_list = None
            self.cache_dir = "/tmp/cache"
            self.max_workers = min(8, mp.cpu_count())
            self.processed_stocks = {}

            try:
                if not os.path.exists(self.cache_dir):
                    os.makedirs(self.cache_dir, exist_ok=True)
            except Exception:
                pass

        def download_single_stock_robust(self, symbol: str, period: str = "60d", retries: int = 3):
            """Robust single stock download with multiple retry strategies"""
            if not symbol.endswith(".NS"):
                symbol = symbol + ".NS"

            for attempt in range(retries):
                try:
                    ticker = yf.Ticker(symbol)
                    data = ticker.history(period=period, auto_adjust=True, actions=False)

                    if not data.empty and len(data) >= 10:
                        required_cols = ["Open", "High", "Low", "Close", "Volume"]
                        if all(col in data.columns for col in required_cols):
                            return data

                    if attempt == 1:
                        data = yf.download(symbol, period=period, progress=False,
                                         show_errors=False, auto_adjust=True, prepost=False, repair=True)
                        if not data.empty and len(data) >= 10:
                            return data

                    if attempt == 2:
                        data = ticker.history(period="30d", auto_adjust=True, actions=False)
                        if not data.empty and len(data) >= 10:
                            return data

                except Exception as e:
                    if attempt == retries - 1:
                        print(f"Failed to download {symbol}: {str(e)}")
                    time.sleep(0.1 * (attempt + 1))

            return None

        def parallel_download_stocks(self, symbols: List[str], period: str = "60d"):
            """Download stocks in parallel with proper error handling"""
            results = {}
            failed_symbols = []

            def download_worker(symbol):
                try:
                    data = self.download_single_stock_robust(symbol, period)
                    if data is not None:
                        return symbol, data
                    else:
                        failed_symbols.append(symbol)
                        return symbol, None
                except Exception as e:
                    failed_symbols.append(symbol)
                    return symbol, None

            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_symbol = {executor.submit(download_worker, symbol): symbol for symbol in symbols}

                for future in as_completed(future_to_symbol):
                    symbol, data = future.result()
                    if data is not None:
                        results[symbol] = data

            return results, failed_symbols

    # Initialize the predictor
    predictor = FixedNSEPredictor()

    # Popular Indian stocks
    POPULAR_STOCKS = [
        "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN",
        "BHARTIARTL", "ITC", "KOTAKBANK", "LT", "HCLTECH", "AXISBANK",
        "MARUTI", "ASIANPAINT", "ULTRACEMCO", "WIPRO", "ADANIPORTS",
        "TATAMOTORS", "POWERGRID", "NTPC"
    ]

    print("📊 Stock data handler initialized")
    return POPULAR_STOCKS, predictor

@app.cell
def __(np, pd, talib):
    def calculate_technical_indicators(data):
        """Calculate comprehensive technical indicators with pure pandas fallback if TA-Lib is absent"""
        df = data.copy()

        if talib is not None:
            # Price-based indicators using TA-Lib
            df['SMA_20'] = talib.SMA(df['Close'], timeperiod=20)
            df['SMA_50'] = talib.SMA(df['Close'], timeperiod=50)
            df['EMA_12'] = talib.EMA(df['Close'], timeperiod=12)
            df['EMA_26'] = talib.EMA(df['Close'], timeperiod=26)
            df['SMA_200'] = talib.SMA(df['Close'], timeperiod=200)
            df['EMA_50'] = talib.EMA(df['Close'], timeperiod=50)

            # Momentum & Oscillator indicators
            df['RSI'] = talib.RSI(df['Close'], timeperiod=14)
            df['MACD'], df['MACD_signal'], df['MACD_hist'] = talib.MACD(df['Close'])
            df['Stoch_K'], df['Stoch_D'] = talib.STOCH(df['High'], df['Low'], df['Close'])
            df['ADX'] = talib.ADX(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['CCI'] = talib.CCI(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['WILLR'] = talib.WILLR(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['MFI'] = talib.MFI(df['High'], df['Low'], df['Close'], df['Volume'], timeperiod=14)
            df['SAR'] = talib.SAR(df['High'], df['Low'], acceleration=0.02, maximum=0.2)

            # Volatility indicators
            df['BB_upper'], df['BB_middle'], df['BB_lower'] = talib.BBANDS(df['Close'])
            df['ATR'] = talib.ATR(df['High'], df['Low'], df['Close'], timeperiod=14)

            # Volume indicators
            df['OBV'] = talib.OBV(df['Close'], df['Volume'])
            df['AD'] = talib.AD(df['High'], df['Low'], df['Close'], df['Volume'])
        else:
            # Pure Pandas / NumPy fallbacks
            df['SMA_20'] = df['Close'].rolling(20).mean()
            df['SMA_50'] = df['Close'].rolling(50).mean()
            df['SMA_200'] = df['Close'].rolling(200).mean()
            df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
            df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
            df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            df['RSI'] = 100 - (100 / (1 + rs))

            # MACD
            df['MACD'] = df['EMA_12'] - df['EMA_26']
            df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
            df['MACD_hist'] = df['MACD'] - df['MACD_signal']

            # Bollinger Bands
            std_20 = df['Close'].rolling(20).std()
            df['BB_middle'] = df['SMA_20']
            df['BB_upper'] = df['SMA_20'] + (std_20 * 2)
            df['BB_lower'] = df['SMA_20'] - (std_20 * 2)

            # ATR
            tr1 = df['High'] - df['Low']
            tr2 = (df['High'] - df['Close'].shift(1)).abs()
            tr3 = (df['Low'] - df['Close'].shift(1)).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            df['ATR'] = tr.rolling(14).mean()

            # Stochastic Oscillator
            low_14 = df['Low'].rolling(14).min()
            high_14 = df['High'].rolling(14).max()
            df['Stoch_K'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14 + 1e-10))
            df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

            # ADX approximation
            up_move = df['High'].diff()
            down_move = df['Low'].diff().abs()
            pos_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
            neg_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
            pdi = 100 * (pd.Series(pos_dm, index=df.index).rolling(14).mean() / (df['ATR'] + 1e-10))
            ndi = 100 * (pd.Series(neg_dm, index=df.index).rolling(14).mean() / (df['ATR'] + 1e-10))
            dx = 100 * ((pdi - ndi).abs() / (pdi + ndi + 1e-10))
            df['ADX'] = dx.rolling(14).mean()

            # CCI
            tp = (df['High'] + df['Low'] + df['Close']) / 3
            sma_tp = tp.rolling(14).mean()
            mad_tp = tp.rolling(14).apply(lambda x: np.abs(x - x.mean()).mean())
            df['CCI'] = (tp - sma_tp) / (0.015 * mad_tp + 1e-10)

            # Williams %R
            df['WILLR'] = -100 * ((high_14 - df['Close']) / (high_14 - low_14 + 1e-10))

            # MFI
            raw_money_flow = tp * df['Volume']
            pos_flow = np.where(tp > tp.shift(1), raw_money_flow, 0)
            neg_flow = np.where(tp < tp.shift(1), raw_money_flow, 0)
            pos_mf14 = pd.Series(pos_flow, index=df.index).rolling(14).sum()
            neg_mf14 = pd.Series(neg_flow, index=df.index).rolling(14).sum()
            mfr = pos_mf14 / (neg_mf14 + 1e-10)
            df['MFI'] = 100 - (100 / (1 + mfr))

            # Parabolic SAR approximation (simplification using SMA_20)
            df['SAR'] = df['SMA_20']

            # OBV & AD
            df['OBV'] = (np.sign(df['Close'].diff()).fillna(0) * df['Volume']).cumsum()
            mf_multiplier = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'] + 1e-10)
            df['AD'] = (mf_multiplier * df['Volume']).cumsum()

        # Returns and volatility
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['volatility'] = df['returns'].rolling(20).std() * np.sqrt(252)

        return df

    def screen_stocks(stock_data_dict, min_volume=1000000):
        """Screen stocks for trading opportunities"""
        screened_stocks = []

        for symbol, data in stock_data_dict.items():
            if data is None or len(data) < 30:
                continue

            try:
                df = calculate_technical_indicators(data)
                latest = df.iloc[-1]

                # Volume filter
                if latest['Volume'] < min_volume:
                    continue

                # Calculate signals
                signals = {}

                # RSI signals
                if latest['RSI'] < 30:
                    signals['RSI'] = 'Oversold'
                elif latest['RSI'] > 70:
                    signals['RSI'] = 'Overbought'
                else:
                    signals['RSI'] = 'Neutral'

                # MACD signals
                if latest['MACD'] > latest['MACD_signal']:
                    signals['MACD'] = 'Bullish'
                else:
                    signals['MACD'] = 'Bearish'

                # Price vs MA signals
                if latest['Close'] > latest['SMA_20']:
                    signals['Price_vs_SMA20'] = 'Above'
                else:
                    signals['Price_vs_SMA20'] = 'Below'

                # Bollinger Bands
                if latest['Close'] < latest['BB_lower']:
                    signals['BB'] = 'Oversold'
                elif latest['Close'] > latest['BB_upper']:
                    signals['BB'] = 'Overbought'
                else:
                    signals['BB'] = 'Normal'

                screened_stocks.append({
                    'Symbol': symbol,
                    'Price': latest['Close'],
                    'Volume': latest['Volume'],
                    'RSI': latest['RSI'],
                    'MACD': latest['MACD'],
                    'ATR': latest['ATR'],
                    'Volatility': latest['volatility'],
                    'Signals': signals
                })

            except Exception as e:
                print(f"Error screening {symbol}: {e}")
                continue

        return pd.DataFrame(screened_stocks)

    print("📈 Technical analysis functions loaded")
    return calculate_technical_indicators, screen_stocks

@app.cell
def __(np, pd, rp):
    def optimize_portfolio(returns_data, method='HRP'):
        """Portfolio optimization using Riskfolio or SciPy Inverse Volatility / Sharpe fallback"""
        try:
            # Clean returns data
            returns = returns_data.dropna()
            if len(returns) < 30:
                return None, "Insufficient data for optimization"

            if rp is not None:
                # Create portfolio object with Riskfolio
                port = rp.Portfolio(returns=returns)

                if method == 'HRP':
                    port_hrp = rp.HCPortfolio(returns=returns)
                    weights = port_hrp.optimization(model='HRP', rm='MV')
                elif method == 'Risk_Parity':
                    port.assets_stats(method_mu='hist', method_cov='hist')
                    weights = port.rp_optimization(model='Classic', rm='MV', hist=True)
                elif method == 'Mean_Variance':
                    port.assets_stats(method_mu='hist', method_cov='hist')
                    weights = port.optimization(model='Classic', rm='MV', obj='Sharpe', hist=True)
                elif method == 'CVaR':
                    port.assets_stats(method_mu='hist', method_cov='hist')
                    weights = port.optimization(model='Classic', rm='CVaR', obj='Sharpe', hist=True)
                else:
                    return None, f"Unknown method: {method}"

                return weights, None
            else:
                # Pure SciPy / NumPy Fallback Portfolio Optimization
                num_assets = returns.shape[1]
                cols = returns.columns

                if method in ['HRP', 'Risk_Parity']:
                    # Inverse Volatility weighting
                    vols = returns.std()
                    inv_vols = 1.0 / (vols + 1e-8)
                    w = inv_vols / inv_vols.sum()
                    weights_df = pd.DataFrame(w.values, index=cols, columns=['weights'])
                    return weights_df, None
                else:
                    # Equal weighting / Maximum Sharpe ratio heuristic fallback
                    mean_rets = returns.mean() * 252
                    cov_matrix = returns.cov() * 252
                    inv_cov = np.linalg.pinv(cov_matrix.values)
                    w = np.dot(inv_cov, mean_rets.values)
                    w = np.maximum(w, 0)
                    if w.sum() > 0:
                        w = w / w.sum()
                    else:
                        w = np.ones(num_assets) / num_assets

                    weights_df = pd.DataFrame(w, index=cols, columns=['weights'])
                    return weights_df, None

        except Exception as e:
            return None, f"Optimization failed: {str(e)}"

    def calculate_portfolio_metrics(returns, weights):
        """Calculate portfolio performance metrics"""
        try:
            w_series = weights.squeeze()
            portfolio_returns = returns.dot(w_series)

            ann_return = portfolio_returns.mean() * 252
            ann_vol = portfolio_returns.std() * np.sqrt(252)
            sharpe = ann_return / ann_vol if ann_vol != 0 else 0

            # Downside risk & Sortino Ratio
            downside_returns = portfolio_returns[portfolio_returns < 0]
            downside_std = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 1e-6
            sortino = ann_return / downside_std if downside_std != 0 else 0

            # Max Drawdown & Calmar Ratio
            cum_returns = (1 + portfolio_returns).cumprod()
            peak = cum_returns.expanding().max()
            drawdown = (cum_returns - peak) / peak
            max_dd = drawdown.min()
            calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

            var_95 = np.percentile(portfolio_returns, 5)
            cvar_95 = portfolio_returns[portfolio_returns <= var_95].mean()

            metrics = {
                'Annual_Return': ann_return,
                'Annual_Volatility': ann_vol,
                'Sharpe_Ratio': sharpe,
                'Sortino_Ratio': sortino,
                'Calmar_Ratio': calmar,
                'Max_Drawdown': max_dd,
                'VaR_95': var_95,
                'CVaR_95': cvar_95,
                'Skewness': float(portfolio_returns.skew()),
                'Kurtosis': float(portfolio_returns.kurtosis())
            }

            return metrics
        except Exception as e:
            return {'Error': str(e)}

    print("💼 Portfolio optimization functions loaded")
    return calculate_portfolio_metrics, optimize_portfolio

@app.cell
def __(np):
    def monte_carlo_simulation(initial_balance=75000, win_rate=0.4, reward_risk=2,
                             risk_pct=0.03, trade_count=30, num_simulations=10000):
        """Monte Carlo trading simulation"""
        results = []
        max_drawdowns = []
        consecutive_losses = []

        for sim in range(num_simulations):
            balance = initial_balance
            balances = [balance]
            peak = balance
            max_dd = 0
            current_loss_streak = 0
            max_loss_streak = 0

            for trade in range(trade_count):
                risk_amount = balance * risk_pct
                if np.random.rand() < win_rate:
                    balance += risk_amount * reward_risk
                    current_loss_streak = 0
                else:
                    balance -= risk_amount
                    current_loss_streak += 1
                    max_loss_streak = max(max_loss_streak, current_loss_streak)

                balances.append(balance)

                if balance > peak:
                    peak = balance
                drawdown = (peak - balance) / peak
                max_dd = max(max_dd, drawdown)

            results.append(balances)
            max_drawdowns.append(max_dd)
            consecutive_losses.append(max_loss_streak)

        return np.array(results), np.array(max_drawdowns), np.array(consecutive_losses)

    def analyze_mc_results(results, max_drawdowns, consecutive_losses, initial_balance):
        """Analyze Monte Carlo simulation results"""
        final_balances = results[:, -1]
        total_returns = (final_balances - initial_balance) / initial_balance

        analysis = {
            'median_return': np.median(total_returns),
            'iqr': np.percentile(total_returns, 75) - np.percentile(total_returns, 25),
            'var_95': np.percentile(total_returns, 5),
            'cvar_95': np.mean(total_returns[total_returns <= np.percentile(total_returns, 5)]),
            'max_dd_median': np.median(max_drawdowns),
            'max_dd_95': np.percentile(max_drawdowns, 95),
            'prob_profit': np.mean(final_balances > initial_balance) * 100,
            'max_consecutive_losses': np.max(consecutive_losses)
        }

        return analysis

    print("🎲 Monte Carlo simulation functions loaded")
    return analyze_mc_results, monte_carlo_simulation

@app.cell
def __(GradientBoostingRegressor, RandomForestRegressor, Ridge, mean_absolute_error, np, pd, calculate_technical_indicators):
    def create_ml_features(stock_data):
        """Create machine learning features for stock prediction with pure pandas fallback"""
        df = calculate_technical_indicators(stock_data)

        # Price features
        df['returns'] = df['Close'].pct_change()
        df['high_low_pct'] = (df['High'] - df['Low']) / df['Close']
        df['price_change'] = df['Close'].diff()

        # Moving averages
        for period in [5, 10, 20, 50]:
            df[f'SMA_{period}'] = df['Close'].rolling(period).mean()
            df[f'price_to_sma_{period}'] = df['Close'] / df[f'SMA_{period}']

        # Volatility
        df['volatility_5'] = df['returns'].rolling(5).std()
        df['volatility_20'] = df['returns'].rolling(20).std()

        # Volume features
        df['volume_sma'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']

        return df

    def predict_stock_price(stock_data, prediction_days=5):
        """Predict stock prices using machine learning"""
        try:
            df = create_ml_features(stock_data)
            df = df.dropna()

            if len(df) < 50:
                return None, "Insufficient data for prediction"

            # Feature columns
            feature_cols = [col for col in df.columns if col not in
                          ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']]

            # Create target variable (next day's close price)
            df['target'] = df['Close'].shift(-1)
            df = df.dropna()

            # Split data
            split_idx = int(len(df) * 0.8)
            X_train, X_test = df[feature_cols][:split_idx], df[feature_cols][split_idx:]
            y_train, y_test = df['target'][:split_idx], df['target'][split_idx:]

            # Train Ensemble of Models
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            gbr_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            ridge_model = Ridge(alpha=1.0)

            rf_model.fit(X_train, y_train)
            gbr_model.fit(X_train, y_train)
            ridge_model.fit(X_train, y_train)

            rf_preds = rf_model.predict(X_test)
            gbr_preds = gbr_model.predict(X_test)
            ridge_preds = ridge_model.predict(X_test)

            # Ensemble Prediction
            predictions = (rf_preds + gbr_preds + ridge_preds) / 3.0

            # Calculate accuracy metrics
            mae = mean_absolute_error(y_test, predictions)
            mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
            rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

            # Predict future prices
            last_features = df[feature_cols].iloc[-1:].values
            future_prices = []
            rf_future = []
            gbr_future = []
            ridge_future = []

            cur_features = last_features.copy()
            for _ in range(prediction_days):
                p_rf = rf_model.predict(cur_features.reshape(1, -1))[0]
                p_gbr = gbr_model.predict(cur_features.reshape(1, -1))[0]
                p_ridge = ridge_model.predict(cur_features.reshape(1, -1))[0]
                p_ens = (p_rf + p_gbr + p_ridge) / 3.0

                future_prices.append(p_ens)
                rf_future.append(p_rf)
                gbr_future.append(p_gbr)
                ridge_future.append(p_ridge)

            return {
                'predictions': predictions,
                'actual': y_test,
                'dates': df.index[split_idx:],
                'future_prices': future_prices,
                'rf_future': rf_future,
                'gbr_future': gbr_future,
                'ridge_future': ridge_future,
                'mae': mae,
                'mape': mape,
                'rmse': rmse,
                'feature_importance': dict(zip(feature_cols, rf_model.feature_importances_))
            }, None

        except Exception as e:
            return None, f"Prediction failed: {str(e)}"

    print("🤖 Machine learning prediction functions loaded")
    return create_ml_features, predict_stock_price

@app.cell
def __(mo):
    # Main Header and Navigation
    mo.md("""
    # 🚀 Unified Trading Analysis Platform

    **Complete NSE Stock Analysis & Trading Tools**

    Welcome to your comprehensive trading platform featuring five powerful analysis modes:
    """)
    return

@app.cell
def __(mo):
    # Navigation Tabs - Proper Navbar Layout
    navbar = mo.ui.tabs({
        "screener": "📊 Stock Screener",
        "portfolio": "💼 Portfolio Optimizer",
        "predictor": "🤖 Price Predictor",
        "montecarlo": "🎲 Monte Carlo Analysis",
        "analysis": "🔍 Manual Analysis"
    })

    navbar
    return navbar,

@app.cell
def __(mo):
    # Groq AI Assistant UI controls (Persistent across all tabs)
    ai_question = mo.ui.text_area(
        placeholder="Ask Groq AI any question based on current dashboard analysis, stock technicals, or portfolio optimization...",
        label="💬 Ask Groq AI Assistant (Active on All Tabs):",
        value=""
    )
    ask_ai_button = mo.ui.run_button(
        label="⚡ Send to Groq AI Copilot"
    )
    return ai_question, ask_ai_button

@app.cell
def __(mo, navbar):
    # Stock Screener Tab Content - Always create UI elements
    stock_count = mo.ui.number(
        start=5, stop=20, step=1, value=10,
        label="Number of stocks to screen:"
    )

    run_screener = mo.ui.run_button(
        label="🔍 Run Stock Screener"
    )

    if navbar.value == "screener":
        screener_ui = mo.md(f"""
        ## 📊 Stock Screener

        Screen the top NSE stocks for trading opportunities using technical analysis indicators.

        **Configuration:**
        {stock_count}

        {run_screener}
        """)
    else:
        screener_ui = mo.md("")

    screener_ui
    return stock_count, run_screener, screener_ui

@app.cell
def __(mo, navbar):
    # Portfolio Optimizer Tab Content - Always create UI elements
    portfolio_stocks_input = mo.ui.text_area(
        placeholder="Enter stock symbols separated by commas (e.g., RELIANCE,TCS,HDFCBANK)",
        label="Stock Symbols:",
        value="RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK"
    )

    optimization_method = mo.ui.dropdown(
        options=[
            "HRP",
            "Risk_Parity",
            "Mean_Variance",
            "CVaR"
        ],
        value="HRP",
        label="Optimization Method:"
    )

    optimize_button = mo.ui.run_button(
        label="🔧 Optimize Portfolio"
    )

    if navbar.value == "portfolio":
        portfolio_ui = mo.md(f"""
        ## 💼 Portfolio Optimizer

        Optimize your portfolio using advanced risk management techniques and multiple optimization strategies.

        **Stock Selection:**
        {portfolio_stocks_input}

        **Method:**
        {optimization_method}

        {optimize_button}
        """)
    else:
        portfolio_ui = mo.md("")

    portfolio_ui
    return portfolio_stocks_input, optimization_method, optimize_button, portfolio_ui

@app.cell
def __(mo, navbar):
    # Price Predictor Tab Content - Always create UI elements
    pred_symbol = mo.ui.text(
        placeholder="Enter stock symbol (e.g., RELIANCE)",
        label="Stock Symbol:",
        value="RELIANCE"
    )

    pred_days = mo.ui.number(
        start=1, stop=30, step=1, value=5,
        label="Prediction Days:"
    )

    predict_button = mo.ui.run_button(
        label="🔮 Predict Prices"
    )

    if navbar.value == "predictor":
        predictor_ui = mo.md(f"""
        ## 🤖 Price Predictor

        Predict future stock prices using machine learning algorithms with technical indicators.

        **Stock Selection:**
        {pred_symbol}

        **Prediction Period:**
        {pred_days}

        {predict_button}
        """)
    else:
        predictor_ui = mo.md("")

    predictor_ui
    return pred_symbol, pred_days, predict_button, predictor_ui

@app.cell
def __(mo, navbar):
    # Monte Carlo Tab Content - Always create UI elements
    mc_balance = mo.ui.number(
        start=10000, stop=1000000, step=5000, value=75000,
        label="Initial Balance (₹):"
    )

    mc_win_rate = mo.ui.number(
        start=0.1, stop=0.9, step=0.05, value=0.4,
        label="Win Rate:"
    )

    mc_reward_risk = mo.ui.number(
        start=1.0, stop=5.0, step=0.1, value=2.0,
        label="Reward:Risk Ratio:"
    )

    mc_risk_pct = mo.ui.number(
        start=0.01, stop=0.1, step=0.005, value=0.03,
        label="Risk per Trade (%):"
    )

    mc_trades = mo.ui.number(
        start=10, stop=100, step=5, value=30,
        label="Number of Trades:"
    )

    mc_sims = mo.ui.number(
        start=1000, stop=100000, step=5000, value=10000,
        label="Number of Simulations:"
    )

    run_mc = mo.ui.run_button(
        label="🎯 Run Monte Carlo Analysis"
    )

    if navbar.value == "montecarlo":
        mc_ui = mo.md(f"""
        ## 🎲 Monte Carlo Trading Analysis

        Simulate trading strategies to understand risk and reward profiles through statistical modeling.

        **Account Settings:**
        {mo.hstack([mc_balance, mc_win_rate])}

        **Risk Parameters:**
        {mo.hstack([mc_reward_risk, mc_risk_pct])}

        **Simulation Settings:**
        {mo.hstack([mc_trades, mc_sims])}

        {run_mc}
        """)
    else:
        mc_ui = mo.md("")

    mc_ui
    return mc_balance, mc_win_rate, mc_reward_risk, mc_risk_pct, mc_trades, mc_sims, run_mc, mc_ui

@app.cell
def __(mo, navbar):
    # Manual Analysis Tab Content - Always create UI elements
    manual_symbol = mo.ui.text(
        placeholder="Enter stock symbol (e.g., RELIANCE)",
        label="Stock Symbol:",
        value="RELIANCE"
    )

    manual_period = mo.ui.dropdown(
        options={
            "1mo": "1 Month",
            "3mo": "3 Months",
            "6mo": "6 Months",
            "1y": "1 Year",
            "2y": "2 Years"
        },
        value="6mo",
        label="Time Period:"
    )

    analyze_button = mo.ui.run_button(
        label="📈 Analyze Stock"
    )

    if navbar.value == "analysis":
        analysis_ui = mo.md(f"""
        ## 🔍 Manual Stock Analysis

        Deep dive analysis of a specific stock with comprehensive charts and technical metrics.

        **Stock Selection:**
        {manual_symbol}

        **Time Period:**
        {manual_period}

        {analyze_button}
        """)
    else:
        analysis_ui = mo.md("")

    analysis_ui
    return manual_symbol, manual_period, analyze_button, analysis_ui

@app.cell
def __(mo, ai_question, ask_ai_button, copilot_response):
    # Groq AI Assistant UI controls (Persistent across all tabs)
    copilot_ui = mo.vstack([
        mo.md("### 💡 Groq AI Market Copilot (Context-Aware Chat)"),
        ai_question,
        ask_ai_button,
        copilot_response if copilot_response is not None else mo.md("")
    ])

    copilot_ui
    return copilot_ui,

@app.cell
def __(
    POPULAR_STOCKS, run_screener, screen_stocks, stock_count, predictor, mo, navbar, go, px
):
    # Stock Screener Logic - Only runs when button is clicked
    screener_output = None
    screener_results_data = None

    # Only show in screener tab
    if navbar.value == "screener" and run_screener.value:
        try:
            # Download stock data
            selected_stocks = POPULAR_STOCKS[:stock_count.value]
            print(f"📥 Downloading data for {len(selected_stocks)} stocks...")

            screener_stock_data, screener_failed = predictor.parallel_download_stocks(selected_stocks)

            print(f"✅ Successfully downloaded {len(screener_stock_data)} stocks")
            if screener_failed:
                print(f"❌ Failed to download: {screener_failed}")

            # Screen stocks
            screener_results_data = screen_stocks(screener_stock_data)
            print("🔍 Stock screening completed!")

            if not screener_results_data.empty:
                # Add formatted visual badges and color cues
                formatted_df = pd.DataFrame()
                formatted_df['Symbol 📌'] = screener_results_data['Symbol']
                formatted_df['Price (₹)'] = screener_results_data['Price'].apply(lambda x: f"₹{x:,.2f}")
                formatted_df['Volume 📊'] = screener_results_data['Volume'].apply(lambda x: f"{x:,}")

                def format_rsi(rsi):
                    if rsi < 30:
                        return f"🟢 {rsi:.1f} (Oversold/Buy)"
                    elif rsi > 70:
                        return f"🔴 {rsi:.1f} (Overbought/Sell)"
                    else:
                        return f"🟡 {rsi:.1f} (Neutral)"

                formatted_df['RSI (14d) 📈'] = screener_results_data['RSI'].apply(format_rsi)
                formatted_df['MACD ⚡'] = screener_results_data['MACD'].apply(lambda x: f"{'🟢' if x > 0 else '🔴'} {x:.2f}")
                formatted_df['ATR (₹) 🛡️'] = screener_results_data['ATR'].apply(lambda x: f"₹{x:.2f}")
                formatted_df['Ann. Volatility 🌊'] = screener_results_data['Volatility'].apply(lambda x: f"{x:.1%}")

                def format_signals(sig_dict):
                    badges = []
                    for k, v in sig_dict.items():
                        color = 'green' if v in ['Oversold', 'Bullish', 'Above'] else ('red' if v in ['Overbought', 'Bearish', 'Below'] else 'orange')
                        badges.append(f"{k}: {v}")
                    return " | ".join(badges)

                formatted_df['Technical Summary 💡'] = screener_results_data['Signals'].apply(format_signals)

                # Plotly Scatter Plot: RSI vs Annualized Volatility
                fig_screen = px.scatter(
                    screener_results_data,
                    x='RSI',
                    y='Volatility',
                    size='Volume',
                    color='RSI',
                    hover_name='Symbol',
                    title='⚡ Stock Screener Matrix: RSI vs Annualized Volatility',
                    labels={'RSI': 'RSI (14d)', 'Volatility': 'Annualized Volatility'},
                    color_continuous_scale='RdYlGn_r'
                )

                # Summary card on top
                oversold_count = len(screener_results_data[screener_results_data['RSI'] < 30])
                overbought_count = len(screener_results_data[screener_results_data['RSI'] > 70])
                top_vol_stock = screener_results_data.sort_values('Volume', ascending=False).iloc[0]['Symbol']

                screener_summary_box = mo.callout(
                    mo.md(f"""
#### 📊 Market Screening Executive Summary
- ⚡ **Total Screened Stocks:** `{len(screener_results_data)}`
- 🟢 **Oversold Opportunities (RSI < 30):** `{oversold_count}`
- 🔴 **Overbought Risks (RSI > 70):** `{overbought_count}`
- 📈 **Highest Traded Volume Symbol:** `{top_vol_stock}`
"""),
                    kind="info"
                )

                screener_output = mo.vstack([
                    screener_summary_box,
                    mo.md(f"### 📊 Technical Screening Results ({len(screener_results_data)} Stocks)"),
                    mo.ui.table(formatted_df),
                    mo.ui.plotly(fig_screen)
                ])
            else:
                screener_output = mo.md("❌ No stocks passed screening criteria")

        except Exception as e:
            screener_output = mo.md(f"❌ Error in stock screener: {e}")

    # Display output if exists
    screener_output if screener_output is not None else mo.md("")
    return screener_output, screener_results_data

@app.cell
def __(
    optimize_button, optimization_method, portfolio_stocks_input,
    predictor, optimize_portfolio, calculate_portfolio_metrics, pd, mo, navbar, go, px
):
    # Portfolio Optimizer Logic
    portfolio_output = None
    portfolio_results_data = None

    if navbar.value == "portfolio" and optimize_button.value:
        try:
            # Parse stock symbols
            portfolio_symbols = [s.strip().upper() for s in portfolio_stocks_input.value.split(',')]
            print(f"📥 Optimizing portfolio with {len(portfolio_symbols)} stocks: {portfolio_symbols}")

            # Download data
            portfolio_stock_data, portfolio_failed = predictor.parallel_download_stocks(portfolio_symbols, period="1y")

            if len(portfolio_stock_data) < 2:
                portfolio_output = mo.md("❌ Need at least 2 stocks for portfolio optimization")
            else:
                # Calculate returns
                returns_data = pd.DataFrame()
                for symbol, data in portfolio_stock_data.items():
                    returns_data[symbol] = data['Close'].squeeze().pct_change()
                returns_data = returns_data.dropna()

                # Optimize
                weights, portfolio_error = optimize_portfolio(returns_data, optimization_method.value)

                if weights is not None:
                    # Calculate metrics
                    metrics = calculate_portfolio_metrics(returns_data, weights)

                    # Create weights dataframe for display
                    clean_weights = weights.values.flatten()
                    weights_df = pd.DataFrame({
                        'Stock (ℹ️ Ticker Symbol)': weights.index,
                        'Weight (ℹ️ Portfolio Allocation %)': [f"{w:.2%}" for w in clean_weights]
                    })

                    top_asset = weights.index[clean_weights.argmax()]
                    top_weight = clean_weights.max()

                    portfolio_summary_box = mo.callout(
                        mo.md(f"""
#### 💼 Portfolio Strategy Executive Summary
- 🎯 **Strategy Used:** `{optimization_method.value}`
- 📊 **Expected Annual Return:** `{metrics.get('Annual_Return', 0):.2%}`
- 🌊 **Expected Annual Volatility:** `{metrics.get('Annual_Volatility', 0):.2%}`
- ⚡ **Sharpe Ratio:** `{metrics.get('Sharpe_Ratio', 0):.2f}` | **Sortino Ratio:** `{metrics.get('Sortino_Ratio', 0):.2f}`
- 🏆 **Largest Allocation:** `{top_asset}` ({top_weight:.2%})
"""),
                        kind="success"
                    )

                    # Plot 1: Portfolio Allocation Pie Chart
                    fig_pie = px.pie(
                        names=weights.index,
                        values=clean_weights,
                        title=f"📊 Optimal Asset Allocation ({optimization_method.value})",
                        hole=0.4,
                        color_discrete_sequence=px.colors.qualitative.Bold
                    )
                    fig_pie.update_traces(textposition='inside', textinfo='percent+label')

                    # Plot 2: Cumulative Portfolio Performance vs Individual Stocks
                    portfolio_returns = returns_data.dot(weights.squeeze())
                    cum_port = (1 + portfolio_returns).cumprod()
                    fig_cum = go.Figure()
                    fig_cum.add_trace(go.Scatter(x=cum_port.index, y=cum_port.values, mode='lines', name='Optimized Portfolio', line=dict(color='#00CC96', width=3)))
                    for col in returns_data.columns:
                        cum_stock = (1 + returns_data[col]).cumprod()
                        fig_cum.add_trace(go.Scatter(x=cum_stock.index, y=cum_stock.values, mode='lines', name=col, opacity=0.4))
                    fig_cum.update_layout(title="📈 Cumulative Growth (Portfolio vs Individual Stocks)", xaxis_title="Date", yaxis_title="Growth Factor", template="plotly_white")

                    # Plot 3: Asset Correlation Heatmap
                    corr = returns_data.corr()
                    fig_corr = px.imshow(
                        corr,
                        text_auto=".2f",
                        color_continuous_scale="Viridis",
                        title="🔥 Asset Return Correlation Heatmap"
                    )

                    metrics_df = pd.DataFrame([
                        {"Metric": "Annual Return (ℹ️ Expected annualized rate of return)", "Value": f"{metrics.get('Annual_Return', 0):.2%}"},
                        {"Metric": "Annual Volatility (ℹ️ Standard deviation of portfolio returns)", "Value": f"{metrics.get('Annual_Volatility', 0):.2%}"},
                        {"Metric": "Sharpe Ratio (ℹ️ Risk-adjusted return above risk-free rate)", "Value": f"{metrics.get('Sharpe_Ratio', 0):.2f}"},
                        {"Metric": "Sortino Ratio (ℹ️ Return relative to downside risk)", "Value": f"{metrics.get('Sortino_Ratio', 0):.2f}"},
                        {"Metric": "Calmar Ratio (ℹ️ Return relative to maximum drawdown)", "Value": f"{metrics.get('Calmar_Ratio', 0):.2f}"},
                        {"Metric": "Max Drawdown (ℹ️ Peak-to-trough decline)", "Value": f"{metrics.get('Max_Drawdown', 0):.2%}"},
                        {"Metric": "VaR 95% (ℹ️ Value at Risk: Max expected loss at 95% confidence)", "Value": f"{metrics.get('VaR_95', 0):.2%}"},
                        {"Metric": "CVaR 95% (ℹ️ Conditional VaR: Expected loss beyond VaR cutoff)", "Value": f"{metrics.get('CVaR_95', 0):.2%}"},
                        {"Metric": "Skewness (ℹ️ Asymmetry of return distribution)", "Value": f"{metrics.get('Skewness', 0):.2f}"},
                        {"Metric": "Kurtosis (ℹ️ Tail risk & extreme outcome likelihood)", "Value": f"{metrics.get('Kurtosis', 0):.2f}"}
                    ])

                    portfolio_output = mo.vstack([
                        portfolio_summary_box,
                        mo.md(f"### 💼 Portfolio Optimization Results ({optimization_method.value})"),
                        mo.hstack([
                            mo.vstack([mo.md("#### ⚖️ Optimal Weights"), mo.ui.table(weights_df)]),
                            mo.vstack([mo.md("#### 📊 Key Performance Metrics"), mo.ui.table(metrics_df)])
                        ], justify="space-between"),
                        mo.ui.plotly(fig_pie),
                        mo.ui.plotly(fig_cum),
                        mo.ui.plotly(fig_corr)
                    ])

                    portfolio_results_data = {'weights': weights, 'metrics': metrics}
                else:
                    portfolio_output = mo.md(f"❌ Optimization failed: {portfolio_error}")

        except Exception as e:
            portfolio_output = mo.md(f"❌ Error in portfolio optimization: {e}")

    portfolio_output if portfolio_output is not None else mo.md("")
    return portfolio_output, portfolio_results_data

@app.cell
def __(
    predict_button, pred_symbol, pred_days, predictor, predict_stock_price, pd, mo, navbar, go, px
):
    # Price Prediction Logic
    prediction_output = None
    prediction_results_data = None

    if navbar.value == "predictor" and predict_button.value:
        try:
            pred_symbol_name = pred_symbol.value.upper()
            print(f"🔮 Predicting prices for {pred_symbol_name}...")

            # Download data
            pred_stock_data = predictor.download_single_stock_robust(pred_symbol_name, period="1y")

            if pred_stock_data is not None:
                # Make predictions
                pred_results, pred_error = predict_stock_price(pred_stock_data, pred_days.value)

                if pred_results is not None:
                    # Multi-Model breakdown table with tooltips
                    future_df = pd.DataFrame({
                        'Forecast Horizon (ℹ️ Target Day)': [f"Day {i+1}" for i in range(len(pred_results['future_prices']))],
                        'Ensemble Consensus (ℹ️ Averaged model forecast)': [f"₹{price:.2f}" for price in pred_results['future_prices']],
                        'Random Forest (ℹ️ Tree-ensemble model)': [f"₹{price:.2f}" for price in pred_results['rf_future']],
                        'Gradient Boosting (ℹ️ Sequential boosting model)': [f"₹{price:.2f}" for price in pred_results['gbr_future']],
                        'Ridge Regression (ℹ️ L2 Regularized Linear model)': [f"₹{price:.2f}" for price in pred_results['ridge_future']]
                    })

                    # Plot 1: Historical Actuals vs Model Predictions & Future Forecast
                    fig_pred = go.Figure()
                    actual = pred_results['actual']
                    preds = pred_results['predictions']
                    # Ensure dates are naive or formatted strings to avoid datetime timezone mismatch
                    str_dates = [pd.to_datetime(d).strftime('%Y-%m-%d') for d in dates]
                    last_date = pd.to_datetime(dates[-1])

                    fig_pred.add_trace(go.Scatter(x=str_dates, y=actual, mode='lines', name='Actual Price', line=dict(color='#636EFA', width=2)))
                    fig_pred.add_trace(go.Scatter(x=str_dates, y=preds, mode='lines', name='Ensemble Prediction (Validation)', line=dict(color='#EF553B', width=2, dash='dot')))

                    # Future Dates
                    future_dates = [(last_date + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(len(pred_results['future_prices']))]

                    fig_pred.add_trace(go.Scatter(x=future_dates, y=pred_results['future_prices'], mode='lines+markers', name='Future Ensemble Forecast', line=dict(color='#00CC96', width=3)))
                    fig_pred.add_trace(go.Scatter(x=future_dates, y=pred_results['rf_future'], mode='lines', name='Random Forest Forecast', line=dict(color='#AB63FA', width=1.5, dash='dash')))
                    fig_pred.add_trace(go.Scatter(x=future_dates, y=pred_results['gbr_future'], mode='lines', name='Gradient Boosting Forecast', line=dict(color='#FFA15A', width=1.5, dash='dash')))

                    fig_pred.update_layout(
                        title=f"📈 {pred_symbol_name} Price Prediction & Forecast Horizon",
                        xaxis_title="Date",
                        yaxis_title="Price (₹)",
                        template="plotly_white"
                    )

                    # Plot 2: Feature Importance Top 10
                    importances = pd.Series(pred_results['feature_importance']).sort_values(ascending=True).tail(10)
                    fig_feat = px.bar(
                        x=importances.values,
                        y=importances.index,
                        orientation='h',
                        title="🧠 Top 10 Predictive Technical Indicators (Feature Importance)",
                        labels={'x': 'Importance Weight', 'y': 'Technical Indicator'},
                        color_discrete_sequence=['#19D3F3']
                    )

                    # Executive summary card
                    first_forecast = pred_results['future_prices'][0]
                    last_forecast = pred_results['future_prices'][-1]
                    trend_dir = "📈 Upward Bullish" if last_forecast >= first_forecast else "📉 Downward Bearish"
                    pct_change = ((last_forecast - first_forecast) / first_forecast) * 100

                    prediction_summary_box = mo.callout(
                        mo.md(f"""
#### 🔮 AI Machine Learning Prediction Summary for {pred_symbol_name}
- 🤖 **Ensemble Model Trend:** `{trend_dir}` ({pct_change:+.2f}% over {pred_days.value} days)
- 🎯 **Forecast Horizon Range:** `₹{min(pred_results['future_prices']):.2f}` to `₹{max(pred_results['future_prices']):.2f}`
- 📊 **Validation Error (MAPE):** `{pred_results['mape']:.2f}%` (MAE: ₹{pred_results['mae']:.2f})
"""),
                        kind="info"
                    )

                    prediction_output = mo.vstack([
                        prediction_summary_box,
                        mo.md(f"### 🔮 Price Prediction & Multi-Model Forecast for {pred_symbol_name}"),
                        mo.hstack([
                            mo.vstack([mo.md("#### 🎯 Ensemble Accuracy Metrics"), mo.ui.table(acc_df)]),
                            mo.vstack([mo.md("#### 📅 Future Predictions Breakdown"), mo.ui.table(future_df)])
                        ], justify="space-between"),
                        mo.ui.plotly(fig_pred),
                        mo.ui.plotly(fig_feat)
                    ])

                    prediction_results_data = pred_results
                else:
                    prediction_output = mo.md(f"❌ Prediction failed: {pred_error}")
            else:
                prediction_output = mo.md(f"❌ Failed to download data for {pred_symbol_name}")

        except Exception as e:
            prediction_output = mo.md(f"❌ Error in price prediction: {e}")

    prediction_output if prediction_output is not None else mo.md("")
    return prediction_output, prediction_results_data

@app.cell
def __(
    run_mc, mc_balance, mc_win_rate, mc_reward_risk, mc_risk_pct, mc_trades, mc_sims,
    monte_carlo_simulation, analyze_mc_results, mo, navbar, go, px, pd
):
    # Monte Carlo Analysis Logic
    mc_output = None
    mc_results_data = None

    if navbar.value == "montecarlo" and run_mc.value:
        print("🎲 Running Monte Carlo simulation...")
        try:
            mc_results, mc_max_drawdowns, mc_consecutive_losses = monte_carlo_simulation(
                initial_balance=mc_balance.value,
                win_rate=mc_win_rate.value,
                reward_risk=mc_reward_risk.value,
                risk_pct=mc_risk_pct.value,
                trade_count=mc_trades.value,
                num_simulations=mc_sims.value
            )

            mc_analysis = analyze_mc_results(mc_results, mc_max_drawdowns, mc_consecutive_losses, mc_balance.value)

            # Table with tooltips
            mc_metrics_df = pd.DataFrame([
                {"Metric": "Median Return (ℹ️ 50th percentile total return)", "Value": f"{mc_analysis['median_return']:.2%}"},
                {"Metric": "Interquartile Range (ℹ️ Middle 50% spread)", "Value": f"{mc_analysis['iqr']:.2%}"},
                {"Metric": "Value at Risk 95% (ℹ️ Max expected loss at 95% confidence)", "Value": f"{mc_analysis['var_95']:.2%}"},
                {"Metric": "Conditional VaR 95% (ℹ️ Expected loss in worst 5% cases)", "Value": f"{mc_analysis['cvar_95']:.2%}"},
                {"Metric": "Median Max Drawdown (ℹ️ Median peak-to-trough drop)", "Value": f"{mc_analysis['max_dd_median']:.2%}"},
                {"Metric": "95th Percentile Max Drawdown (ℹ️ Extreme drawdown risk)", "Value": f"{mc_analysis['max_dd_95']:.2%}"},
                {"Metric": "Probability of Profit (ℹ️ % of paths ending positive)", "Value": f"{mc_analysis['prob_profit']:.1f}%"},
                {"Metric": "Max Consecutive Losses (ℹ️ Longest losing streak recorded)", "Value": f"{mc_analysis['max_consecutive_losses']}"}
            ])

            # Plot 1: Sample Equity Curves (First 100 simulations)
            fig_paths = go.Figure()
            sample_count = min(100, mc_results.shape[0])
            for i in range(sample_count):
                fig_paths.add_trace(go.Scatter(y=mc_results[i], mode='lines', opacity=0.15, showlegend=False, line=dict(color='#636EFA')))

            # Median path
            median_path = np.median(mc_results, axis=0)
            fig_paths.add_trace(go.Scatter(y=median_path, mode='lines', name='Median Equity Path', line=dict(color='#00CC96', width=3)))
            fig_paths.update_layout(title="🎯 Monte Carlo Simulation Equity Paths (Sample of 100 Runs)", xaxis_title="Trade Count", yaxis_title="Account Balance (₹)", template="plotly_white")

            # Plot 2: Drawdown Distribution Histogram
            fig_dd = px.histogram(
                x=mc_max_drawdowns,
                nbins=40,
                title="📉 Maximum Drawdown Distribution Across Simulations",
                labels={'x': 'Max Drawdown (%)'},
                color_discrete_sequence=['#EF553B']
            )

            mc_summary_box = mo.callout(
                mo.md(f"""
#### 🎲 Monte Carlo Risk Executive Summary
- 🎯 **Simulations Executed:** `{mc_sims.value:,} Runs` ({mc_trades.value} trades each)
- 📈 **Median Strategy Return:** `{mc_analysis['median_return']:.2%}`
- 🛡️ **Probability of Profit:** `{mc_analysis['prob_profit']:.1f}%`
- ⚠️ **Expected Worst-Case Loss (VaR 95%):** `{mc_analysis['var_95']:.2%}`
- 📉 **Median Max Drawdown:** `{mc_analysis['max_dd_median']:.2%}`
"""),
                kind="info"
            )

            mc_output = mo.vstack([
                mc_summary_box,
                mo.md(f"### 🎲 Monte Carlo Risk Simulation Results ({mc_sims.value:,} Runs)"),
                mo.ui.table(mc_metrics_df),
                mo.ui.plotly(fig_paths),
                mo.ui.plotly(fig_dd)
            ])

            mc_results_data = (mc_results, mc_max_drawdowns, mc_consecutive_losses)
            print("✅ Monte Carlo analysis completed!")

        except Exception as e:
            mc_output = mo.md(f"❌ Error in Monte Carlo analysis: {e}")

    mc_output if mc_output is not None else mo.md("")
    return mc_output, mc_results_data

@app.cell
def __(
    analyze_button, manual_symbol, manual_period, predictor,
    calculate_technical_indicators, mo, pd, navbar, go, make_subplots
):
    # Manual Analysis Logic
    manual_output = None
    analysis_results_data = None

    if navbar.value == "analysis" and analyze_button.value:
        try:
            analysis_symbol = manual_symbol.value.upper()
            if not analysis_symbol.endswith('.NS'):
                analysis_symbol += '.NS'

            print(f"🔍 Analyzing {analysis_symbol} for {manual_period.value}...")

            # Download data
            analysis_stock_data = predictor.download_single_stock_robust(analysis_symbol, manual_period.value)

            if analysis_stock_data is not None:
                # Calculate technical indicators
                analysis_df = calculate_technical_indicators(analysis_stock_data)
                analysis_latest = analysis_df.iloc[-1]

                # Summary table with tooltips
                summary_df = pd.DataFrame([
                    {"Metric": "Current Price (ℹ️ Latest Closing Price)", "Value": f"₹{analysis_latest['Close']:.2f}"},
                    {"Metric": "RSI 14d (ℹ️ Relative Strength Index)", "Value": f"{analysis_latest['RSI']:.1f}"},
                    {"Metric": "ADX 14d (ℹ️ Trend Strength Indicator)", "Value": f"{analysis_latest['ADX']:.1f}"},
                    {"Metric": "CCI 14d (ℹ️ Commodity Channel Index)", "Value": f"{analysis_latest['CCI']:.1f}"},
                    {"Metric": "MFI 14d (ℹ️ Money Flow Index Volume Momentum)", "Value": f"{analysis_latest['MFI']:.1f}"},
                    {"Metric": "MACD (ℹ️ Moving Average Convergence Divergence)", "Value": f"{analysis_latest['MACD']:.3f}"},
                    {"Metric": "20-day SMA (ℹ️ Simple Moving Average 20d)", "Value": f"₹{analysis_latest['SMA_20']:.2f}"},
                    {"Metric": "50-day SMA (ℹ️ Simple Moving Average 50d)", "Value": f"₹{analysis_latest['SMA_50']:.2f}"},
                    {"Metric": "ATR 14d (ℹ️ Average True Range Volatility ₹)", "Value": f"₹{analysis_latest['ATR']:.2f}"},
                    {"Metric": "Daily Volume (ℹ️ Shares Traded)", "Value": f"{analysis_latest['Volume']:,}"},
                    {"Metric": "Volatility 20d (ℹ️ Annualized Price Volatility)", "Value": f"{analysis_latest['volatility']:.1%}"}
                ])

                # Interactive Plotly Subplots
                fig_manual = make_subplots(
                    rows=3, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.03,
                    subplot_titles=(f"{analysis_symbol} Price, Moving Averages & Bollinger Bands", "Volume", "RSI (14d)"),
                    row_width=[0.2, 0.2, 0.6]
                )

                # Row 1: Candlestick + SMA + Bollinger Bands
                fig_manual.add_trace(go.Candlestick(
                    x=analysis_df.index,
                    open=analysis_df['Open'], high=analysis_df['High'],
                    low=analysis_df['Low'], close=analysis_df['Close'],
                    name='Price'
                ), row=1, col=1)

                fig_manual.add_trace(go.Scatter(x=analysis_df.index, y=analysis_df['SMA_20'], mode='lines', name='SMA 20', line=dict(color='orange', width=1.5)), row=1, col=1)
                fig_manual.add_trace(go.Scatter(x=analysis_df.index, y=analysis_df['SMA_50'], mode='lines', name='SMA 50', line=dict(color='blue', width=1.5)), row=1, col=1)
                fig_manual.add_trace(go.Scatter(x=analysis_df.index, y=analysis_df['BB_upper'], mode='lines', name='BB Upper', line=dict(color='gray', dash='dash')), row=1, col=1)
                fig_manual.add_trace(go.Scatter(x=analysis_df.index, y=analysis_df['BB_lower'], mode='lines', name='BB Lower', line=dict(color='gray', dash='dash')), row=1, col=1)

                # Row 2: Volume
                colors = ['green' if c >= o else 'red' for c, o in zip(analysis_df['Close'], analysis_df['Open'])]
                fig_manual.add_trace(go.Bar(x=analysis_df.index, y=analysis_df['Volume'], name='Volume', marker_color=colors), row=2, col=1)

                # Row 3: RSI
                fig_manual.add_trace(go.Scatter(x=analysis_df.index, y=analysis_df['RSI'], mode='lines', name='RSI 14', line=dict(color='purple', width=2)), row=3, col=1)
                fig_manual.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
                fig_manual.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

                fig_manual.update_layout(height=800, xaxis_rangeslider_visible=False, template="plotly_white")

                rsi_status = "Oversold 🟢" if analysis_latest['RSI'] < 30 else ("Overbought 🔴" if analysis_latest['RSI'] > 70 else "Neutral 🟡")
                macd_status = "Bullish 🟢" if analysis_latest['MACD'] > 0 else "Bearish 🔴"

                analysis_summary_box = mo.callout(
                    mo.md(f"""
<div style="background-color: #1e293b; border-left: 5px solid #3b82f6; padding: 20px; border-radius: 10px; margin-bottom: 20px; color: #e0e7ff;">

#### 🔍 Technical Analysis Summary for {analysis_symbol} ({manual_period.value})
- 💵 **Current Price:** <b>₹{analysis_latest['Close']:.2f}</b>
- 📈 **RSI (14d):** <b>{analysis_latest['RSI']:.1f}</b> ({rsi_status})
- ⚡ **MACD:** <b>{analysis_latest['MACD']:.3f}</b> ({macd_status})
- 🛡️ **ATR Volatility:** <b>₹{analysis_latest['ATR']:.2f}</b>
- 📊 **20-day SMA:** <b>₹{analysis_latest['SMA_20']:.2f}</b>

</div>
"""),
                    kind="info"
                )

                manual_output = mo.vstack([
                    analysis_summary_box,
                    mo.md(f"### 🔍 {analysis_symbol} Detailed Technical Analysis ({manual_period.value})"),
                    mo.ui.table(summary_df),
                    mo.ui.plotly(fig_manual)
                ])

                analysis_results_data = analysis_df
                print(f"✅ {analysis_symbol} analysis completed!")

            else:
                manual_output = mo.md(f"❌ Failed to download data for {analysis_symbol}")

        except Exception as e:
            manual_output = mo.md(f"❌ Error in manual analysis: {e}")

    manual_output if manual_output is not None else mo.md("")
    return manual_output, analysis_results_data

@app.cell
def __(
    ask_ai_button, ai_question, Groq, os, mo, api_tracker,
    screener_results_data, portfolio_results_data, prediction_results_data, analysis_results_data
):
    copilot_response = None

    if ask_ai_button.value and ai_question.value.strip():
        if api_tracker['count'] >= api_tracker['limit']:
            copilot_response = mo.md(f"""
            <div style="background-color: #3d2a1d; border-left: 5px solid #ff9800; padding: 16px; border-radius: 8px; margin-top: 15px; color: #ffe0b2;">
                <h4>⚠️ Hobby Project Rate Limit Reached!</h4>
                <p>({api_tracker['count']}/{api_tracker['limit']} API calls used). Please try again later to preserve API quota.</p>
            </div>
            """)
        else:
            try:
                groq_api_key = os.getenv("GROQ_API_KEY")
                if not groq_api_key:
                    copilot_response = mo.md("""
                    <div style="background-color: #3b1e1e; border-left: 5px solid #f44336; padding: 16px; border-radius: 8px; margin-top: 15px; color: #ffcdd2;">
                        <h4>❌ Configuration Error</h4>
                        <p><code>GROQ_API_KEY</code> not found in <code>.env</code> file.</p>
                    </div>
                    """)
                else:
                    client = Groq(api_key=groq_api_key)

                    # Gather compound context from current state
                    context_sections = []

                    if screener_results_data is not None and not screener_results_data.empty:
                        context_sections.append(f"Stock Screener Results:\n{screener_results_data[['Symbol', 'Price', 'RSI', 'MACD', 'ATR', 'Volatility']].to_string()}")

                    if portfolio_results_data is not None:
                        w_str = str(portfolio_results_data.get('weights'))
                        m_str = str(portfolio_results_data.get('metrics'))
                        context_sections.append(f"Portfolio Optimization Weights:\n{w_str}\nPerformance Metrics:\n{m_str}")

                    if prediction_results_data is not None:
                        f_prices = prediction_results_data.get('future_prices')
                        mae = prediction_results_data.get('mae')
                        context_sections.append(f"Price Predictor Multi-Model Output:\nForecast Prices: {f_prices}\nMAE: ₹{mae:.2f}")

                    if analysis_results_data is not None:
                        latest = analysis_results_data.iloc[-1]
                        context_sections.append(f"Latest Technical Analysis Indicators:\nClose: ₹{latest['Close']:.2f}, RSI: {latest['RSI']:.1f}, ADX: {latest['ADX']:.1f}, CCI: {latest['CCI']:.1f}, MFI: {latest['MFI']:.1f}, MACD: {latest['MACD']:.3f}, ATR: ₹{latest['ATR']:.2f}")

                    full_context = "\n\n".join(context_sections) if context_sections else "No active dashboard calculation context currently generated."

                    sanitized_query = ai_question.value[:500].replace("{", "(").replace("}", ")")

                    prompt = f"""You are an expert quantitative trader and technical analyst assistant.

Context from user's current trading application state:
{full_context}

User Query:
{sanitized_query}

Provide a concise, highly insightful, and actionable technical analysis answer, addressing the user query directly with numbers and technical signals. Format cleanly in Markdown with bold titles and bullet points."""

                    res = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.3,
                        max_tokens=800
                    )

                    api_tracker['count'] += 1
                    answer_text = res.choices[0].message.content

                    copilot_response = mo.vstack([
                        mo.md("### 💡 Groq AI Assistant Technical Insights"),
                        mo.callout(
                            mo.md(f"""
{answer_text}

---
⚡ *Quota Tracker:* Used `{api_tracker['count']}/{api_tracker['limit']}` hobby API calls.
"""),
                            kind="info"
                        )
                    ])

            except Exception as e:
                copilot_response = mo.callout(mo.md(f"❌ **API Error**: {e}"), kind="warn")

    return copilot_response,

@app.cell
def __(mo):
    # Footer
    mo.md("""
    ---

    ## 📚 Platform Features

    **🔧 Tools Available:**
    - **Stock Screener**: Technical analysis screening of NSE stocks
    - **Portfolio Optimizer**: Multiple optimization strategies (HRP, Risk Parity, Mean-Variance, CVaR)
    - **Price Predictor**: Machine learning-based price forecasting
    - **Monte Carlo**: Trading strategy risk simulation
    - **Manual Analysis**: Deep dive technical analysis with charts

    **📊 Data Sources:** Yahoo Finance (NSE stocks) • **🛠️ Technologies:** Python, Marimo, TA-Lib, Riskfolio-lib, Scikit-learn

    Built for NSE (National Stock Exchange) stock analysis and trading strategy development.
    """)
    return

if __name__ == "__main__":
    app.run()