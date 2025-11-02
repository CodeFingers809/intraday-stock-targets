# Unified Trading Analysis Platform
import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full")

@app.cell
def __():
    import numpy as np
    import pandas as pd
    import yfinance as yf
    import talib
    import matplotlib.pyplot as plt
    import plotly.graph_objs as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    import seaborn as sns
    from scipy import stats
    from scipy.fft import fft
    from arch import arch_model
    from hurst import compute_Hc
    import riskfolio as rp
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import TimeSeriesSplit
    import networkx as nx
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

    warnings.filterwarnings("ignore")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    plt.style.use('default')

    print("🚀 Unified Trading Analysis Platform Loaded")
    return (
        np, pd, yf, talib, plt, go, px, make_subplots, sns, stats, fft,
        arch_model, compute_Hc, rp, StandardScaler, RobustScaler,
        KMeans, RandomForestRegressor, GradientBoostingRegressor, Ridge,
        mean_absolute_error, mean_squared_error, r2_score, TimeSeriesSplit,
        nx, datetime, timedelta, warnings, ThreadPoolExecutor, as_completed,
        mp, lru_cache, os, time, List, Dict, Optional, Tuple, logging, json, mo
    )

@app.cell
def __(List, ThreadPoolExecutor, as_completed, mp, os, pd, time, yf):
    class FixedNSEPredictor:
        def __init__(self):
            self.equity_list = None
            self.cache_dir = "cache"
            self.max_workers = min(8, mp.cpu_count())
            self.processed_stocks = {}

            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir)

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
        """Calculate comprehensive technical indicators"""
        df = data.copy()

        # Price-based indicators
        df['SMA_20'] = talib.SMA(df['Close'], timeperiod=20)
        df['SMA_50'] = talib.SMA(df['Close'], timeperiod=50)
        df['EMA_12'] = talib.EMA(df['Close'], timeperiod=12)
        df['EMA_26'] = talib.EMA(df['Close'], timeperiod=26)

        # Momentum indicators
        df['RSI'] = talib.RSI(df['Close'], timeperiod=14)
        df['MACD'], df['MACD_signal'], df['MACD_hist'] = talib.MACD(df['Close'])
        df['Stoch_K'], df['Stoch_D'] = talib.STOCH(df['High'], df['Low'], df['Close'])

        # Volatility indicators
        df['BB_upper'], df['BB_middle'], df['BB_lower'] = talib.BBANDS(df['Close'])
        df['ATR'] = talib.ATR(df['High'], df['Low'], df['Close'], timeperiod=14)

        # Volume indicators
        df['OBV'] = talib.OBV(df['Close'], df['Volume'])
        df['AD'] = talib.AD(df['High'], df['Low'], df['Close'], df['Volume'])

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
        """Portfolio optimization using multiple strategies"""
        try:
            # Clean returns data
            returns = returns_data.dropna()
            if len(returns) < 30:
                return None, "Insufficient data for optimization"

            # Create portfolio object
            port = rp.Portfolio(returns=returns)

            if method == 'HRP':
                # Hierarchical Risk Parity
                port.assets_stats(method_mu='hist', method_cov='hist')
                weights = port.optimization(model='HRP', rm='MV', rf=0.04)
            elif method == 'Risk_Parity':
                # Risk Parity
                port.assets_stats(method_mu='hist', method_cov='hist')
                weights = port.rp_optimization(model='SLSQP', rm='MV', rf=0.04)
            elif method == 'Mean_Variance':
                # Mean-Variance Optimization
                port.assets_stats(method_mu='hist', method_cov='hist')
                weights = port.optimization(model='Classic', rm='MV', obj='Sharpe', rf=0.04)
            elif method == 'CVaR':
                # CVaR Optimization
                port.assets_stats(method_mu='hist', method_cov='hist')
                weights = port.optimization(model='Classic', rm='CVaR', obj='Sharpe', rf=0.04)
            else:
                return None, f"Unknown method: {method}"

            return weights, None

        except Exception as e:
            return None, f"Optimization failed: {str(e)}"

    def calculate_portfolio_metrics(returns, weights):
        """Calculate portfolio performance metrics"""
        try:
            portfolio_returns = (returns * weights.T).sum(axis=1)

            metrics = {
                'Annual_Return': portfolio_returns.mean() * 252,
                'Annual_Volatility': portfolio_returns.std() * np.sqrt(252),
                'Sharpe_Ratio': (portfolio_returns.mean() * 252) / (portfolio_returns.std() * np.sqrt(252)),
                'Max_Drawdown': (portfolio_returns.cumsum() - portfolio_returns.cumsum().expanding().max()).min(),
                'VaR_95': np.percentile(portfolio_returns, 5),
                'CVaR_95': portfolio_returns[portfolio_returns <= np.percentile(portfolio_returns, 5)].mean()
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
def __(RandomForestRegressor, mean_absolute_error, np, pd, talib):
    def create_ml_features(stock_data):
        """Create machine learning features for stock prediction"""
        df = stock_data.copy()

        # Technical indicators
        df['RSI'] = talib.RSI(df['Close'])
        df['MACD'], _, _ = talib.MACD(df['Close'])
        df['BB_upper'], df['BB_middle'], df['BB_lower'] = talib.BBANDS(df['Close'])
        df['ATR'] = talib.ATR(df['High'], df['Low'], df['Close'])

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

            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            # Make predictions
            predictions = model.predict(X_test)

            # Calculate accuracy
            mae = mean_absolute_error(y_test, predictions)
            mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100

            # Predict future prices
            last_features = df[feature_cols].iloc[-1:].values
            future_prices = []

            for _ in range(prediction_days):
                next_price = model.predict(last_features.reshape(1, -1))[0]
                future_prices.append(next_price)

            return {
                'predictions': predictions,
                'actual': y_test,
                'future_prices': future_prices,
                'mae': mae,
                'mape': mape,
                'feature_importance': dict(zip(feature_cols, model.feature_importances_))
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
        options={
            "HRP": "Hierarchical Risk Parity",
            "Risk_Parity": "Risk Parity",
            "Mean_Variance": "Mean-Variance",
            "CVaR": "CVaR Optimization"
        },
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
def __(
    POPULAR_STOCKS, run_screener, screen_stocks, stock_count, predictor, mo, navbar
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
                screener_output = mo.md(f"""
                ### 📊 Screening Results

                Found **{len(screener_results_data)}** stocks meeting criteria:

                {mo.ui.table(screener_results_data[['Symbol', 'Price', 'RSI', 'MACD', 'ATR', 'Volatility']])}
                """)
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
    predictor, optimize_portfolio, calculate_portfolio_metrics, pd, mo, navbar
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
                    returns_data[symbol] = data['Close'].pct_change().dropna()

                # Optimize
                weights, portfolio_error = optimize_portfolio(returns_data, optimization_method.value)

                if weights is not None:
                    # Calculate metrics
                    metrics = calculate_portfolio_metrics(returns_data, weights)

                    # Create weights dataframe for display
                    weights_df = pd.DataFrame({
                        'Stock': weights.index,
                        'Weight': [f"{w:.2%}" for w in weights.values.flatten()]
                    })

                    portfolio_output = mo.md(f"""
                    ### 💼 Portfolio Optimization Results

                    **Method:** {optimization_method.value}

                    **Optimal Weights:**
                    {mo.ui.table(weights_df)}

                    **Performance Metrics:**
                    - Annual Return: {metrics.get('Annual_Return', 0):.2%}
                    - Annual Volatility: {metrics.get('Annual_Volatility', 0):.2%}
                    - Sharpe Ratio: {metrics.get('Sharpe_Ratio', 0):.2f}
                    - Max Drawdown: {metrics.get('Max_Drawdown', 0):.2%}
                    - VaR (95%): {metrics.get('VaR_95', 0):.2%}
                    """)

                    portfolio_results_data = {'weights': weights, 'metrics': metrics}
                else:
                    portfolio_output = mo.md(f"❌ Optimization failed: {portfolio_error}")

        except Exception as e:
            portfolio_output = mo.md(f"❌ Error in portfolio optimization: {e}")

    portfolio_output if portfolio_output is not None else mo.md("")
    return portfolio_output, portfolio_results_data

@app.cell
def __(
    predict_button, pred_symbol, pred_days, predictor, predict_stock_price, pd, mo, navbar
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
                    # Create future prices dataframe
                    future_df = pd.DataFrame({
                        'Day': [f"Day {i+1}" for i in range(len(pred_results['future_prices']))],
                        'Predicted Price': [f"₹{price:.2f}" for price in pred_results['future_prices']]
                    })

                    prediction_output = mo.md(f"""
                    ### 🔮 Price Prediction Results for {pred_symbol_name}

                    **Model Accuracy:**
                    - Mean Absolute Error: ₹{pred_results['mae']:.2f}
                    - Mean Absolute Percentage Error: {pred_results['mape']:.1f}%

                    **Future Predictions ({pred_days.value} days):**
                    {mo.ui.table(future_df)}
                    """)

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
    monte_carlo_simulation, analyze_mc_results, mo, navbar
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

            mc_output = mo.md(f"""
            ### 🎲 Monte Carlo Analysis Results

            **Parameters:** Balance=₹{mc_balance.value:,}, Win Rate={mc_win_rate.value:.0%}, R:R={mc_reward_risk.value}, Risk={mc_risk_pct.value:.1%}

            **Results:**
            - Median Return: {mc_analysis['median_return']:.2%}
            - VaR (95%): {mc_analysis['var_95']:.2%}
            - CVaR (95%): {mc_analysis['cvar_95']:.2%}
            - Max Drawdown (Median): {mc_analysis['max_dd_median']:.2%}
            - Max Drawdown (95%): {mc_analysis['max_dd_95']:.2%}
            - Probability of Profit: {mc_analysis['prob_profit']:.1f}%
            - Max Consecutive Losses: {mc_analysis['max_consecutive_losses']}
            """)

            mc_results_data = (mc_results, mc_max_drawdowns, mc_consecutive_losses)
            print("✅ Monte Carlo analysis completed!")

        except Exception as e:
            mc_output = mo.md(f"❌ Error in Monte Carlo analysis: {e}")

    mc_output if mc_output is not None else mo.md("")
    return mc_output, mc_results_data

@app.cell
def __(
    analyze_button, manual_symbol, manual_period, predictor,
    calculate_technical_indicators, mo, pd, navbar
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

                # Create summary dataframe
                summary_df = pd.DataFrame({
                    'Metric': ['Current Price', 'RSI', 'MACD', '20-day SMA', 'ATR', 'Daily Volume', 'Volatility (20d)'],
                    'Value': [f"₹{analysis_latest['Close']:.2f}", f"{analysis_latest['RSI']:.1f}", f"{analysis_latest['MACD']:.3f}",
                             f"₹{analysis_latest['SMA_20']:.2f}", f"{analysis_latest['ATR']:.2f}", f"{analysis_latest['Volume']:,}",
                             f"{analysis_latest['volatility']:.1%}"]
                })

                manual_output = mo.md(f"""
                ### 🔍 {analysis_symbol} Analysis Summary ({manual_period.value})

                {mo.ui.table(summary_df)}

                *Charts will be displayed in the console/plots section*
                """)

                analysis_results_data = analysis_df
                print(f"✅ {analysis_symbol} analysis completed!")

            else:
                manual_output = mo.md(f"❌ Failed to download data for {analysis_symbol}")

        except Exception as e:
            manual_output = mo.md(f"❌ Error in manual analysis: {e}")

    manual_output if manual_output is not None else mo.md("")
    return manual_output, analysis_results_data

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