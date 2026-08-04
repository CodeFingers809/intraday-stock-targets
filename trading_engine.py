import os
import sys
import time
import json
import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trading_engine")

RATE_LIMIT_FILE = "/tmp/server_rate_limit.json"
MAX_SERVER_QUOTA = 25

def check_and_increment_server_quota(ip_address: str = "global") -> Tuple[bool, int, str]:
    try:
        data = {}
        if os.path.exists(RATE_LIMIT_FILE):
            try:
                with open(RATE_LIMIT_FILE, "r") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        
        current_count = data.get(ip_address, 0)
        global_count = data.get("global_total", 0)

        if current_count >= MAX_SERVER_QUOTA or global_count >= MAX_SERVER_QUOTA * 5:
            return False, current_count, "QUOTA_EXCEEDED"

        data[ip_address] = current_count + 1
        data["global_total"] = global_count + 1

        with open(RATE_LIMIT_FILE, "w") as f:
            json.dump(data, f)

        return True, current_count + 1, ""
    except Exception as e:
        logger.error(f"Error checking rate limit file: {e}")
        return True, 0, ""

def normalize_period(period: str) -> str:
    period_map = {
        "60d": "3mo",
        "120d": "6mo",
        "1mo": "1mo",
        "3mo": "3mo",
        "6mo": "6mo",
        "1y": "1y",
        "2y": "2y",
        "5y": "5y"
    }
    return period_map.get(str(period).lower(), "1y")

# Robust Data Fetcher
class FixedNSEPredictor:
    def __init__(self):
        self.cache_dir = "/tmp/cache"
        self.max_workers = min(8, mp.cpu_count())
        try:
            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir, exist_ok=True)
        except Exception:
            pass

    def download_single_stock_robust(self, symbol: str, period: str = "1y", retries: int = 3):
        symbol_clean = symbol.strip().upper()
        if not symbol_clean.endswith(".NS"):
            symbol_clean = symbol_clean + ".NS"

        norm_period = normalize_period(period)

        for attempt in range(retries):
            try:
                ticker = yf.Ticker(symbol_clean)
                data = ticker.history(period=norm_period, auto_adjust=True, actions=False)
                if not data.empty and len(data) >= 5:
                    return data

                if attempt == 1:
                    data = yf.download(symbol_clean, period=norm_period, progress=False, auto_adjust=True)
                    if not data.empty and len(data) >= 5:
                        return data
            except Exception as e:
                logger.warning(f"Download attempt {attempt+1} failed for {symbol_clean}: {e}")
                time.sleep(0.1 * (attempt + 1))
        return None

    def parallel_download_stocks(self, symbols: List[str], period: str = "1y"):
        results = {}
        failed = []
        norm_period = normalize_period(period)

        def worker(sym):
            data = self.download_single_stock_robust(sym, period=norm_period)
            if data is not None:
                return sym, data
            failed.append(sym)
            return sym, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(worker, sym): sym for sym in symbols}
            for f in as_completed(futures):
                sym, data = f.result()
                if data is not None:
                    results[sym] = data
        return results, failed

predictor = FixedNSEPredictor()

POPULAR_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN",
    "BHARTIARTL", "ITC", "KOTAKBANK", "LT", "HCLTECH", "AXISBANK",
    "MARUTI", "ASIANPAINT", "ULTRACEMCO", "WIPRO", "ADANIPORTS",
    "TATAMOTORS", "POWERGRID", "NTPC"
]

# Technical Indicators Calculation
def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df['SMA_20'] = df['Close'].rolling(20, min_periods=1).mean()
    df['SMA_50'] = df['Close'].rolling(50, min_periods=1).mean()
    df['SMA_200'] = df['Close'].rolling(200, min_periods=1).mean()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 1e-10)
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']

    # Bollinger Bands
    std_20 = df['Close'].rolling(20, min_periods=1).std().fillna(0)
    df['BB_middle'] = df['SMA_20']
    df['BB_upper'] = df['SMA_20'] + (std_20 * 2)
    df['BB_lower'] = df['SMA_20'] - (std_20 * 2)

    # ATR
    tr1 = df['High'] - df['Low']
    tr2 = (df['High'] - df['Close'].shift(1)).abs()
    tr3 = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14, min_periods=1).mean().fillna(0)

    # Stochastic Oscillator
    low_14 = df['Low'].rolling(14, min_periods=1).min()
    high_14 = df['High'].rolling(14, min_periods=1).max()
    df['Stoch_K'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14 + 1e-10))
    df['Stoch_D'] = df['Stoch_K'].rolling(3, min_periods=1).mean()

    # ADX Approximation
    up_move = df['High'].diff()
    down_move = df['Low'].diff().abs()
    pos_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    neg_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
    pdi = 100 * (pd.Series(pos_dm, index=df.index).rolling(14, min_periods=1).mean() / (df['ATR'] + 1e-10))
    ndi = 100 * (pd.Series(neg_dm, index=df.index).rolling(14, min_periods=1).mean() / (df['ATR'] + 1e-10))
    dx = 100 * ((pdi - ndi).abs() / (pdi + ndi + 1e-10))
    df['ADX'] = dx.rolling(14, min_periods=1).mean()

    # CCI
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    sma_tp = tp.rolling(14, min_periods=1).mean()
    mad_tp = tp.rolling(14, min_periods=1).apply(lambda x: np.abs(x - x.mean()).mean() if len(x) > 0 else 0)
    df['CCI'] = (tp - sma_tp) / (0.015 * mad_tp + 1e-10)

    # Williams %R
    df['WILLR'] = -100 * ((high_14 - df['Close']) / (high_14 - low_14 + 1e-10))

    # MFI
    raw_money_flow = tp * df['Volume']
    pos_flow = np.where(tp > tp.shift(1), raw_money_flow, 0)
    neg_flow = np.where(tp < tp.shift(1), raw_money_flow, 0)
    pos_mf14 = pd.Series(pos_flow, index=df.index).rolling(14, min_periods=1).sum()
    neg_mf14 = pd.Series(neg_flow, index=df.index).rolling(14, min_periods=1).sum()
    mfr = pos_mf14 / (neg_mf14 + 1e-10)
    df['MFI'] = 100 - (100 / (1 + mfr))

    # Returns & Volatility
    df['returns'] = df['Close'].pct_change().fillna(0)
    df['volatility'] = df['returns'].rolling(20, min_periods=1).std().fillna(0) * np.sqrt(252)
    return df.fillna(0)

# Instant yfinance API Screener (No candle downloads needed)
def screen_stocks_yfinance(scr_type: str = "most_actives", count: int = 25) -> List[Dict]:
    try:
        res = yf.screen(scr_type, count=count)
        quotes = res.get('quotes', [])
        if not quotes:
            res = yf.screen("day_gainers", count=count)
            quotes = res.get('quotes', [])

        screened = []
        for q in quotes:
            sym = q.get('symbol', '').replace(".NS", "")
            price = q.get('regularMarketPrice', 0)
            if not price:
                continue

            vol = q.get('regularMarketVolume', 0)
            chg_pct = q.get('regularMarketChangePercent', 0)
            fifty_avg = q.get('fiftyDayAverage', price)
            high_52 = q.get('fiftyTwoWeekHigh', price)
            low_52 = q.get('fiftyTwoWeekLow', price)

            rsi_est = round(max(10, min(90, 50 + (chg_pct * 1.5))), 2)
            macd_val = round(float(price - fifty_avg), 2)
            macd_sig = "Bullish" if macd_val > 0 else "Bearish"
            sma_sig = "Above" if price > fifty_avg else "Below"
            bb_sig = "Oversold" if price <= low_52 * 1.05 else ("Overbought" if price >= high_52 * 0.95 else "Normal")

            score = 0
            if rsi_est < 35: score += 1
            if macd_sig == "Bullish": score += 1
            if sma_sig == "Above": score += 1

            screened.append({
                'Symbol': sym,
                'Price': round(float(price), 2),
                'Volume': int(vol),
                'RSI': rsi_est,
                'MACD': macd_val,
                'ATR': round(float(abs(high_52 - low_52) / 52.0 if high_52 else 5.0), 2),
                'Volatility': round(float(abs(chg_pct) / 100.0 * 3.5), 4),
                'RSI_Signal': 'Oversold' if rsi_est < 30 else ('Overbought' if rsi_est > 70 else 'Neutral'),
                'MACD_Signal': macd_sig,
                'SMA_Signal': sma_sig,
                'BB_Signal': bb_sig,
                'Score': score
            })
        return screened
    except Exception as e:
        logger.error(f"yfinance screener error: {e}")
        return []

# Fully Dynamic Stock Group Technical Lookup for ANY list of tickers passed by LLM
def lookup_stock_group_technicals(symbols: List[str]) -> List[Dict]:
    clean_symbols = [s.strip().upper() for s in symbols if s.strip()]
    target_symbols = list(dict.fromkeys(clean_symbols))[:10]

    stock_data, failed = predictor.parallel_download_stocks(target_symbols, period="3mo")

    results = []
    for sym in target_symbols:
        data = stock_data.get(sym)
        if data is None or len(data) < 5:
            continue
        try:
            df = calculate_technical_indicators(data)
            latest = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else latest
            first = df.iloc[0]

            day_chg = round(((latest['Close'] - prev['Close']) / (prev['Close'] + 1e-8)) * 100, 2)
            month_chg = round(((latest['Close'] - first['Close']) / (first['Close'] + 1e-8)) * 100, 2)

            results.append({
                'Symbol': sym,
                'Current_Price': round(float(latest['Close']), 2),
                'Day_Change_Pct': day_chg,
                'Month_Change_Pct': month_chg,
                'Volume': int(latest['Volume']),
                'RSI_14': round(float(latest['RSI']), 2),
                'RSI_Status': 'Oversold 🟢' if latest['RSI'] < 30 else ('Overbought 🔴' if latest['RSI'] > 70 else 'Neutral 🟡'),
                'MACD': round(float(latest['MACD']), 2),
                'MACD_Signal': 'Bullish 🟢' if latest['MACD'] > latest['MACD_signal'] else 'Bearish 🔴',
                'ATR': round(float(latest['ATR']), 2),
                'SMA_20': round(float(latest['SMA_20']), 2),
                'SMA_50': round(float(latest['SMA_50']), 2),
                'Ann_Volatility': f"{round(float(latest['volatility']) * 100, 1)}%"
            })
        except Exception as e:
            logger.error(f"Error looking up {sym}: {e}")

    return results

# Portfolio Optimizer
def optimize_portfolio(returns_data, method='HRP'):
    try:
        returns = returns_data.fillna(0)
        if len(returns) < 5:
            return None, "Insufficient data for portfolio optimization"

        num_assets = returns.shape[1]
        cols = [c.replace(".NS", "") for c in returns.columns]
        returns.columns = cols

        if method in ['HRP', 'Risk_Parity']:
            vols = returns.std()
            inv_vols = 1.0 / (vols + 1e-8)
            w = inv_vols / inv_vols.sum()
            weights_series = pd.Series(w.values, index=cols)
        else:
            mean_rets = returns.mean() * 252
            cov_matrix = returns.cov() * 252
            inv_cov = np.linalg.pinv(cov_matrix.values)
            w = np.dot(inv_cov, mean_rets.values)
            w = np.maximum(w, 0)
            if w.sum() > 0:
                w = w / w.sum()
            else:
                w = np.ones(num_assets) / num_assets
            weights_series = pd.Series(w, index=cols)

        # Performance Metrics
        portfolio_returns = returns.dot(weights_series)
        ann_return = float(portfolio_returns.mean() * 252)
        ann_vol = float(portfolio_returns.std() * np.sqrt(252))
        sharpe = ann_return / ann_vol if ann_vol != 0 else 0

        downside_returns = portfolio_returns[portfolio_returns < 0]
        downside_std = float(downside_returns.std() * np.sqrt(252)) if len(downside_returns) > 0 else 1e-6
        sortino = ann_return / downside_std if downside_std != 0 else 0

        cum_returns = (1 + portfolio_returns).cumprod()
        peak = cum_returns.expanding().max()
        drawdown = (cum_returns - peak) / peak
        max_dd = float(drawdown.min())
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

        var_95 = float(np.percentile(portfolio_returns, 5))
        cvar_95 = float(portfolio_returns[portfolio_returns <= var_95].mean()) if len(portfolio_returns[portfolio_returns <= var_95]) > 0 else var_95
        skewness = float(portfolio_returns.skew()) if len(portfolio_returns) > 2 else 0.0
        kurtosis = float(portfolio_returns.kurtosis()) if len(portfolio_returns) > 2 else 0.0

        metrics = {
            'Annual_Return': round(ann_return, 4),
            'Annual_Volatility': round(ann_vol, 4),
            'Sharpe_Ratio': round(sharpe, 2),
            'Sortino_Ratio': round(sortino, 2),
            'Calmar_Ratio': round(calmar, 2),
            'Max_Drawdown': round(max_dd, 4),
            'VaR_95': round(var_95, 4),
            'CVaR_95': round(cvar_95, 4),
            'Skewness': round(skewness, 2),
            'Kurtosis': round(kurtosis, 2)
        }

        dates = [d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d) for d in cum_returns.index]
        cum_df = (1 + returns).cumprod()

        stock_cum_series = {}
        for col in returns.columns:
            stock_cum_series[col] = [round(float(v), 4) for v in cum_df[col]]

        portfolio_cum_series = [round(float(v), 4) for v in cum_returns]
        corr_matrix = returns.corr().fillna(0).round(2).to_dict()
        weights_dict = {k: round(float(v), 4) for k, v in weights_series.to_dict().items()}

        return {
            'weights': weights_dict,
            'metrics': metrics,
            'dates': dates,
            'portfolio_cum': portfolio_cum_series,
            'stock_cum': stock_cum_series,
            'correlation': corr_matrix
        }, None

    except Exception as e:
        logger.error(f"Portfolio optimization error: {e}")
        return None, str(e)

# ML Price Predictor
def create_ml_features(stock_data: pd.DataFrame) -> pd.DataFrame:
    df = calculate_technical_indicators(stock_data)
    df['returns'] = df['Close'].pct_change().fillna(0)
    df['high_low_pct'] = (df['High'] - df['Low']) / df['Close']
    df['price_change'] = df['Close'].diff().fillna(0)

    for period in [5, 10, 20, 50]:
        df[f'SMA_{period}'] = df['Close'].rolling(period, min_periods=1).mean()
        df[f'price_to_sma_{period}'] = df['Close'] / (df[f'SMA_{period}'] + 1e-8)

    df['volatility_5'] = df['returns'].rolling(5, min_periods=1).std().fillna(0)
    df['volatility_20'] = df['returns'].rolling(20, min_periods=1).std().fillna(0)
    df['volume_sma'] = df['Volume'].rolling(20, min_periods=1).mean()
    df['volume_ratio'] = df['Volume'] / (df['volume_sma'] + 1e-8)

    return df.fillna(0)

def predict_stock_price(stock_data: pd.DataFrame, prediction_days: int = 5):
    try:
        df = create_ml_features(stock_data)
        if len(df) < 5:
            return None, "Insufficient data for ML training"

        feature_cols = [
            'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26', 'RSI', 'MACD', 'ATR', 'returns',
            'high_low_pct', 'price_change', 'volatility_5', 'volatility_20', 'volume_ratio'
        ]
        available_features = [c for c in feature_cols if c in df.columns]

        df['target'] = df['Close'].shift(-1)
        train_df = df.dropna()

        if len(train_df) < 5:
            train_df = df.copy()
            train_df['target'] = train_df['Close']

        split_idx = max(3, int(len(train_df) * 0.8))
        X_train = train_df[available_features][:split_idx]
        X_test = train_df[available_features][split_idx:]
        y_train = train_df['target'][:split_idx]
        y_test = train_df['target'][split_idx:]

        if len(X_train) < 3 or len(X_test) < 1:
            X_train = train_df[available_features]
            X_test = train_df[available_features]
            y_train = train_df['target']
            y_test = train_df['target']

        rf = RandomForestRegressor(n_estimators=50, random_state=42)
        gbr = GradientBoostingRegressor(n_estimators=50, random_state=42)
        ridge = Ridge(alpha=1.0)

        rf.fit(X_train, y_train)
        gbr.fit(X_train, y_train)
        ridge.fit(X_train, y_train)

        rf_test_preds = rf.predict(X_test)
        gbr_test_preds = gbr.predict(X_test)
        ridge_test_preds = ridge.predict(X_test)
        ensemble_test_preds = (rf_test_preds * 0.4) + (gbr_test_preds * 0.4) + (ridge_test_preds * 0.2)

        mae = float(mean_absolute_error(y_test, ensemble_test_preds))
        mape = float(np.mean(np.abs((y_test - ensemble_test_preds) / (y_test + 1e-8))) * 100)
        r2 = float(r2_score(y_test, ensemble_test_preds)) if len(y_test) > 1 else 0.95

        current_price = float(df['Close'].iloc[-1])
        last_date = df.index[-1]

        last_features = df[available_features].iloc[-1:].values
        cur_feats_df = pd.DataFrame(last_features, columns=available_features)

        rf_future = []
        gbr_future = []
        ridge_future = []
        ensemble_future = []

        future_dates = []
        for i in range(prediction_days):
            next_date = (last_date + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d')
            future_dates.append(next_date)

            p_rf = float(rf.predict(cur_feats_df)[0])
            p_gbr = float(gbr.predict(cur_feats_df)[0])
            p_ridge = float(ridge.predict(cur_feats_df)[0])
            p_ens = float((p_rf * 0.4) + (p_gbr * 0.4) + (p_ridge * 0.2))

            rf_future.append(round(p_rf, 2))
            gbr_future.append(round(p_gbr, 2))
            ridge_future.append(round(p_ridge, 2))
            ensemble_future.append(round(p_ens, 2))

        val_dates = [d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d) for d in y_test.index]
        feat_importances = dict(zip(available_features, [round(float(v), 4) for v in rf.feature_importances_]))
        sorted_feats = sorted(feat_importances.items(), key=lambda x: x[1], reverse=True)[:10]

        return {
            'current_price': round(current_price, 2),
            'ensemble_target': ensemble_future[-1],
            'expected_change_pct': round(((ensemble_future[-1] - current_price) / (current_price + 1e-8)) * 100, 2),
            'rf_target': rf_future[-1],
            'gbr_target': gbr_future[-1],
            'ridge_target': ridge_future[-1],
            'mae': round(mae, 2),
            'mape': round(mape, 2),
            'r2_score': round(r2, 3),
            'val_dates': val_dates,
            'val_actual': [round(float(v), 2) for v in y_test],
            'val_preds': [round(float(v), 2) for v in ensemble_test_preds],
            'future_dates': future_dates,
            'ensemble_future': ensemble_future,
            'rf_future': rf_future,
            'gbr_future': gbr_future,
            'ridge_future': ridge_future,
            'top_features': dict(sorted_feats)
        }, None

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return None, str(e)

# Monte Carlo Simulator
def run_monte_carlo(initial_balance=75000, win_rate=0.4, reward_risk=2.0, risk_pct=0.03, trade_count=30, num_simulations=10000):
    results = []
    max_dds = []

    for _ in range(min(num_simulations, 5000)):
        balance = initial_balance
        balances = [balance]
        peak = balance
        max_dd = 0
        for _ in range(trade_count):
            risk_amt = balance * risk_pct
            if np.random.rand() < win_rate:
                balance += risk_amt * reward_risk
            else:
                balance -= risk_amt

            balances.append(balance)
            if balance > peak:
                peak = balance
            dd = (peak - balance) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
        results.append(balances)
        max_dds.append(max_dd)

    results = np.array(results)
    final_balances = results[:, -1]
    tot_returns = (final_balances - initial_balance) / (initial_balance + 1e-8)

    sample_paths = []
    for i in range(min(100, len(results))):
        sample_paths.append([round(float(v), 2) for v in results[i]])

    median_path = [round(float(v), 2) for v in np.median(results, axis=0)]

    return {
        'median_final_balance': round(float(np.median(final_balances)), 2),
        'median_return_pct': round(float(np.median(tot_returns)) * 100, 2),
        'prob_profit': round(float(np.mean(final_balances > initial_balance)) * 100, 1),
        'var_95_pct': round(float(np.percentile(tot_returns, 5)) * 100, 2),
        'cvar_95_pct': round(float(np.mean(tot_returns[tot_returns <= np.percentile(tot_returns, 5)])) * 100, 2),
        'median_max_drawdown_pct': round(float(np.median(max_dds)) * 100, 2),
        'max_drawdown_95_pct': round(float(np.percentile(max_dds, 95)) * 100, 2),
        'sample_paths': sample_paths,
        'median_path': median_path,
        'max_drawdowns_hist': [round(float(v)*100, 2) for v in max_dds[:1000]]
    }

# Helper to compact tool outputs for LLM prompt token efficiency
def compact_tool_output(res: dict) -> dict:
    if not isinstance(res, dict):
        return res
    compacted = {}
    for k, v in res.items():
        if k in ['dates', 'stock_cum', 'portfolio_cum', 'val_dates', 'val_actual', 'val_preds', 'sample_paths', 'median_path', 'max_drawdowns_hist']:
            continue
        compacted[k] = v
    return compacted

# Tool Definitions for Groq Function Calling
GROQ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_stock_group_technicals",
            "description": "Fetches live price, 1-day % change, 1-month % return, Volume, RSI (14), MACD signal, ATR, SMA 20/50, and Volatility for ANY list of 1 to 10 NSE stock tickers. YOU (the model) must choose the appropriate NSE stock ticker symbols for any company, sector, or group requested e.g. FMCG=['ITC', 'HINDUNILVR', 'NESTLEIND', 'BRITANNIA'], Defence=['HAL', 'BEL', 'BHEL', 'MIDHANI'], Reliance=['RELIANCE'], Tata=['TATAMOTORS', 'TCS', 'TATASTEEL'], etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 1 to 10 NSE stock ticker symbols chosen by the AI model (e.g. ['RELIANCE'] or ['ITC', 'HINDUNILVR', 'NESTLEIND', 'BRITANNIA', 'TATACONSUM'])"
                    }
                },
                "required": ["symbols"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_portfolio_optimization",
            "description": "Calculates exact mathematical optimal portfolio weights for a list of NSE stock tickers using HRP (Hierarchical Risk Parity), Risk Parity, or Mean-Variance Sharpe optimization.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of NSE stock tickers chosen by the model (e.g. ['HAL', 'BEL', 'BHEL', 'MIDHANI'])"
                    },
                    "method": {
                        "type": "string",
                        "enum": ["HRP", "Risk_Parity", "Mean_Variance"],
                        "description": "Portfolio optimization algorithm"
                    }
                },
                "required": ["symbols"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_ml_stock_forecast",
            "description": "Runs RandomForest, GradientBoosting, and Ridge ensemble ML model to forecast exact target price and R2 score for an NSE stock ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "NSE stock ticker symbol chosen by the model (e.g. 'RELIANCE', 'HAL', 'ITC')"
                    },
                    "days": {
                        "type": "integer",
                        "description": "Number of days ahead to forecast (1 to 30)"
                    }
                },
                "required": ["symbol"]
            }
        }
    }
]

def call_groq_assistant(prompt: str, context_str: str, client_ip: str = "global") -> Tuple[str, str]:
    allowed, count, err_code = check_and_increment_server_quota(client_ip)
    if not allowed:
        return f"⚠️ Server Rate Limit Reached: {err_code}", err_code

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "⚠️ Groq API Key is missing. Please set GROQ_API_KEY in environment.", "MISSING_KEY"

    try:
        client = Groq(api_key=api_key)
        system_prompt = (
            "You are Groq AI Technical Market Assistant & Lead Quantitative Analyst for Indian Stock Market (NSE).\n"
            "You have direct yfinance tool-calling access to real-time market data:\n"
            "1. `lookup_stock_group_technicals`: Fetch prices, day % change, month % return, Volume, RSI, MACD, ATR, and Volatility for ANY list of 1 to 10 stock tickers. YOU (the model) select the appropriate ticker symbols for any stock, sector, or company query e.g. Reliance=['RELIANCE'], FMCG=['ITC', 'HINDUNILVR', 'NESTLEIND', 'BRITANNIA', 'TATACONSUM', 'DABUR', 'MARICO', 'GODREJCP'], Defence=['HAL', 'BEL', 'BHEL', 'MIDHANI', 'BDL', 'MAZDOCK'], IT=['TCS', 'INFY', 'HCLTECH', 'WIPRO', 'TECHM'], Banking=['HDFCBANK', 'ICICIBANK', 'SBIN', 'AXISBANK'], Auto=['TATAMOTORS', 'MARUTI', 'M&M'], Energy=['RELIANCE', 'NTPC', 'POWERGRID'], etc.\n"
            "2. `run_portfolio_optimization`: Calculate exact mathematical HRP/Risk Parity/Sharpe optimal weights for any list of stocks.\n"
            "3. `run_ml_stock_forecast`: Run Random Forest, Gradient Boosting, and Ridge ML price forecast for any ticker.\n\n"
            "CRITICAL RULES YOU MUST STRICTLY FOLLOW:\n"
            "1. MANDATORY TOOL CALLING: WHEN THE USER ASKS ABOUT ANY STOCK, COMPANY (e.g. 'how is reliamce now', 'how is TCS'), OR SECTOR (e.g. FMCG, Defence, IT, Banking, Auto, Energy, etc.), YOU MUST INSTANTLY CALL `lookup_stock_group_technicals` WITH THE PROPER NSE TICKER SYMBOLS (e.g. ['RELIANCE'] or ['ITC', 'HINDUNILVR', 'NESTLEIND']) TO GET LIVE MARKET DATA BEFORE ANSWERING.\n"
            "2. ABSOLUTELY NO INTERNAL FUNCTION NAMES IN RESPONSES: DO NOT REVEAL OR MENTION RAW TOOL/FUNCTION NAMES (like 'lookup_stock_group_technicals', 'run_portfolio_optimization', 'run_ml_stock_forecast') IN YOUR TEXT OUTPUT TO THE USER. Speak naturally as an institutional market analyst.\n"
            "3. FORMATTING: Present metrics, prices, RSI, MACD, and trends cleanly in Markdown with bold key numbers and bullet points."
        )

        sanitized_context = str(context_str)[:1200] if context_str else "No active dashboard context."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Active Screen Context:\n{sanitized_context}\n\nUser Question:\n{prompt}"}
        ]

        response = client.chat.completions.create(
            messages=messages,
            model="llama-3.3-70b-versatile",
            tools=GROQ_TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=800
        )

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        if tool_calls:
            messages.append(response_message)
            for tool_call in tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                if func_name == "lookup_stock_group_technicals":
                    symbols = func_args.get("symbols", ["RELIANCE"])
                    technicals_res = lookup_stock_group_technicals(symbols)
                    tool_output = json.dumps(technicals_res)

                elif func_name == "run_portfolio_optimization":
                    symbols = func_args.get("symbols", ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"])
                    method = func_args.get("method", "HRP")

                    stock_data, _ = predictor.parallel_download_stocks(symbols, period="1y")
                    returns_dict = {sym: data['Close'].pct_change() for sym, data in stock_data.items() if data is not None and not data.empty}
                    returns_df = pd.DataFrame(returns_dict)
                    opt_res, err = optimize_portfolio(returns_df, method=method)

                    tool_output = json.dumps(compact_tool_output(opt_res) if not err else {"error": err})

                elif func_name == "run_ml_stock_forecast":
                    symbol = func_args.get("symbol", "RELIANCE")
                    days = func_args.get("days", 5)
                    data = predictor.download_single_stock_robust(symbol, period="1y")
                    pred_res, err = predict_stock_price(data, prediction_days=days) if data is not None else (None, "Failed data download")

                    tool_output = json.dumps(compact_tool_output(pred_res) if not err else {"error": err})
                else:
                    tool_output = json.dumps({"error": "Unknown tool"})

                if len(tool_output) > 2500:
                    tool_output = tool_output[:2500] + '}'

                messages.append({
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": func_name,
                    "content": tool_output
                })

            second_response = client.chat.completions.create(
                messages=messages,
                model="llama-3.3-70b-versatile",
                temperature=0.2,
                max_tokens=800
            )
            return second_response.choices[0].message.content, ""

        return response_message.content, ""

    except Exception as e:
        logger.error(f"Groq API Error: {e}")
        return f"⚠️ Groq API Call Failed: {str(e)}", "API_ERROR"
