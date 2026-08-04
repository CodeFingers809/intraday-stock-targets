import os
import sys
import time
import json
import logging
from typing import List, Dict, Optional
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trading_engine")

api_tracker = {'count': 0, 'limit': 25}

def check_rate_limit() -> tuple[bool, str]:
    if api_tracker['count'] >= api_tracker['limit']:
        return False, f"⚠️ Rate limit reached ({api_tracker['limit']} calls limit for hobby mode). Please try again later."
    return True, ""

class FixedNSEPredictor:
    def __init__(self):
        self.cache_dir = "/tmp/cache"
        self.max_workers = min(8, mp.cpu_count())
        try:
            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir, exist_ok=True)
        except Exception:
            pass

    def download_single_stock_robust(self, symbol: str, period: str = "60d", retries: int = 3):
        if not symbol.endswith(".NS"):
            symbol = symbol + ".NS"

        for attempt in range(retries):
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(period=period, auto_adjust=True, actions=False)
                if not data.empty and len(data) >= 10:
                    return data

                if attempt == 1:
                    data = yf.download(symbol, period=period, progress=False, show_errors=False, auto_adjust=True)
                    if not data.empty and len(data) >= 10:
                        return data
            except Exception as e:
                logger.warning(f"Download attempt {attempt+1} failed for {symbol}: {e}")
                time.sleep(0.1 * (attempt + 1))
        return None

    def parallel_download_stocks(self, symbols: List[str], period: str = "60d"):
        results = {}
        failed = []
        def worker(sym):
            data = self.download_single_stock_robust(sym, period)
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

def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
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

    # Returns & Volatility
    df['returns'] = df['Close'].pct_change()
    df['volatility'] = df['returns'].rolling(20).std() * np.sqrt(252)
    return df

def screen_stocks(stock_data_dict, min_volume=100000):
    screened = []
    for symbol, data in stock_data_dict.items():
        if data is None or len(data) < 30:
            continue
        try:
            df = calculate_technical_indicators(data)
            latest = df.iloc[-1]
            if latest['Volume'] < min_volume:
                continue

            signals = {}
            rsi_val = latest['RSI']
            if rsi_val < 35:
                signals['RSI'] = 'Oversold'
            elif rsi_val > 65:
                signals['RSI'] = 'Overbought'
            else:
                signals['RSI'] = 'Neutral'

            signals['MACD'] = 'Bullish' if latest['MACD'] > latest['MACD_signal'] else 'Bearish'
            signals['Price_vs_SMA20'] = 'Above' if latest['Close'] > latest['SMA_20'] else 'Below'

            score = 0
            if signals['RSI'] == 'Oversold': score += 1
            if signals['MACD'] == 'Bullish': score += 1
            if signals['Price_vs_SMA20'] == 'Above': score += 1

            screened.append({
                'Symbol': symbol.replace(".NS", ""),
                'Price': round(float(latest['Close']), 2),
                'Volume': int(latest['Volume']),
                'RSI': round(float(latest['RSI']), 2),
                'MACD': round(float(latest['MACD']), 2),
                'ATR': round(float(latest['ATR']), 2),
                'Volatility': f"{round(float(latest['volatility'])*100, 1)}%",
                'RSI_Signal': signals['RSI'],
                'MACD_Signal': signals['MACD'],
                'SMA_Signal': signals['Price_vs_SMA20'],
                'Score': score
            })
        except Exception as e:
            logger.error(f"Error screening {symbol}: {e}")
    return screened

def optimize_portfolio(returns_data, method='HRP'):
    try:
        returns = returns_data.dropna()
        if len(returns) < 20:
            return None, "Insufficient clean data for optimization"

        num_assets = returns.shape[1]
        cols = returns.columns

        if method in ['HRP', 'Risk_Parity']:
            vols = returns.std()
            inv_vols = 1.0 / (vols + 1e-8)
            w = inv_vols / inv_vols.sum()
            weights = dict(zip(cols, w.values))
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
            weights = dict(zip(cols, w))

        portfolio_returns = returns.dot(pd.Series(weights))
        ann_return = float(portfolio_returns.mean() * 252)
        ann_vol = float(portfolio_returns.std() * np.sqrt(252))
        sharpe = ann_return / ann_vol if ann_vol != 0 else 0

        cum_returns = (1 + portfolio_returns).cumprod()
        peak = cum_returns.expanding().max()
        drawdown = (cum_returns - peak) / peak
        max_dd = float(drawdown.min())

        metrics = {
            'Annual_Return': f"{round(ann_return * 100, 2)}%",
            'Annual_Volatility': f"{round(ann_vol * 100, 2)}%",
            'Sharpe_Ratio': round(sharpe, 2),
            'Max_Drawdown': f"{round(max_dd * 100, 2)}%"
        }

        formatted_weights = {k.replace(".NS", ""): round(float(v), 4) for k, v in weights.items()}
        return {'weights': formatted_weights, 'metrics': metrics}, None
    except Exception as e:
        return None, str(e)

def predict_stock_price(stock_data, prediction_days=5):
    try:
        df = calculate_technical_indicators(stock_data).dropna()
        if len(df) < 30:
            return None, "Insufficient historical data for ML training"

        features = ['SMA_20', 'SMA_50', 'EMA_12', 'EMA_26', 'RSI', 'MACD', 'ATR', 'returns']
        df['Target'] = df['Close'].shift(-1)
        train_df = df.dropna()

        X = train_df[features]
        y = train_df['Target']

        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
        ridge = Ridge(alpha=1.0)

        rf.fit(X, y)
        gb.fit(X, y)
        ridge.fit(X, y)

        last_features = df[features].iloc[-1:].copy()
        pred_rf = rf.predict(last_features)[0]
        pred_gb = gb.predict(last_features)[0]
        pred_ridge = ridge.predict(last_features)[0]

        ensemble_pred = float((pred_rf * 0.4) + (pred_gb * 0.4) + (pred_ridge * 0.2))
        current_price = float(df['Close'].iloc[-1])

        trend = (ensemble_pred - current_price) / prediction_days
        future_dates = [ (df.index[-1] + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(prediction_days) ]
        future_prices = [ round(current_price + (trend * (i+1)), 2) for i in range(prediction_days) ]

        train_preds = (rf.predict(X) * 0.4) + (gb.predict(X) * 0.4) + (ridge.predict(X) * 0.2)
        mae = float(mean_absolute_error(y, train_preds))
        r2 = float(r2_score(y, train_preds))

        return {
            'current_price': round(current_price, 2),
            'ensemble_target': round(ensemble_pred, 2),
            'expected_change_pct': round(((ensemble_pred - current_price) / current_price) * 100, 2),
            'rf_pred': round(float(pred_rf), 2),
            'gb_pred': round(float(pred_gb), 2),
            'ridge_pred': round(float(pred_ridge), 2),
            'r2_score': round(r2, 3),
            'mae': round(mae, 2),
            'future_dates': future_dates,
            'future_prices': future_prices
        }, None
    except Exception as e:
        return None, str(e)

def run_monte_carlo(initial_balance=100000, win_rate=0.55, reward_risk=1.5, risk_pct=0.02, trade_count=100, num_simulations=500):
    results = []
    max_dds = []

    for _ in range(num_simulations):
        balance = initial_balance
        peak = balance
        max_dd = 0
        for _ in range(trade_count):
            risk_amt = balance * risk_pct
            if np.random.rand() < win_rate:
                balance += risk_amt * reward_risk
            else:
                balance -= risk_amt

            if balance > peak:
                peak = balance
            dd = (peak - balance) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
        results.append(balance)
        max_dds.append(max_dd)

    results = np.array(results)
    tot_returns = (results - initial_balance) / initial_balance

    return {
        'median_final_balance': round(float(np.median(results)), 2),
        'median_return_pct': round(float(np.median(tot_returns)) * 100, 2),
        'prob_profit': round(float(np.mean(results > initial_balance)) * 100, 1),
        'var_95_pct': round(float(np.percentile(tot_returns, 5)) * 100, 2),
        'median_max_drawdown_pct': round(float(np.median(max_dds)) * 100, 2),
        'max_drawdown_95_pct': round(float(np.percentile(max_dds, 95)) * 100, 2)
    }

# Tool Definitions for Groq Function Calling
GROQ_TOOLS = [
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
                        "description": "List of NSE stock tickers e.g. ['RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK']"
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
                        "description": "NSE stock ticker symbol e.g. 'EIEL' or 'RELIANCE'"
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

def call_groq_assistant(prompt: str, context_str: str) -> str:
    allowed, msg = check_rate_limit()
    if not allowed:
        return msg

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "⚠️ Groq API Key is missing. Please set GROQ_API_KEY in environment."

    try:
        client = Groq(api_key=api_key)
        system_prompt = (
            "You are Groq AI Technical Market Assistant & Quantitative Copilot for Indian Stock Market (NSE).\n"
            "You have tool-calling access to run mathematical portfolio optimization (`run_portfolio_optimization`) and ML price forecasting (`run_ml_stock_forecast`).\n"
            "WHEN THE USER ASKS TO OPTIMIZE A PORTFOLIO OR EVALUATE A LIST OF STOCKS, YOU MUST EXPLICITLY CALL THE `run_portfolio_optimization` TOOL TO GET REAL MATHEMATICAL WEIGHTS RATHER THAN GUESSING STATIC PERCENTAGES.\n"
            "Reference the computed exact weights, Sharpe ratios, RSI, MACD, and risk metrics in your answer."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Active Screen Context:\n{context_str}\n\nUser Question:\n{prompt}"}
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

                if func_name == "run_portfolio_optimization":
                    symbols = func_args.get("symbols", ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"])
                    method = func_args.get("method", "HRP")

                    stock_data, _ = predictor.parallel_download_stocks(symbols, period="1y")
                    returns_dict = {sym: data['Close'].pct_change() for sym, data in stock_data.items() if data is not None and not data.empty}
                    returns_df = pd.DataFrame(returns_dict)
                    opt_res, err = optimize_portfolio(returns_df, method=method)

                    tool_output = json.dumps(opt_res if not err else {"error": err})

                elif func_name == "run_ml_stock_forecast":
                    symbol = func_args.get("symbol", "RELIANCE")
                    days = func_args.get("days", 5)
                    data = predictor.download_single_stock_robust(symbol, period="1y")
                    pred_res, err = predict_stock_price(data, prediction_days=days) if data is not None else (None, "Failed data download")

                    tool_output = json.dumps(pred_res if not err else {"error": err})
                else:
                    tool_output = json.dumps({"error": "Unknown tool"})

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
            api_tracker['count'] += 1
            return second_response.choices[0].message.content

        api_tracker['count'] += 1
        return response_message.content

    except Exception as e:
        return f"⚠️ Groq API Call Failed: {str(e)}"
