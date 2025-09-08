# Install: pip install streamlit pandas yfinance ta-lib numpy scipy arch hurst requests beautifulsoup4 riskfolio-lib cvxpy scikit-learn networkx
import streamlit as st
import pandas as pd
import yfinance as yf
import talib
import numpy as np
import requests
from io import StringIO
from scipy.fft import fft
from arch import arch_model
from hurst import compute_Hc
import riskfolio as rp
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import networkx as nx
from datetime import datetime, timedelta
import warnings
import asyncio
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp
from functools import lru_cache
import pickle
import os
import time
from typing import List, Dict, Optional, Tuple
import logging
import threading
from queue import Queue

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


class FixedNSEPredictor:
    def __init__(self):
        self.equity_list = None
        self.cache_dir = "cache"
        self.max_workers = min(8, mp.cpu_count())
        self.processed_stocks = {}

        # Create cache directory
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

    def download_single_stock_robust(
        self, symbol: str, period: str = "60d", retries: int = 3
    ):
        """Robust single stock download with multiple retry strategies"""
        # Clean symbol
        if not symbol.endswith(".NS"):
            symbol = symbol + ".NS"

        for attempt in range(retries):
            try:
                # Strategy 1: Standard download
                ticker = yf.Ticker(symbol)
                data = ticker.history(period=period, auto_adjust=True, actions=False)

                if not data.empty and len(data) >= 10:
                    # Ensure we have the required columns
                    required_cols = ["Open", "High", "Low", "Close", "Volume"]
                    if all(col in data.columns for col in required_cols):
                        return data

                # Strategy 2: Alternative download method
                if attempt == 1:
                    data = yf.download(
                        symbol,
                        period=period,
                        progress=False,
                        show_errors=False,
                        auto_adjust=True,
                        prepost=False,
                        repair=True,
                    )
                    if not data.empty and len(data) >= 10:
                        return data

                # Strategy 3: Shorter period fallback
                if attempt == 2:
                    data = ticker.history(period="30d", auto_adjust=True, actions=False)
                    if not data.empty and len(data) >= 10:
                        return data

            except Exception as e:
                if attempt == retries - 1:
                    print(f"Failed to download {symbol}: {str(e)}")
                time.sleep(0.1 * (attempt + 1))  # Progressive delay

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
                    return symbol, None
            except Exception as e:
                return symbol, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all download tasks
            future_to_symbol = {
                executor.submit(download_worker, symbol): symbol for symbol in symbols
            }

            # Process completed downloads
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    result_symbol, data = future.result(timeout=10)
                    if data is not None:
                        results[result_symbol] = data
                    else:
                        failed_symbols.append(result_symbol)
                except Exception as e:
                    failed_symbols.append(symbol)

        return results, failed_symbols

    def fetch_equity_list_robust(self):
        """Fetch NSE stock list from EQUITY_L.csv"""
        equity_csv_path = "EQUITY_L.csv"
        if not os.path.exists(equity_csv_path):
            raise FileNotFoundError(f"{equity_csv_path} not found in workspace.")
        df = pd.read_csv(equity_csv_path)
        # Use SYMBOL column, add .NS for Yahoo Finance
        df["SYMBOL_YF"] = df["SYMBOL"].astype(str) + ".NS"
        return df

    def compute_intraday_signals(self, data: pd.DataFrame, symbol: str) -> Dict:
        """Compute comprehensive intraday trading signals with quantified reasons"""
        try:
            if len(data) < 20:
                return None

            close = data["Close"].values
            high = data["High"].values
            low = data["Low"].values
            volume = data["Volume"].values

            signals = {"symbol": symbol.replace(".NS", "")}
            reasons = []

            # 1. Volume Surge Analysis
            avg_volume_20 = np.mean(volume[-20:])
            recent_volume = volume[-1]
            volume_surge = recent_volume / avg_volume_20 if avg_volume_20 > 0 else 1
            signals["volume_surge"] = volume_surge

            if volume_surge > 2.0:
                reasons.append(
                    f"🔥 VOLUME EXPLOSION: {volume_surge:.1f}x average volume"
                )
                signals["volume_signal"] = 1.0
            elif volume_surge > 1.5:
                reasons.append(f"📈 High Volume: {volume_surge:.1f}x average")
                signals["volume_signal"] = 0.7
            else:
                signals["volume_signal"] = 0.3

            # 2. Price Volatility & ATR Analysis
            atr = (
                talib.ATR(high, low, close, 14)[-1]
                if len(close) >= 14
                else (high[-1] - low[-1])
            )
            atr_pct = (atr / close[-1]) * 100
            signals["atr_pct"] = atr_pct

            if atr_pct > 3.0:
                reasons.append(
                    f"⚡ HIGH VOLATILITY: {atr_pct:.2f}% ATR - Great for intraday swings"
                )
                signals["volatility_signal"] = 1.0
            elif atr_pct > 2.0:
                reasons.append(f"📊 Good Volatility: {atr_pct:.2f}% ATR")
                signals["volatility_signal"] = 0.7
            else:
                signals["volatility_signal"] = 0.3

            # 3. Momentum Analysis (Multiple timeframes)
            price_change_1d = (
                (close[-1] / close[-2] - 1) * 100 if len(close) >= 2 else 0
            )
            price_change_5d = (
                (close[-1] / close[-6] - 1) * 100 if len(close) >= 6 else 0
            )
            signals["momentum_1d"] = price_change_1d
            signals["momentum_5d"] = price_change_5d

            if abs(price_change_1d) > 3 or abs(price_change_5d) > 8:
                direction = "UP" if price_change_1d > 0 else "DOWN"
                reasons.append(
                    f"🚀 STRONG MOMENTUM {direction}: 1D={price_change_1d:.1f}%, 5D={price_change_5d:.1f}%"
                )
                signals["momentum_signal"] = 1.0
            elif abs(price_change_1d) > 1.5:
                reasons.append(f"📈 Momentum Present: 1D={price_change_1d:.1f}%")
                signals["momentum_signal"] = 0.6
            else:
                signals["momentum_signal"] = 0.2

            # 4. RSI Positioning
            rsi = talib.RSI(close, 14)[-1] if len(close) >= 14 else 50
            signals["rsi"] = rsi

            if 30 <= rsi <= 40:
                reasons.append(
                    f"💎 RSI OVERSOLD BOUNCE ZONE: {rsi:.1f} - Perfect for reversal trades"
                )
                signals["rsi_signal"] = 1.0
            elif 60 <= rsi <= 70:
                reasons.append(f"🎯 RSI MOMENTUM ZONE: {rsi:.1f} - Trending strength")
                signals["rsi_signal"] = 0.8
            elif 45 <= rsi <= 55:
                reasons.append(f"⚖️ RSI Neutral: {rsi:.1f}")
                signals["rsi_signal"] = 0.4
            else:
                signals["rsi_signal"] = 0.2

            # 5. MACD Signal Analysis
            macd, signal_line, hist = talib.MACD(close)
            if len(hist) > 1:
                macd_current = hist[-1]
                macd_prev = hist[-2]
                macd_crossover = macd_current > 0 and macd_prev <= 0
                macd_momentum = macd_current - macd_prev

                signals["macd_hist"] = macd_current
                signals["macd_momentum"] = macd_momentum

                if macd_crossover:
                    reasons.append(f"🔥 MACD BULLISH CROSSOVER: Fresh momentum signal!")
                    signals["macd_signal"] = 1.0
                elif macd_current > 0 and macd_momentum > 0:
                    reasons.append(f"📈 MACD Bullish: {macd_current:.4f}")
                    signals["macd_signal"] = 0.7
                elif macd_current < 0 and macd_momentum < 0:
                    reasons.append(f"📉 MACD Bearish: {macd_current:.4f}")
                    signals["macd_signal"] = 0.7  # Still good for shorting
                else:
                    signals["macd_signal"] = 0.3
            else:
                signals["macd_signal"] = 0.3

            # 6. Support/Resistance Breakout
            recent_high = np.max(high[-10:])
            recent_low = np.min(low[-10:])
            current_price = close[-1]

            breakout_up = current_price > recent_high * 0.999
            breakout_down = current_price < recent_low * 1.001

            if breakout_up:
                reasons.append(
                    f"🚀 BREAKOUT ABOVE RESISTANCE: Price={current_price:.2f} > High={recent_high:.2f}"
                )
                signals["breakout_signal"] = 1.0
            elif breakout_down:
                reasons.append(
                    f"📉 BREAKDOWN BELOW SUPPORT: Price={current_price:.2f} < Low={recent_low:.2f}"
                )
                signals["breakout_signal"] = 0.8
            else:
                signals["breakout_signal"] = 0.2

            # 7. Liquidity Analysis
            avg_value = np.mean(close[-10:] * volume[-10:])
            signals["avg_daily_value"] = avg_value

            if avg_value > 50_00_00_000:  # 50+ crore daily value
                reasons.append(
                    f"💰 EXCELLENT LIQUIDITY: ₹{avg_value/1_00_00_000:.0f}Cr daily value"
                )
                signals["liquidity_signal"] = 1.0
            elif avg_value > 10_00_00_000:  # 10+ crore
                reasons.append(
                    f"💵 Good Liquidity: ₹{avg_value/1_00_00_000:.0f}Cr daily"
                )
                signals["liquidity_signal"] = 0.7
            else:
                signals["liquidity_signal"] = 0.3

            # 8. Gap Analysis (Previous close vs Current open)
            if len(data) >= 2:
                prev_close = close[-2]
                today_open = (
                    data["Open"].iloc[-1] if "Open" in data.columns else close[-1]
                )
                gap_pct = (
                    ((today_open - prev_close) / prev_close) * 100
                    if prev_close > 0
                    else 0
                )
                signals["gap_pct"] = gap_pct

                if abs(gap_pct) > 2:
                    gap_direction = "UP" if gap_pct > 0 else "DOWN"
                    reasons.append(
                        f"⚡ GAP {gap_direction}: {gap_pct:.1f}% - High probability reversal/continuation"
                    )
                    signals["gap_signal"] = 0.8
                else:
                    signals["gap_signal"] = 0.2
            else:
                signals["gap_signal"] = 0.2

            # 9. Calculate Master Intraday Score
            weights = {
                "volume_signal": 0.25,  # Volume is king in intraday
                "volatility_signal": 0.20,  # Need movement for profit
                "momentum_signal": 0.15,  # Trend following
                "rsi_signal": 0.10,  # Entry timing
                "macd_signal": 0.10,  # Momentum confirmation
                "breakout_signal": 0.10,  # Technical levels
                "liquidity_signal": 0.05,  # Risk management
                "gap_signal": 0.05,  # Special situations
            }

            master_score = sum(signals[key] * weight for key, weight in weights.items())
            signals["intraday_score"] = master_score
            signals["reasons"] = reasons

            # Basic data for display
            signals["price"] = current_price
            signals["volume"] = recent_volume
            signals["avg_volume"] = avg_volume_20

            return signals

        except Exception as e:
            return None

    def screen_all_stocks(self):
        """Screen ALL NSE stocks for intraday opportunities"""
        # Get comprehensive stock list
        equity_df = self.fetch_equity_list_robust()
        all_symbols = equity_df["SYMBOL_YF"].tolist()

        st.write(
            f"📊 Starting comprehensive screening of {len(all_symbols)} NSE stocks..."
        )

        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Download all stocks in parallel
        batch_size = 100
        all_results = []
        failed_count = 0

        for i in range(0, len(all_symbols), batch_size):
            batch_symbols = all_symbols[i : i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(all_symbols) + batch_size - 1) // batch_size

            status_text.text(
                f"Processing batch {batch_num}/{total_batches} ({len(batch_symbols)} stocks)..."
            )

            # Download batch
            downloaded_data, failed_symbols = self.parallel_download_stocks(
                batch_symbols
            )
            failed_count += len(failed_symbols)

            # Analyze downloaded stocks
            for symbol, data in downloaded_data.items():
                signals = self.compute_intraday_signals(data, symbol)
                if signals:
                    all_results.append(signals)

            # Update progress
            progress = min((i + batch_size) / len(all_symbols), 1.0)
            progress_bar.progress(progress)

        status_text.text(
            f"✅ Completed! Analyzed {len(all_results)} stocks, {failed_count} failed downloads"
        )
        progress_bar.progress(1.0)

        # Sort by intraday score
        all_results.sort(key=lambda x: x["intraday_score"], reverse=True)

        return all_results[:15]  # Return top 15 for detailed analysis

    def build_simple_portfolio(self, symbols: List[str], lookback_days: int = 60):
        """Portfolio optimization with bleeding-edge techniques, always selects best."""
        if not symbols:
            return None, None, None

        # Add .NS if needed
        yf_symbols = [s + ".NS" if not s.endswith(".NS") else s for s in symbols]

        st.write(f"📊 Downloading data for {len(yf_symbols)} stocks...")

        # Download data
        downloaded_data, failed = self.parallel_download_stocks(
            yf_symbols, period=f"{lookback_days}d"
        )

        if len(downloaded_data) < 2:
            st.error(
                f"Could only download {len(downloaded_data)} out of {len(yf_symbols)} stocks"
            )
            return None, None, None

        st.write(f"✅ Successfully downloaded {len(downloaded_data)} stocks")

        # Create price dataframe
        price_data = {}
        for symbol, data in downloaded_data.items():
            clean_symbol = symbol.replace(".NS", "")
            price_data[clean_symbol] = data["Close"]

        # Create returns
        prices_df = pd.DataFrame(price_data).dropna()
        returns_df = prices_df.pct_change().dropna()

        if len(returns_df) < 10:
            st.error("Insufficient data for portfolio optimization")
            return None, None, None

        # Try all optimizers and pick the best Sharpe ratio
        best_weights = None
        best_sharpe = -np.inf
        best_optimizer = None
        optimizers = [
            ("Risk Parity", self._risk_parity),
            ("HRP", self._hrp),
            ("Black-Litterman", self._black_litterman),
            ("Minimum CVaR", self._min_cvar),
            ("Ledoit-Wolf", self._ledoit_wolf),
        ]
        for name, func in optimizers:
            try:
                weights = func(returns_df)
                weights = pd.Series(weights).reindex(returns_df.columns, fill_value=0)
                weights = weights / weights.sum()
                portfolio_returns = (returns_df * weights).sum(axis=1)
                sharpe = (
                    (portfolio_returns.mean() / portfolio_returns.std()) * np.sqrt(252)
                    if portfolio_returns.std() > 0
                    else 0
                )
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_weights = weights
                    best_optimizer = name
            except Exception:
                continue

        if best_weights is None:
            st.error("All optimizers failed.")
            return None, None, None

        # Store query in session state
        st.session_state["portfolio_query"] = symbols
        st.session_state["portfolio_optimizer"] = best_optimizer
        st.session_state["portfolio_weights"] = best_weights
        st.session_state["portfolio_returns_df"] = returns_df

        return best_weights, returns_df, best_optimizer

    def _risk_parity(self, returns_df):
        volatilities = returns_df.std()
        inv_vol_weights = (1 / volatilities) / (1 / volatilities).sum()
        return inv_vol_weights.to_dict()

    def _hrp(self, returns_df):
        port = rp.Portfolio(returns=returns_df)
        port.assets_stats(method_mu="hist", method_cov="hist")
        weights = port.optimization(model="HRP", rm="MV", obj="MinRisk", hist=True)
        return weights[weights > 0].to_dict()

    def _black_litterman(self, returns_df):
        port = rp.Portfolio(returns=returns_df)
        port.assets_stats(method_mu="hist", method_cov="hist")
        weights = port.optimization(model="BL", rm="MV", obj="Sharpe", hist=True)
        return weights[weights > 0].to_dict()

    def _min_cvar(self, returns_df):
        port = rp.Portfolio(returns=returns_df)
        port.assets_stats(method_mu="hist", method_cov="hist")
        weights = port.optimization(
            model="Classic", rm="CVaR", obj="MinRisk", hist=True
        )
        return weights[weights > 0].to_dict()

    def _ledoit_wolf(self, returns_df):
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf().fit(returns_df)
        cov = lw.covariance_
        mean_ret = returns_df.mean().values
        inv_cov = np.linalg.pinv(cov)
        raw_weights = inv_cov @ mean_ret
        raw_weights = np.maximum(raw_weights, 0)
        weights = raw_weights / raw_weights.sum()
        return dict(zip(returns_df.columns, weights))

    def calculate_portfolio_metrics(
        self, weights: Dict, returns_df: pd.DataFrame
    ) -> Dict:
        """Calculate portfolio metrics"""
        try:
            # Align weights with returns columns
            aligned_weights = pd.Series(weights).reindex(
                returns_df.columns, fill_value=0
            )
            aligned_weights = aligned_weights / aligned_weights.sum()  # Normalize

            portfolio_returns = (returns_df * aligned_weights).sum(axis=1)

            metrics = {
                "expected_return": portfolio_returns.mean() * 252,
                "volatility": portfolio_returns.std() * np.sqrt(252),
                "sharpe_ratio": (
                    (portfolio_returns.mean() / portfolio_returns.std()) * np.sqrt(252)
                    if portfolio_returns.std() > 0
                    else 0
                ),
                "var_95": np.percentile(portfolio_returns, 5),
            }

            # Max drawdown
            cumulative = (1 + portfolio_returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            metrics["max_drawdown"] = abs(drawdown.min())

            return metrics
        except Exception as e:
            st.error(f"Error calculating metrics: {str(e)}")
            return {}


# Streamlit App
st.set_page_config(page_title="NSE Intraday Predictor", layout="wide")
st.title("🎯 NSE Intraday Target Predictor")
st.markdown(
    "**Fixed Version:** Robust downloads, comprehensive screening, quantified reasons"
)

# Initialize predictor
if "predictor" not in st.session_state:
    st.session_state.predictor = FixedNSEPredictor()

predictor = st.session_state.predictor

# Mode selection
st.sidebar.title("Mode Selection")
mode = st.sidebar.selectbox(
    "Choose Mode:", ["Intraday Screener", "Portfolio Optimizer", "Manual Analysis"]
)

if mode == "Intraday Screener":
    st.header("🔍 Complete NSE Intraday Screener")
    st.markdown(
        "Screens 2000+ NSE stocks and gives you 5-10 top intraday targets with quantified reasons"
    )

    if st.button("🚀 Screen ALL NSE Stocks for Intraday", type="primary"):
        with st.spinner("🔍 Screening all NSE stocks... This may take 3-5 minutes..."):
            top_stocks = predictor.screen_all_stocks()

        if top_stocks:
            st.success(f"🎯 Found {len(top_stocks)} top intraday targets for tomorrow!")

            # Display top 5-10 recommendations with detailed reasons
            st.subheader("🏆 TOP INTRADAY TARGETS FOR TOMORROW")

            for i, stock in enumerate(top_stocks[:10], 1):
                score_color = (
                    "🟢"
                    if stock["intraday_score"] > 0.7
                    else "🟡" if stock["intraday_score"] > 0.5 else "🟠"
                )

                with st.expander(
                    f"{score_color} #{i} {stock['symbol']} - Score: {stock['intraday_score']:.3f} - ₹{stock['price']:.2f}",
                    expanded=(i <= 5),
                ):
                    col1, col2 = st.columns([2, 1])

                    with col1:
                        st.markdown("### 🎯 **Why Target This Stock?**")
                        for reason in stock["reasons"]:
                            st.markdown(f"• {reason}")

                        # Trading strategy suggestion
                        st.markdown("### 📈 **Suggested Strategy:**")
                        if stock["momentum_1d"] > 2:
                            st.markdown(
                                "**📈 MOMENTUM PLAY:** Buy on minor dips, ride the trend"
                            )
                        elif stock["rsi"] < 40:
                            st.markdown(
                                "**💎 REVERSAL PLAY:** Buy oversold bounce, tight stop-loss"
                            )
                        elif stock["volume_surge"] > 2:
                            st.markdown(
                                "**🔥 BREAKOUT PLAY:** Watch for continuation, volume confirmation"
                            )
                        else:
                            st.markdown(
                                "**⚖️ RANGE PLAY:** Trade between support/resistance levels"
                            )

                    with col2:
                        st.markdown("### 📊 **Key Metrics:**")
                        st.metric("Price", f"₹{stock['price']:.2f}")
                        st.metric("Volume Surge", f"{stock['volume_surge']:.1f}x")
                        st.metric("ATR %", f"{stock['atr_pct']:.2f}%")
                        st.metric("RSI", f"{stock['rsi']:.1f}")
                        st.metric("1D Momentum", f"{stock['momentum_1d']:.1f}%")

                        # Risk level
                        risk_level = (
                            "HIGH"
                            if stock["atr_pct"] > 4
                            else "MEDIUM" if stock["atr_pct"] > 2 else "LOW"
                        )
                        risk_color = (
                            "🔴"
                            if risk_level == "HIGH"
                            else "🟡" if risk_level == "MEDIUM" else "🟢"
                        )
                        st.markdown(f"**Risk Level:** {risk_color} {risk_level}")

            # Summary table
            st.subheader("📋 Quick Reference Table")
            summary_data = []
            for stock in top_stocks[:10]:
                summary_data.append(
                    {
                        "Rank": f"#{len(summary_data) + 1}",
                        "Symbol": stock["symbol"],
                        "Score": f"{stock['intraday_score']:.3f}",
                        "Price": f"₹{stock['price']:.2f}",
                        "Volume": f"{stock['volume_surge']:.1f}x",
                        "ATR%": f"{stock['atr_pct']:.2f}%",
                        "Momentum": f"{stock['momentum_1d']:.1f}%",
                        "Top Reason": (
                            stock["reasons"][0][:50] + "..."
                            if stock["reasons"]
                            else "Multiple signals"
                        ),
                    }
                )

            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # Export option
            csv = summary_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Targets as CSV",
                data=csv,
                file_name=f"intraday_targets_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

        else:
            st.error(
                "No stocks found. Please check your internet connection and try again."
            )

elif mode == "Portfolio Optimizer":
    # --- Explicit Portfolio Entry & JSON Storage ---
    from src.utils.portfolio_store import save_portfolio, load_portfolio, clear_portfolio

    st.markdown("## 💼 Explicit Portfolio Entry & Management")
    st.markdown("Enter your actual holdings and cash. This will be saved to a JSON file.")

    with st.form("portfolio_entry_form"):
        stocks_raw = st.text_area("Stocks (SYMBOL,Quantity per line)", "RELIANCE,10\nTCS,5\nINFY,8")
        cash = st.number_input("Cash Remaining (₹)", min_value=0, value=50000)
        submitted = st.form_submit_button("� Save Portfolio")

    portfolio_dict = {}
    if submitted:
        lines = [l.strip() for l in stocks_raw.splitlines() if l.strip()]
        stocks = {}
        for line in lines:
            parts = [p.strip().upper() for p in line.split(",")]
            if len(parts) == 2 and parts[0] and parts[1].isdigit():
                stocks[parts[0]] = int(parts[1])
        portfolio_dict = {"stocks": stocks, "cash": cash}
        save_portfolio(portfolio_dict)
        st.success("Portfolio saved to user_portfolio.json!")

    # Load and display saved portfolio
    saved_portfolio = load_portfolio()
    if saved_portfolio:
        st.markdown("### 📋 Saved Portfolio")
        stocks = saved_portfolio.get("stocks", {})
        cash = saved_portfolio.get("cash", 0)
        saved_df = pd.DataFrame(list(stocks.items()), columns=["Stock", "Quantity"])
        st.dataframe(saved_df, use_container_width=True, hide_index=True)
        st.info(f"Cash Remaining: ₹{cash}")
        if st.button("🗑️ Clear Portfolio JSON"):
            clear_portfolio()
            st.success("Portfolio JSON cleared.")
    else:
        st.warning("No explicit portfolio saved yet.")
    st.header("📊 Portfolio Weight Optimizer")
    st.markdown("**No filters applied** - Just optimal weights for your chosen stocks")

    col1, col2 = st.columns([3, 1])

    with col1:
        stock_input = st.text_area(
            "Enter your stocks (comma-separated, without .NS):",
            "RELIANCE,TCS,INFY,HDFC,ICICIBANK,KOTAKBANK,ITC,SBIN",
        )

    with col2:
        lookback_days = st.number_input("Lookback Days:", 30, 120, 60)
        st.info(
            "ℹ️ Your portfolio will be automatically optimized using the best technique"
        )

    if st.button("⚡ Optimize Portfolio Weights", type="primary"):
        symbols = None
        if stock_input:
            symbols = [s.strip().upper() for s in stock_input.split(",") if s.strip()]
        else:
            # Try to use saved portfolio JSON
            from src.utils.portfolio_store import load_portfolio
            saved_portfolio = load_portfolio()
            if saved_portfolio and "stocks" in saved_portfolio and saved_portfolio["stocks"]:
                symbols = list(saved_portfolio["stocks"].keys())

        if symbols:
            with st.spinner(f"� Optimizing portfolio for {len(symbols)} stocks..."):
                weights, returns_df, optimizer_used = predictor.build_simple_portfolio(
                    symbols, lookback_days
                )

            if weights is not None and returns_df is not None:
                st.success(
                    f"✅ Portfolio optimization completed using {optimizer_used}!"
                )

                # Display results
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("🎯 Optimal Portfolio Weights")

                    # Create weights dataframe
                    weights_df = pd.DataFrame(
                        {"Stock": weights.index, "Weight": weights.values}
                    )
                    weights_df["Weight %"] = (weights_df["Weight"] * 100).round(2)
                    weights_df = weights_df.sort_values("Weight %", ascending=False)
                    weights_df["Amount (₹1L)"] = (
                        (weights_df["Weight"] * 100000).round(0).astype(int)
                    )

                    st.dataframe(weights_df, use_container_width=True, hide_index=True)

                    # Visualization
                    st.bar_chart(weights_df.set_index("Stock")["Weight %"])

                with col2:
                    st.subheader("📈 Portfolio Metrics")

                    # Calculate metrics
                    metrics = predictor.calculate_portfolio_metrics(weights, returns_df)

                    if metrics:
                        col2a, col2b = st.columns(2)

                        with col2a:
                            st.metric(
                                "Expected Return",
                                f"{metrics.get('expected_return', 0)*100:.1f}% p.a.",
                            )
                            st.metric(
                                "Volatility",
                                f"{metrics.get('volatility', 0)*100:.1f}% p.a.",
                            )
                            st.metric(
                                "Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}"
                            )

                        with col2b:
                            st.metric(
                                "Max Drawdown",
                                f"{metrics.get('max_drawdown', 0)*100:.1f}%",
                            )
                            st.metric(
                                "VaR (95%)", f"{metrics.get('var_95', 0)*100:.1f}%"
                            )

                            # Risk grade
                            sharpe = metrics.get("sharpe_ratio", 0)
                            grade = (
                                "A+"
                                if sharpe > 1.5
                                else (
                                    "A"
                                    if sharpe > 1.0
                                    else "B" if sharpe > 0.5 else "C"
                                )
                            )
                            st.metric("Portfolio Grade", grade)

                # Individual stock analysis & actionable suggestions
                st.subheader("🔍 Individual Stock Analysis & Suggestions")

                individual_metrics = []
                for stock in weights.index:
                    if stock in returns_df.columns:
                        stock_returns = returns_df[stock]
                        metrics_data = {
                            "Stock": stock,
                            "Weight %": f"{weights[stock]*100:.1f}%",
                            "Annual Return %": f"{stock_returns.mean()*252*100:.1f}%",
                            "Volatility %": f"{stock_returns.std()*np.sqrt(252)*100:.1f}%",
                            "Sharpe Ratio": (
                                f"{(stock_returns.mean()/stock_returns.std())*np.sqrt(252):.2f}"
                                if stock_returns.std() > 0
                                else "0.00"
                            ),
                        }
                        individual_metrics.append(metrics_data)

                if individual_metrics:
                    individual_df = pd.DataFrame(individual_metrics)
                    st.dataframe(
                        individual_df, use_container_width=True, hide_index=True
                    )

                    # Actionable suggestions
                    st.markdown("### 🧠 Portfolio Suggestions:")

                    # Convert 'Weight %' and 'Sharpe Ratio' to float safely
                    def percent_to_float(series):
                        return series.astype(str).str.replace("%", "").astype(float)

                    weight_float = percent_to_float(individual_df["Weight %"])
                    sharpe_float = percent_to_float(individual_df["Sharpe Ratio"])

                    low_weight = individual_df[weight_float < 5]
                    low_sharpe = individual_df[sharpe_float < 0.5]
                    high_weight = individual_df[weight_float > 15]
                    high_sharpe = individual_df[sharpe_float > 1.0]

                    if not low_weight.empty:
                        st.warning(
                            f"Consider removing or reducing: {', '.join(low_weight['Stock'])}"
                        )
                    if not low_sharpe.empty:
                        st.warning(
                            f"Low Sharpe stocks: {', '.join(low_sharpe['Stock'])}"
                        )
                    if not high_weight.empty:
                        st.info(
                            f"Consider investing more in: {', '.join(high_weight['Stock'])}"
                        )
                    if not high_sharpe.empty:
                        st.info(
                            f"High Sharpe stocks: {', '.join(high_sharpe['Stock'])}"
                        )

                # Store current portfolio in session state
                st.session_state["current_portfolio"] = weights_df.set_index("Stock")[
                    "Weight %"
                ].to_dict()
                st.markdown(
                    "#### 💾 Your current portfolio has been saved and can be retrieved anytime."
                )
            else:
                st.error(
                    "❌ Portfolio optimization failed. Please check your stock symbols and try again."
                )
        else:
            st.error("Please enter stock symbols or save your portfolio first.")

elif mode == "Manual Analysis":
    st.header("🔧 Manual Stock Analysis")
    st.markdown("Deep dive analysis of specific stocks")

    manual_input = st.text_input("Enter stocks (comma-separated):", "RELIANCE,TCS,INFY")

    if st.button("📈 Analyze Stocks") and manual_input:
        symbols = [s.strip().upper() for s in manual_input.split(",")]
        yf_symbols = [s + ".NS" for s in symbols]

        with st.spinner(f"📊 Analyzing {len(symbols)} stocks..."):
            downloaded_data, failed = predictor.parallel_download_stocks(yf_symbols)

        if downloaded_data:
            st.success(f"✅ Successfully analyzed {len(downloaded_data)} stocks")

            results = []
            for symbol, data in downloaded_data.items():
                signals = predictor.compute_intraday_signals(data, symbol)
                if signals:
                    results.append(signals)

            if results:
                # Sort by intraday score
                results.sort(key=lambda x: x["intraday_score"], reverse=True)

                # Summary table
                st.subheader("📊 Analysis Summary")
                summary_data = []
                for stock in results:
                    summary_data.append(
                        {
                            "Symbol": stock["symbol"],
                            "Score": f"{stock['intraday_score']:.3f}",
                            "Price": f"₹{stock['price']:.2f}",
                            "Volume Surge": f"{stock['volume_surge']:.1f}x",
                            "ATR %": f"{stock['atr_pct']:.2f}%",
                            "RSI": f"{stock['rsi']:.1f}",
                            "Momentum": f"{stock['momentum_1d']:.1f}%",
                        }
                    )

                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

                # Detailed analysis for each stock
                st.subheader("🔍 Detailed Analysis")

                for stock in results:
                    with st.expander(
                        f"📈 {stock['symbol']} - Score: {stock['intraday_score']:.3f}"
                    ):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("**💡 Trading Signals:**")
                            for reason in stock["reasons"]:
                                st.markdown(f"• {reason}")

                        with col2:
                            st.markdown("**📊 Key Metrics:**")
                            col2a, col2b = st.columns(2)

                            with col2a:
                                st.metric("Price", f"₹{stock['price']:.2f}")
                                st.metric(
                                    "Volume Surge", f"{stock['volume_surge']:.1f}x"
                                )
                                st.metric("ATR %", f"{stock['atr_pct']:.2f}%")

                            with col2b:
                                st.metric("RSI", f"{stock['rsi']:.1f}")
                                st.metric("1D Move", f"{stock['momentum_1d']:.1f}%")
                                st.metric("5D Move", f"{stock['momentum_5d']:.1f}%")

        if failed:
            st.warning(
                f"⚠️ Could not download data for: {', '.join([s.replace('.NS', '') for s in failed])}"
            )

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.markdown("**🔧 System Status:**")
st.sidebar.markdown(f"• Max Workers: {predictor.max_workers}")
st.sidebar.markdown("• Fixed yfinance downloads")
st.sidebar.markdown("• No filters in portfolio mode")
st.sidebar.markdown("• Quantified intraday reasons")

# Footer
st.markdown("---")
st.markdown(
    """
**📋 Key Features:**
- ✅ **Fixed Downloads:** Robust yfinance implementation with retries
- ✅ **Complete Screening:** Processes 2000+ NSE stocks
- ✅ **Quantified Reasons:** Clear metrics for each recommendation
- ✅ **No Portfolio Filters:** Uses ALL your chosen stocks
- ✅ **Parallel Processing:** Optimized for speed

**⚠️ Disclaimer:** This tool is for educational purposes only. Always do your own research before trading.
"""
)
