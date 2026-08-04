import os
import json
import logging
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd

from trading_engine import (
    POPULAR_STOCKS, predictor, screen_stocks,
    calculate_technical_indicators, optimize_portfolio,
    predict_stock_price, run_monte_carlo, call_groq_assistant
)

app = FastAPI(
    title="Intraday Stock Targets & Technical Analysis Platform",
    description="High-performance FastAPI & Granian Trading Engine with Jinja2 UI"
)

templates = Jinja2Templates(directory="templates")

# Request Models
class ScreenerRequest(BaseModel):
    symbols: Optional[List[str]] = None

class OptimizeRequest(BaseModel):
    symbols: List[str]
    method: str = "HRP"

class PredictRequest(BaseModel):
    symbol: str
    prediction_days: int = 5

class ManualRequest(BaseModel):
    symbol: str
    period: str = "60d"

class MonteCarloRequest(BaseModel):
    capital: float = 75000.0
    winrate: float = 0.4
    rr: float = 2.0
    risk: float = 0.03

class GroqRequest(BaseModel):
    prompt: str
    context: Optional[str] = ""

# Page Views
@app.get("/", response_class=HTMLResponse)
async def index_view(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

# Security Middleware & HTTP Headers
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response

# Secured API Endpoints with Error Handling
@app.post("/api/screener")
async def api_screener(req: ScreenerRequest):
    try:
        symbols = req.symbols if req.symbols and len(req.symbols) > 0 else POPULAR_STOCKS
        symbols = [s.strip().upper() for s in symbols if s.strip()]
        if not symbols:
            symbols = POPULAR_STOCKS

        stock_data, failed = predictor.parallel_download_stocks(symbols)
        results = screen_stocks(stock_data)
        return JSONResponse({"results": results, "total": len(results), "failed": failed})
    except Exception as e:
        logging.error(f"Screener API error: {e}")
        return JSONResponse({"error": str(e)}, status_code=200)

@app.post("/api/optimize")
async def api_optimize(req: OptimizeRequest):
    try:
        symbols = [s.strip().upper() for s in req.symbols if s.strip()]
        if not symbols or len(symbols) < 2:
            symbols = POPULAR_STOCKS[:5]

        stock_data, failed = predictor.parallel_download_stocks(symbols, period="1y")

        returns_dict = {}
        for sym, data in stock_data.items():
            if data is not None and not data.empty:
                returns_dict[sym] = data['Close'].pct_change()

        if len(returns_dict) < 2:
            return JSONResponse({"error": "Failed to download sufficient stock data for optimization"}, status_code=200)

        returns_df = pd.DataFrame(returns_dict)
        res, err = optimize_portfolio(returns_df, method=req.method)
        if err:
            return JSONResponse({"error": err}, status_code=200)
        return JSONResponse(res)
    except Exception as e:
        logging.error(f"Optimize API error: {e}")
        return JSONResponse({"error": str(e)}, status_code=200)

@app.post("/api/predict")
async def api_predict(req: PredictRequest):
    try:
        sym = req.symbol.strip().upper()
        if not sym:
            sym = "RELIANCE"

        data = predictor.download_single_stock_robust(sym, period="1y")
        if data is None:
            return JSONResponse({"error": f"Failed to download data for stock {sym}"}, status_code=200)

        res, err = predict_stock_price(data, prediction_days=req.prediction_days)
        if err:
            return JSONResponse({"error": err}, status_code=200)
        return JSONResponse(res)
    except Exception as e:
        logging.error(f"Predict API error: {e}")
        return JSONResponse({"error": str(e)}, status_code=200)

@app.post("/api/manual")
async def api_manual(req: ManualRequest):
    try:
        sym = req.symbol.strip().upper()
        if not sym:
            sym = "RELIANCE"

        data = predictor.download_single_stock_robust(sym, period=req.period)
        if data is None:
            return JSONResponse({"error": f"Failed to download data for stock {sym}"}, status_code=200)

        df = calculate_technical_indicators(data)
        if df.empty:
            return JSONResponse({"error": f"Insufficient data points for stock {sym}"}, status_code=200)

        latest = df.iloc[-1]
        dates = [d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d) for d in df.index]

        candlestick_data = [
            {
                "type": "candlestick",
                "x": dates,
                "open": [round(float(v), 2) for v in df['Open']],
                "high": [round(float(v), 2) for v in df['High']],
                "low": [round(float(v), 2) for v in df['Low']],
                "close": [round(float(v), 2) for v in df['Close']],
                "name": f"{sym} OHLC"
            },
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['SMA_20']],
                "line": {"color": "#f97316", "width": 1.5},
                "name": "SMA 20"
            },
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['SMA_50']],
                "line": {"color": "#3b82f6", "width": 1.5},
                "name": "SMA 50"
            },
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['BB_upper']],
                "line": {"color": "rgba(255,255,255,0.3)", "width": 1, "dash": "dot"},
                "name": "BB Upper"
            },
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['BB_lower']],
                "line": {"color": "rgba(255,255,255,0.3)", "width": 1, "dash": "dot"},
                "name": "BB Lower"
            }
        ]

        volume_colors = ['#10b981' if c >= o else '#ef4444' for c, o in zip(df['Close'], df['Open'])]
        volume_data = [
            {
                "type": "bar",
                "x": dates,
                "y": [int(v) for v in df['Volume']],
                "marker": {"color": volume_colors},
                "name": "Volume"
            }
        ]

        rsi_data = [
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['RSI']],
                "line": {"color": "#a855f7", "width": 2},
                "name": "RSI (14)"
            }
        ]

        macd_data = [
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['MACD']],
                "line": {"color": "#10b981", "width": 1.5},
                "name": "MACD"
            },
            {
                "type": "scatter",
                "mode": "lines",
                "x": dates,
                "y": [round(float(v), 2) for v in df['MACD_signal']],
                "line": {"color": "#ef4444", "width": 1.5},
                "name": "MACD Signal"
            }
        ]

        rsi_status = "Oversold 🟢" if latest['RSI'] < 30 else ("Overbought 🔴" if latest['RSI'] > 70 else "Neutral 🟡")
        macd_status = "Bullish 🟢" if latest['MACD'] > 0 else "Bearish 🔴"

        return JSONResponse({
            "candlestick": candlestick_data,
            "volume": volume_data,
            "rsi": rsi_data,
            "macd": macd_data,
            "rsi_status": rsi_status,
            "macd_status": macd_status,
            "metrics": {
                "Close": round(float(latest['Close']), 2),
                "SMA_20": round(float(latest['SMA_20']), 2),
                "SMA_50": round(float(latest['SMA_50']), 2),
                "SMA_200": round(float(latest['SMA_200']), 2),
                "RSI": round(float(latest['RSI']), 2),
                "MACD": round(float(latest['MACD']), 2),
                "ATR": round(float(latest['ATR']), 2),
                "BB_Upper": round(float(latest['BB_upper']), 2),
                "BB_Lower": round(float(latest['BB_lower']), 2),
                "Volatility": f"{round(float(latest['volatility'])*100, 1)}%"
            }
        })
    except Exception as e:
        logging.error(f"Manual API error: {e}")
        return JSONResponse({"error": str(e)}, status_code=200)

@app.post("/api/montecarlo")
async def api_montecarlo(req: MonteCarloRequest):
    try:
        res = run_monte_carlo(
            initial_balance=req.capital,
            win_rate=req.winrate,
            reward_risk=req.rr,
            risk_pct=req.risk
        )
        return JSONResponse(res)
    except Exception as e:
        logging.error(f"Monte Carlo API error: {e}")
        return JSONResponse({"error": str(e)}, status_code=200)

@app.post("/api/groq")
async def api_groq(req: GroqRequest, request: Request):
    try:
        client_ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
        answer, err_code = call_groq_assistant(req.prompt, req.context, client_ip)

        if err_code == "QUOTA_EXCEEDED":
            return JSONResponse({"error": "QUOTA_EXCEEDED", "answer": answer}, status_code=200)

        return JSONResponse({"answer": answer})
    except Exception as e:
        logging.error(f"Groq API error: {e}")
        return JSONResponse({"answer": f"⚠️ Groq API Error: {str(e)}"}, status_code=200)
