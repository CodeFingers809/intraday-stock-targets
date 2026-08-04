import os
import json
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Optional

from trading_engine import (
    POPULAR_STOCKS, predictor, screen_stocks,
    calculate_technical_indicators, optimize_portfolio,
    predict_stock_price, run_monte_carlo, call_groq_assistant,
    api_tracker
)

app = FastAPI(
    title="Intraday Stock Targets & Technical Analysis Platform",
    description="High-performance FastAPI & Granian Trading Engine with Jinja2 UI"
)

templates = Jinja2Templates(directory="templates")

# Request Models
class ScreenerRequest(BaseModel):
    symbols: List[str]
    min_volume: int = 100000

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
    capital: float = 100000.0
    winrate: float = 0.55
    rr: float = 1.5
    risk: float = 0.02

class GroqRequest(BaseModel):
    prompt: str
    context: Optional[str] = ""

# Page Views
@app.get("/", response_class=HTMLResponse)
async def index_view(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"tracker": api_tracker}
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

# Secured API Endpoints
@app.post("/api/screener")
async def api_screener(req: ScreenerRequest):
    symbols = [s.strip().upper() for s in req.symbols if s.strip()]
    if not symbols:
        symbols = POPULAR_STOCKS[:10]
    stock_data, _ = predictor.parallel_download_stocks(symbols)
    results = screen_stocks(stock_data, min_volume=req.min_volume)
    return JSONResponse({"results": results})

@app.post("/api/optimize")
async def api_optimize(req: OptimizeRequest):
    symbols = [s.strip().upper() for s in req.symbols if s.strip()]
    if not symbols:
        symbols = POPULAR_STOCKS[:5]
    stock_data, _ = predictor.parallel_download_stocks(symbols, period="1y")
    
    returns_dict = {}
    for sym, data in stock_data.items():
        if data is not None and not data.empty:
            returns_dict[sym] = data['Close'].pct_change()
            
    import pandas as pd
    returns_df = pd.DataFrame(returns_dict)
    
    res, err = optimize_portfolio(returns_df, method=req.method)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    return JSONResponse(res)

@app.post("/api/predict")
async def api_predict(req: PredictRequest):
    sym = req.symbol.strip().upper()
    data = predictor.download_single_stock_robust(sym, period="1y")
    if data is None:
        return JSONResponse({"error": f"Failed to download data for {sym}"}, status_code=400)
    
    res, err = predict_stock_price(data, prediction_days=req.prediction_days)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    return JSONResponse(res)

@app.post("/api/manual")
async def api_manual(req: ManualRequest):
    sym = req.symbol.strip().upper()
    data = predictor.download_single_stock_robust(sym, period=req.period)
    if data is None:
        return JSONResponse({"error": f"Failed to download data for {sym}"}, status_code=400)

    df = calculate_technical_indicators(data).dropna()
    latest = df.iloc[-1]

    # Convert timestamps and numpy arrays into clean JSON serializable structures
    dates = [d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d) for d in df.index]

    candlestick_data = [
        {
            "type": "candlestick",
            "x": dates,
            "open": [round(float(v), 2) for v in df['Open']],
            "high": [round(float(v), 2) for v in df['High']],
            "low": [round(float(v), 2) for v in df['Low']],
            "close": [round(float(v), 2) for v in df['Close']],
            "name": f"{sym} Price"
        },
        {
            "type": "scatter",
            "mode": "lines",
            "x": dates,
            "y": [round(float(v), 2) for v in df['SMA_20']],
            "line": {"color": "orange", "width": 1},
            "name": "SMA 20"
        },
        {
            "type": "scatter",
            "mode": "lines",
            "x": dates,
            "y": [round(float(v), 2) for v in df['SMA_50']],
            "line": {"color": "#3b82f6", "width": 1},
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

    rsi_data = [
        {
            "type": "scatter",
            "mode": "lines",
            "x": dates,
            "y": [round(float(v), 2) for v in df['RSI']],
            "line": {"color": "#a855f7", "width": 1.5},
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
            "line": {"color": "#f43f5e", "width": 1.5},
            "name": "MACD Signal"
        }
    ]

    return JSONResponse({
        "candlestick": candlestick_data,
        "rsi": rsi_data,
        "macd": macd_data,
        "metrics": {
            "Close": round(float(latest['Close']), 2),
            "SMA_20": round(float(latest['SMA_20']), 2),
            "SMA_50": round(float(latest['SMA_50']), 2),
            "SMA_200": round(float(latest['SMA_200']), 2),
            "RSI": round(float(latest['RSI']), 2),
            "MACD": round(float(latest['MACD']), 2),
            "MACD_Signal": round(float(latest['MACD_signal']), 2),
            "ATR": round(float(latest['ATR']), 2),
            "BB_Upper": round(float(latest['BB_upper']), 2),
            "BB_Lower": round(float(latest['BB_lower']), 2),
            "Volatility": f"{round(float(latest['volatility'])*100, 1)}%"
        }
    })

@app.post("/api/montecarlo")
async def api_montecarlo(req: MonteCarloRequest):
    res = run_monte_carlo(
        initial_balance=req.capital,
        win_rate=req.winrate,
        reward_risk=req.rr,
        risk_pct=req.risk
    )
    return JSONResponse(res)

@app.post("/api/groq")
async def api_groq(req: GroqRequest):
    answer = call_groq_assistant(req.prompt, req.context)
    return JSONResponse({
        "answer": answer,
        "quota_count": api_tracker['count']
    })
