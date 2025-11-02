# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a financial analysis and trading toolkit for NSE (National Stock Exchange) stocks. The project includes multiple applications for stock screening, portfolio optimization, and Monte Carlo analysis.

## Core Components

### Main Applications
- **unified_trading_app.py**: Primary Marimo application with five integrated modes:
  - Stock Screener: Scans NSE stocks for intraday opportunities using technical analysis
  - Portfolio Optimizer: Multi-strategy portfolio optimization (Risk Parity, HRP, Black-Litterman, CVaR)
  - Price Predictor: ML-based stock price prediction using ensemble methods
  - Monte Carlo Analysis: Trading strategy simulation and risk analysis
  - Manual Analysis: Deep dive analysis of specific stocks with comprehensive charts

- **portfolio_mc.py**: Original Marimo notebook for Monte Carlo portfolio simulations (legacy)

- **Legacy Applications** (moved to `old_apps/`):
  - `main.py`: Original Streamlit application (archived)
  - `stock_price_lstm_app.py`: LSTM-based price prediction (archived)
  - `stock_price_predictor_app.py`: General stock prediction tools (archived)
  - `stock_price_lstm_pytorch_app.py`: PyTorch LSTM implementation (archived)

### Data Sources
- **EQUITY_L.csv**: NSE equity list (required for stock screening)
- **user_portfolio.json**: Stored user portfolio data

### Architecture
- **FixedNSEPredictor**: Main class handling stock data downloads, technical analysis, and portfolio optimization
- Robust data handling with parallel downloads using ThreadPoolExecutor
- Multiple fallback strategies for Yahoo Finance API failures
- Outlier-resistant statistical calculations using median/IQR instead of mean/std

## Development Commands

### Environment Setup
```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Applications
```bash
# Primary unified Marimo application
marimo run unified_trading_app.py

# Legacy Monte Carlo analysis (Marimo notebook)
marimo run portfolio_mc.py

# Legacy Streamlit applications (in old_apps/)
streamlit run old_apps/main.py
streamlit run old_apps/stock_price_lstm_app.py
streamlit run old_apps/stock_price_predictor_app.py
```

### Python Environment
- Python 3.13.7
- Virtual environment located in `.venv/`

## Key Dependencies
- **marimo**: Interactive notebook environment for unified trading application
- **streamlit**: Web interface for legacy applications (archived)
- **yfinance**: Yahoo Finance API for stock data
- **riskfolio-lib**: Portfolio optimization algorithms
- **talib**: Technical analysis indicators
- **arch**: GARCH models for volatility analysis
- **scikit-learn**: Machine learning algorithms
- **networkx**: Graph analysis for portfolio construction

## Technical Features
- Parallel stock data downloads with robust error handling
- Multiple portfolio optimization strategies that automatically select best performer
- Outlier-resistant statistical calculations
- Real-time stock screening with quantified signals
- Monte Carlo simulations for risk assessment
- Technical indicators: RSI, MACD, ATR, volume analysis

## Data Files Required
- Place `EQUITY_L.csv` in root directory for NSE stock listing
- Application will create `user_portfolio.json` for portfolio persistence
- Cache directory created automatically for performance optimization

## No Testing Framework
This project does not include automated tests. Manual verification through the Streamlit interface is the primary testing method.