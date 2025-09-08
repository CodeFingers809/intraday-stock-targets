import json
import os
from typing import Dict, Any

PORTFOLIO_FILE = "user_portfolio.json"


def save_portfolio(portfolio: Dict[str, Any]):
    with open(PORTFOLIO_FILE, "w") as f:
        json.dump(portfolio, f, indent=2)


def load_portfolio() -> Dict[str, Any]:
    if os.path.exists(PORTFOLIO_FILE):
        with open(PORTFOLIO_FILE, "r") as f:
            return json.load(f)
    return {}


def clear_portfolio():
    if os.path.exists(PORTFOLIO_FILE):
        os.remove(PORTFOLIO_FILE)
