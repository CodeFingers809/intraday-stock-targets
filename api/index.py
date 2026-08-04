import os
import sys

# Ensure current path is in python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marimo import create_asgi_app

# Create production ASGI application for Vercel Serverless
app = create_asgi_app().with_app(path="", root="unified_trading_app.py").build()
