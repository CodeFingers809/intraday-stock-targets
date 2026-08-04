import os
import sys

# Ensure writable temp directories in Vercel Serverless environment
os.environ["HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.environ["NUMEXPR_CACHE_DIR"] = "/tmp/numexpr"
os.environ["MARIMO_CONFIG_DIR"] = "/tmp/.marimo"

# Ensure current path is in python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marimo import create_asgi_app

# Create production ASGI application for Vercel Serverless
app = create_asgi_app().with_app(path="", root="unified_trading_app.py").build()
