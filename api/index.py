import os
import sys

# Ensure writable temp directories in Vercel Serverless environment
os.environ["HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.environ["NUMEXPR_CACHE_DIR"] = "/tmp/numexpr"

# Ensure current directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
