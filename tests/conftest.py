"""
StockVision AI — Global PyTest Configuration & Environment Hooks
Ensures single-threaded OpenMP and protects against Windows headless console handle inspection.
"""

from __future__ import annotations

import os

# Enforce single-threaded execution for numeric libraries in Windows test runner
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["NO_COLOR"] = "1"

# Guard against colorama/tqdm WinAPI console inspection on Windows sandbox redirected stdout
try:
    import colorama
    colorama.win32.winapi_test = lambda: False
except Exception:
    pass
