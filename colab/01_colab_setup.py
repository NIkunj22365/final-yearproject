"""
StockVision AI — Colab Setup Script (Step 1 of 3)
==================================================
Run this FIRST in your Google Colab notebook.

Academic Project: Stock Price Prediction Using Time-Series Analysis and ML.
DISCLAIMER: Educational purposes only. Not investment advice.

Usage in Colab:
  - Paste this file's contents into a cell and run it.
  - Or: exec(open('01_colab_setup.py').read())
"""

# ── 0. Runtime check ──────────────────────────────────────────────────────────
import subprocess, sys, os

result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
if result.returncode == 0:
    print("✅ GPU detected:")
    print(result.stdout[:300])
else:
    print("⚠️  No GPU detected — training will use CPU (slower but functional).")
    print("   Runtime → Change runtime type → T4 GPU for best performance.")

# ── 1. Mount Google Drive ─────────────────────────────────────────────────────
print("\n📂 Mounting Google Drive...")
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

DRIVE_DIR = "/content/drive/MyDrive/StockVision"
ZIP_PATH  = f"{DRIVE_DIR}/stockvision_colab_upload.zip"
WORK_DIR  = "/content/stockvision"

if not os.path.exists(DRIVE_DIR):
    raise FileNotFoundError(
        f"❌ Drive folder not found: {DRIVE_DIR}\n"
        "Please create 'StockVision/' in My Drive and upload stockvision_colab_upload.zip"
    )

# ── 2. Install dependencies ───────────────────────────────────────────────────
print("\n📦 Installing dependencies...")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "yfinance>=0.2.40",
    "statsmodels>=0.14.0",
    "xgboost>=2.0.0",
    "scikit-learn>=1.4.0",
    "shap>=0.45.0",
    "reportlab>=4.0.0",
    "python-dotenv>=1.0.0",
])
print("✅ Dependencies installed.")

# ── 3. Extract project zip ────────────────────────────────────────────────────
print(f"\n📦 Extracting project from {ZIP_PATH} → {WORK_DIR} ...")
os.makedirs(WORK_DIR, exist_ok=True)
subprocess.check_call(["unzip", "-q", "-o", ZIP_PATH, "-d", WORK_DIR])

# Verify critical files
feat_csv = os.path.join(WORK_DIR, "data/processed/TATAMOTORS_NS_features.csv")
if not os.path.exists(feat_csv):
    raise FileNotFoundError(
        f"❌ Feature CSV not found at {feat_csv}\n"
        "Ensure data/processed/TATAMOTORS_NS_features.csv was included in your zip."
    )

import pandas as pd
df = pd.read_csv(feat_csv)
print(f"✅ Feature CSV loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ── 4. Set working directory and Python path ──────────────────────────────────
os.chdir(WORK_DIR)
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

print(f"\n✅ Setup complete! Working directory: {WORK_DIR}")
print("   Proceed to run 02_train_tatamotors.py")
