"""
StockVision AI — Artifact Sync Script (Step 3 of 3)
====================================================
Run AFTER 02_train_tatamotors.py.

Packages all newly trained TATAMOTORS.NS model artifacts into a zip
and either:
  (a) Downloads them to your browser via google.colab.files, OR
  (b) Copies them back to your Google Drive StockVision folder.

After downloading, extract to your local project root:
  Expand-Archive -Path stockvision_artifacts.zip -DestinationPath "."

Then run locally:
  python scripts/run_evaluation.py

Academic Project: Stock Price Prediction Using Time-Series Analysis and ML.
DISCLAIMER: Educational purposes only. Not investment advice.
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

WORK_DIR    = "/content/stockvision"
MODELS_DIR  = Path(WORK_DIR) / "artifacts" / "models"
SCALERS_DIR = Path(WORK_DIR) / "artifacts" / "scalers"
DRIVE_DIR   = "/content/drive/MyDrive/StockVision"
ZIP_OUT     = "/content/stockvision_artifacts.zip"

TICKER_TAG  = "TATAMOTORS_NS"

# ── Collect artifact files ────────────────────────────────────────────────────
model_files  = list(MODELS_DIR.glob(f"*{TICKER_TAG}*"))
scaler_files = list(SCALERS_DIR.glob(f"*{TICKER_TAG}*"))
registry     = list(MODELS_DIR.glob("training_registry_tatamotors.json"))

all_files = model_files + scaler_files + registry
print(f"\n📦 Artifact files found:")
print(f"   Models:  {len(model_files)}")
print(f"   Scalers: {len(scaler_files)}")
print(f"   Registry:{len(registry)}")
print(f"   TOTAL:   {len(all_files)}")

if len(all_files) == 0:
    raise FileNotFoundError(
        "❌ No artifact files found for TATAMOTORS_NS.\n"
        "Please run 02_train_tatamotors.py first."
    )

# ── Create zip ────────────────────────────────────────────────────────────────
print(f"\n🗜️  Creating {ZIP_OUT} ...")
with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fpath in model_files:
        zf.write(fpath, arcname=f"artifacts/models/{fpath.name}")
    for fpath in scaler_files:
        zf.write(fpath, arcname=f"artifacts/scalers/{fpath.name}")
    for fpath in registry:
        zf.write(fpath, arcname=f"artifacts/models/{fpath.name}")

zip_size_mb = Path(ZIP_OUT).stat().st_size / 1_048_576
print(f"   ✅ Zip created: {zip_size_mb:.1f} MB")

# ── Option A: Download to browser ─────────────────────────────────────────────
print("\n⬇️  Downloading to browser ...")
try:
    from google.colab import files
    files.download(ZIP_OUT)
    print("   ✅ Download triggered — check your browser Downloads folder.")
except Exception as e:
    print(f"   ⚠️  Browser download failed: {e}")
    print("   Trying Option B: copy to Drive instead ...")

    # ── Option B: Copy to Google Drive ────────────────────────────────────────
    if os.path.isdir(DRIVE_DIR):
        dest = os.path.join(DRIVE_DIR, "stockvision_artifacts.zip")
        shutil.copy2(ZIP_OUT, dest)
        print(f"   ✅ Copied to Drive: {dest}")
        print("   Download it from Google Drive on your Windows machine.")
    else:
        print(f"   ❌ Drive folder not found: {DRIVE_DIR}")
        print(f"   Zip is at {ZIP_OUT} — use Colab's Files panel to download it manually.")

print("\n🎓 After downloading, on your Windows machine run:")
print("   Expand-Archive -Path stockvision_artifacts.zip -DestinationPath '.'")
print("   python scripts/run_evaluation.py")
