"""
StockVision AI — Evaluation Runner
====================================
Runs ModelEvaluator.evaluate_all() and writes evaluation_results.json
and model_evaluation_report.json for all configured tickers.

Run from the project root:
    python scripts/run_evaluation.py [--ticker TATAMOTORS.NS]

Academic Project: Stock Price Prediction Using Time-Series Analysis and ML.
DISCLAIMER: Educational purposes only. Not investment advice.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_evaluation")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StockVision model evaluation.")
    parser.add_argument(
        "--ticker", nargs="*",
        help="Tickers to evaluate (default: all configured equities)",
    )
    parser.add_argument(
        "--horizons", nargs="*", type=int,
        default=list(config.FORECAST_HORIZONS),
        help="Forecast horizons in trading days (default: 1 5 20)",
    )
    args = parser.parse_args()

    tickers = args.ticker or list(config.DEFAULT_EQUITIES.keys())
    logger.info(f"Evaluating tickers: {tickers}")
    logger.info(f"Horizons: {args.horizons}")

    from src.models.evaluation import ModelEvaluator
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_all(tickers=tickers, horizons=args.horizons)

    n_success = sum(
        1 for t_data in results.values()
        for h_data in t_data.values()
        if isinstance(h_data, dict) and "models" in h_data
    )
    logger.info(f"Evaluation complete — {n_success} ticker/horizon combinations processed.")
    logger.info(f"Results written to {config.MODELS_DIR / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
