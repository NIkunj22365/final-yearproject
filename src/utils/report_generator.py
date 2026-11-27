"""
StockVision AI — Automated Academic PDF & CSV Export Generator
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Generates comprehensive research dossiers using ReportLab and structured CSV exports
derived strictly from verified market records, evaluation reports, and risk profiles.
"""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config
from src.data.risk import RiskAnalyzer
from src.models.uncertainty import ConformalIntervalPredictor
from src.models.xai import TreeSHAPExplainer
from src.utils.ui_helpers import (
    compute_quote_summary,
    load_cached_eval_results,
    load_cached_features,
    load_cached_model,
    load_cached_stock_data,
)

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Constructs auditable academic PDF dossiers and tabular CSV exports.
    """

    @classmethod
    def generate_stock_pdf(
        cls,
        ticker: str,
        horizon: int = 1,
        selected_model: Optional[str] = None,
    ) -> bytes:
        """
        Builds a multi-section PDF research dossier for a monitored equity.
        """
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        styles = getSampleStyleSheet()

        # Custom typography styles
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Heading1"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            fontName="Helvetica-Bold",
        )
        subtitle_style = ParagraphStyle(
            "DocSubTitle",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#475569"),
            fontName="Helvetica",
        )
        section_style = ParagraphStyle(
            "SectionTitle",
            parent=styles["Heading2"],
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#1e293b"),
            fontName="Helvetica-Bold",
            spaceBefore=10,
            spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#1e293b"),
            fontName="Helvetica",
        )
        disclaimer_style = ParagraphStyle(
            "Disclaimer",
            parent=styles["Normal"],
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#64748b"),
            fontName="Helvetica-Oblique",
        )

        story = []

        # --- 1. Header Banner ---
        gen_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        eq_info = config.DEFAULT_EQUITIES.get(ticker)
        company_name = eq_info.name if eq_info else ticker
        sector_name = eq_info.sector if eq_info else "Indian Equities"

        story.append(Paragraph(f"{config.PROJECT_TITLE} — Research Dossier", title_style))
        story.append(Paragraph(f"<b>Target Asset:</b> {ticker} — {company_name} ({sector_name}) &nbsp;|&nbsp; <b>Report Date:</b> {gen_time}", subtitle_style))
        story.append(Spacer(1, 6))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284c7"), spaceAfter=10))

        # Academic Disclaimer Block
        disc_text = (
            "<b>ACADEMIC RESEARCH NOTICE:</b> StockVision AI is an educational time-series and machine-learning "
            "project. All forecasts, historical simulations, risk evaluations, and technical indicators are computed "
            "strictly for academic analysis. This report is NOT investment advice, a trade recommendation, or a broker."
        )
        disc_table = Table([[Paragraph(disc_text, disclaimer_style)]], colWidths=[540])
        disc_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(disc_table)
        story.append(Spacer(1, 10))

        # --- 2. Historical Asset Snapshot ---
        quote = compute_quote_summary(ticker)
        stock_df = load_cached_stock_data(ticker)
        nifty_df = load_cached_stock_data("^NSEI")

        p_str = f"INR {quote['latest_price']:,.2f}" if quote["latest_price"] else "N/A"
        c_str = f"{quote['change_pct']:+.2f}%" if quote["change_pct"] is not None else "N/A"
        if stock_df is not None and not stock_df.empty:
            first_d = pd.to_datetime(stock_df["Date"].iloc[0]).strftime("%Y-%m-%d")
            last_d = pd.to_datetime(stock_df["Date"].iloc[-1]).strftime("%Y-%m-%d")
            date_range_str = f"{first_d} to {last_d}"
        else:
            date_range_str = "Unavailable"

        asset_summary_data = [
            ["Metric", "Value", "Metric", "Value"],
            ["Symbol / Ticker", ticker, "Sector", sector_name],
            ["Latest Close Price", p_str, "1-Day Session Change", c_str],
            ["Total Historical Sessions", f"{quote['row_count']:,} days", "Verified Date Range", date_range_str],
            ["Data Provider", "Yahoo Finance (yfinance)", "Lookahead Protection", "Enforced (T+1 Execution)"],
        ]

        story.append(Paragraph("1. Market Profile & Dataset Ingestion", section_style))
        t_asset = Table(asset_summary_data, colWidths=[130, 140, 130, 140])
        t_asset.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_asset)
        story.append(Spacer(1, 10))

        # --- 3. Model Benchmark & Evaluation Audit ---
        eval_data = load_cached_eval_results()
        h_str = f"{horizon}d"
        stock_eval = eval_data.get(ticker, {}).get(h_str, {})
        best_algo = stock_eval.get("selected_best_model", "XGBoost")
        target_algo = selected_model or best_algo

        story.append(Paragraph(f"2. Multi-Horizon Forecasting Audit ({horizon} Trading Day Target)", section_style))

        eval_rows = [["Algorithm", "Val MAE (INR)", "Test MAE (INR)", "Test RMSE (INR)", "Test SMAPE (%)", "Dir. Accuracy (%)"]]
        models_dict = stock_eval.get("models", {})

        for m_name, m_metrics in models_dict.items():
            val_m = m_metrics.get("validation", {})
            test_m = m_metrics.get("test", {})
            eval_rows.append([
                f"{m_name} {'(Selected)' if m_name == best_algo else ''}",
                f"{val_m.get('mae', 0.0):.2f}",
                f"{test_m.get('mae', 0.0):.2f}",
                f"{test_m.get('rmse', 0.0):.2f}",
                f"{test_m.get('smape', 0.0):.2f}%",
                f"{test_m.get('directional_accuracy', 0.0):.1f}%",
            ])

        if len(eval_rows) > 1:
            t_eval = Table(eval_rows, colWidths=[140, 80, 80, 80, 80, 80])
            t_eval.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(t_eval)
        else:
            story.append(Paragraph("Model evaluation audit records are pending or unavailable.", body_style))

        story.append(Spacer(1, 10))

        # --- 4. Conformal Prediction Uncertainty & Forecast ---
        feat_df = load_cached_features(ticker)
        model_obj, meta, _ = load_cached_model(target_algo, ticker, horizon)

        story.append(Paragraph("3. Point Forecast & Conformal Prediction Interval", section_style))

        if model_obj and feat_df is not None and not feat_df.empty:
            try:
                latest_row = feat_df.iloc[-1:]
                pred_val = float(model_obj.predict(latest_row)[0])
                current_p = float(latest_row["Adj_Close"].iloc[0])
                diff_val = pred_val - current_p
                diff_pct = (diff_val / current_p) * 100.0

                from src.models.evaluation import TimeSeriesSplitter
                splitter = TimeSeriesSplitter()
                target_col = f"target_price_{horizon}d"
                _, val_df, test_df, _ = splitter.split(feat_df, target_col=target_col)
                conf_pred = ConformalIntervalPredictor(
                    model=model_obj,
                    validation_df=val_df,
                    target_col=target_col,
                )
                pi = conf_pred.predict_interval(latest_row, nominal_coverage=0.90, test_df=test_df)

                unc_data = [
                    ["Metric / Parameter", "Value", "Diagnostic / Explanation"],
                    ["Algorithm Used", target_algo, "Validation-selected best predictor"],
                    ["Latest Cutoff Price", f"INR {current_p:,.2f}", str(latest_row['Date'].iloc[0])[:10]],
                    ["Point Forecast", f"INR {pred_val:,.2f}", f"Projected change: {diff_val:+,.2f} ({diff_pct:+.2f}%)"],
                    ["90% Conformal Interval", f"INR {pi.lower_bound:,.2f} to INR {pi.upper_bound:,.2f}", f"Interval width: INR {pi.interval_width:,.2f}"],
                    ["Calibration Window", f"{pi.calibration_samples} sessions", pi.calibration_period],
                    ["Empirical Test Coverage", f"{pi.empirical_test_coverage:.1f}%" if pi.empirical_test_coverage else "N/A", "Observed coverage on held-out test data"],
                ]
                t_unc = Table(unc_data, colWidths=[150, 160, 230])
                t_unc.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(t_unc)
            except Exception as e:
                story.append(Paragraph(f"Uncertainty diagnostics pending: {e}", body_style))
        else:
            story.append(Paragraph("Model artifact or feature matrix not loaded.", body_style))

        story.append(Spacer(1, 10))

        # --- 5. Quantitative Market Risk Profile ---
        story.append(Paragraph("4. Quantitative Market Risk & Benchmark Regression", section_style))

        if stock_df is not None and len(stock_df) >= 30:
            try:
                risk_rep = RiskAnalyzer.calculate_risk_profile(
                    asset_df=stock_df,
                    benchmark_df=nifty_df,
                    lookback_days=252,
                    window_name="1 Year (252 sessions)",
                )

                risk_table_data = [
                    ["Risk Measure", "1-Year Value", "Risk Measure", "1-Year Value"],
                    ["Annualized Volatility (σ)", f"{risk_rep.annualized_volatility_pct:.2f}%", "Maximum Drawdown (MDD)", f"{risk_rep.maximum_drawdown_pct:.2f}%"],
                    ["Daily Historical 95% VaR", f"{risk_rep.historical_var_95_pct:.2f}% (INR {risk_rep.historical_var_95_inr:,.2f})", "Peak Date", risk_rep.mdd_peak_date],
                    ["Daily Historical 99% VaR", f"{risk_rep.historical_var_99_pct:.2f}% (INR {risk_rep.historical_var_99_inr:,.2f})", "Trough Date", risk_rep.mdd_trough_date],
                    ["95% Expected Shortfall (CVaR)", f"{risk_rep.cvar_95_pct:.2f}% (INR {risk_rep.cvar_95_inr:,.2f})", "Current Drawdown", f"{risk_rep.current_drawdown_pct:.2f}%"],
                    ["Beta vs NIFTY 50 (β)", f"{risk_rep.beta_nifty:.2f}" if risk_rep.beta_nifty else "N/A", "Sharpe Ratio (Rf=6.5%)", f"{risk_rep.annualized_sharpe_ratio:.2f}"],
                    ["Heuristic Risk Rating", risk_rep.risk_heuristic_rating, "Correlation with NIFTY", f"{risk_rep.correlation_nifty:.2f}" if risk_rep.correlation_nifty else "N/A"],
                ]
                t_risk = Table(risk_table_data, colWidths=[140, 130, 140, 130])
                t_risk.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(t_risk)
            except Exception as re:
                story.append(Paragraph(f"Risk calculation note: {re}", body_style))
        else:
            story.append(Paragraph("Insufficient data for risk calculation.", body_style))

        story.append(Spacer(1, 10))

        # --- 6. Explainable AI Feature Attribution (Tree SHAP) ---
        if model_obj and getattr(model_obj, "model_name", "") in {"RandomForest", "XGBoost"} and feat_df is not None:
            try:
                story.append(Paragraph("5. Explainable AI (Top Driving Predictors via Tree SHAP)", section_style))
                explainer = TreeSHAPExplainer(model_obj)
                imp_df = explainer.get_global_importance(feat_df, sample_size=100).head(5)

                shap_table_data = [["Feature Name", "Mean |SHAP Value| (Impact INR)", "Relative Share (%)"]]
                for _, s_row in imp_df.iterrows():
                    shap_table_data.append([
                        str(s_row["feature"]),
                        f"INR {s_row['mean_abs_shap']:.4f}",
                        f"{s_row['relative_importance_pct']:.2f}%",
                    ])
                t_shap = Table(shap_table_data, colWidths=[240, 160, 140])
                t_shap.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(t_shap)
                story.append(Paragraph(
                    "<i>Note: SHAP reflects associative model contributions relative to expected base value, "
                    "not empirical proof of causal economic mechanics.</i>",
                    disclaimer_style,
                ))
            except Exception:
                pass

        # Build document
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    @classmethod
    def export_inventory_csv(cls) -> str:
        """Exports dataset inventory and validation audit status to CSV."""
        inv = config.METADATA_DIR / "dataset_inventory.json"
        if not inv.exists():
            return ""
        with open(inv, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        return df.to_csv(index=False)

    @classmethod
    def export_model_benchmark_csv(cls) -> str:
        """Exports model evaluation metrics across tickers and horizons to tabular CSV."""
        eval_path = config.REPORTS_DIR / "model_evaluation_report.json"
        if not eval_path.exists():
            return ""
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        records = []
        for ticker, h_dict in eval_data.items():
            for h_str, h_data in h_dict.items():
                horizon_num = h_data.get("horizon", 1)
                best_model = h_data.get("selected_best_model", "")
                models = h_data.get("models", {})
                for m_name, m_metrics in models.items():
                    val = m_metrics.get("validation", {})
                    test = m_metrics.get("test", {})
                    records.append({
                        "ticker": ticker,
                        "horizon": horizon_num,
                        "model": m_name,
                        "is_selected_best": m_name == best_model,
                        "val_mae": val.get("mae"),
                        "val_rmse": val.get("rmse"),
                        "val_smape": val.get("smape"),
                        "val_dir_acc": val.get("directional_accuracy"),
                        "test_mae": test.get("mae"),
                        "test_rmse": test.get("rmse"),
                        "test_smape": test.get("smape"),
                        "test_dir_acc": test.get("directional_accuracy"),
                    })

        df = pd.DataFrame(records)
        return df.to_csv(index=False)
