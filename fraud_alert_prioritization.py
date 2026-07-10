#!/usr/bin/env python3
"""
Fraud Alert Prioritization — single-file, end-to-end ML project.

This program implements:
  • immutable data acquisition and checksum verification
  • data-quality audit and conservative cleaning
  • exploratory data analysis and business KPI generation
  • leakage-resistant chronological train/development/test splitting
  • training-only feature selection analysis
  • preprocessing and candidate model comparison
  • probability calibration and capacity-aware decisioning
  • out-of-time evaluation, explainability, plots and Power BI DAX export
  • artifact persistence and optional batch scoring

Run the complete project:
    python fraud_alert_prioritization.py

Score a new file after training:
    python fraud_alert_prioritization.py --score-csv transactions.csv

Code license: MIT. Dataset rights remain with the original ULB/Worldline source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# Configuration and immutable contracts
# -----------------------------------------------------------------------------

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"
EXPECTED_COLUMNS = [*FEATURE_COLUMNS, TARGET]

NAVY = "#0B1F3A"
BLUE = "#1677FF"
CYAN = "#19B5A5"
ORANGE = "#F59E0B"
RED = "#DC4C64"
GREY = "#64748B"
LIGHT = "#EEF3F8"


@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int = 42
    train_fraction: float = 0.70
    development_fraction: float = 0.15
    test_fraction: float = 0.15
    alert_rate: float = 0.005
    feature_selection_top_k: int = 20
    ranker_trees: int = 80
    model_trees: int = 180
    max_depth: int = 18
    min_samples_leaf: int = 2
    max_features: float = 0.80
    review_cost: float = 5.0
    data_url: str = DATA_URL
    data_sha256: str = DATA_SHA256


# Power BI measures are included because DAX belongs in the semantic/reporting
# layer rather than in scikit-learn preprocessing. The script exports these to
# runtime_artifacts/power_bi_dax_measures.txt.
POWER_BI_DAX_MEASURES: dict[str, str] = {
    "Total Transactions": "COUNTROWS(Transactions)",
    "Total Amount": "SUM(Transactions[Amount])",
    "Fraud Transactions": (
        "CALCULATE([Total Transactions], Transactions[Class] = 1)"
    ),
    "Fraud Rate %": "DIVIDE([Fraud Transactions], [Total Transactions], 0)",
    "Fraud Amount": "CALCULATE([Total Amount], Transactions[Class] = 1)",
    "Average Fraud Amount": "DIVIDE([Fraud Amount], [Fraud Transactions], 0)",
    "Alerted Transactions": (
        "CALCULATE([Total Transactions], Transactions[CapacityAlert] = TRUE())"
    ),
    "Confirmed Fraud Alerts": (
        "CALCULATE([Total Transactions], Transactions[CapacityAlert] = TRUE(), "
        "Transactions[Class] = 1)"
    ),
    "Alert Precision %": (
        "DIVIDE([Confirmed Fraud Alerts], [Alerted Transactions], 0)"
    ),
    "Fraud Recall %": (
        "DIVIDE([Confirmed Fraud Alerts], [Fraud Transactions], 0)"
    ),
    "Alerted Fraud Amount": (
        "CALCULATE([Total Amount], Transactions[CapacityAlert] = TRUE(), "
        "Transactions[Class] = 1)"
    ),
    "Fraud Value Capture %": (
        "DIVIDE([Alerted Fraud Amount], [Fraud Amount], 0)"
    ),
    "Lift at Capacity": "DIVIDE([Alert Precision %], [Fraud Rate %], 0)",
}


# -----------------------------------------------------------------------------
# Data acquisition, cleaning and validation
# -----------------------------------------------------------------------------


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: Path, config: ProjectConfig, force: bool = False) -> Path:
    """Download to a temporary file, then verify checksum before atomic promotion."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        observed = sha256_file(destination)
        if observed == config.data_sha256:
            print(f"[data] Reusing checksum-validated cache: {destination}")
            return destination
        raise ValueError(
            f"Cached dataset checksum mismatch. Expected {config.data_sha256}; "
            f"observed {observed}. Use --force-download."
        )

    temporary = destination.with_suffix(".part")
    temporary.unlink(missing_ok=True)
    request = urllib.request.Request(
        config.data_url,
        headers={"User-Agent": "fraud-alert-prioritization/2.0"},
    )
    print(f"[data] Downloading public dataset to {destination} ...")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)

    observed = sha256_file(temporary)
    if observed != config.data_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded dataset failed integrity validation. Expected "
            f"{config.data_sha256}; observed {observed}."
        )
    temporary.replace(destination)
    print(f"[data] SHA-256 verified: {observed}")
    return destination


def load_clean_audit(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate schema and types; retain ambiguous duplicate-looking transactions.

    Exact duplicate rows are reported rather than blindly removed. Without a unique
    transaction identifier, two equal anonymized records can represent two legitimate
    payments. Automatic deletion would be an unsupported business assumption.
    """
    frame = pd.read_csv(path)
    missing_columns = sorted(set(EXPECTED_COLUMNS).difference(frame.columns))
    unexpected_columns = sorted(set(frame.columns).difference(EXPECTED_COLUMNS))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if unexpected_columns:
        frame = frame[EXPECTED_COLUMNS].copy()
    else:
        frame = frame.copy()

    for column in EXPECTED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    missing_cells = int(frame[EXPECTED_COLUMNS].isna().sum().sum())
    if missing_cells:
        raise ValueError(f"Dataset contains {missing_cells:,} missing/non-numeric required values")
    if (frame["Amount"] < 0).any() or (frame["Time"] < 0).any():
        raise ValueError("Amount and Time must be non-negative")
    classes = set(frame[TARGET].astype(int).unique())
    if not classes.issubset({0, 1}):
        raise ValueError(f"Target must be binary; observed {sorted(classes)}")

    frame[TARGET] = frame[TARGET].astype("int8")
    frame = frame.sort_values("Time", kind="mergesort").reset_index(drop=True)
    audit = {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "missing_cells": missing_cells,
        "duplicate_looking_rows_retained": int(frame.duplicated().sum()),
        "fraud_transactions": int(frame[TARGET].sum()),
        "fraud_rate": float(frame[TARGET].mean()),
        "total_amount": float(frame["Amount"].sum()),
        "fraud_amount": float(frame.loc[frame[TARGET] == 1, "Amount"].sum()),
        "time_min": float(frame["Time"].min()),
        "time_max": float(frame["Time"].max()),
        "amount_min": float(frame["Amount"].min()),
        "amount_max": float(frame["Amount"].max()),
        "cleaning_policy": (
            "Strict numeric/schema validation; no unsupported imputation, outlier "
            "deletion or duplicate deletion. Stable chronological sorting applied."
        ),
    }
    return frame, audit


def validate_scoring_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Scoring file is missing columns: {missing}")
    features = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise ValueError("Scoring features contain missing or non-numeric values")
    if (features["Amount"] < 0).any() or (features["Time"] < 0).any():
        raise ValueError("Amount and Time must be non-negative")
    return features.astype(float)


# -----------------------------------------------------------------------------
# Leakage-resistant splitting, preprocessing and feature selection
# -----------------------------------------------------------------------------


def temporal_split(frame: pd.DataFrame, config: ProjectConfig) -> dict[str, Any]:
    total = config.train_fraction + config.development_fraction + config.test_fraction
    if abs(total - 1.0) > 1e-12:
        raise ValueError("Train/development/test fractions must sum to 1.0")

    n_rows = len(frame)
    train_end = int(n_rows * config.train_fraction)
    development_end = int(n_rows * (config.train_fraction + config.development_fraction))
    partitions = {
        "train": frame.iloc[:train_end],
        "development": frame.iloc[train_end:development_end],
        "test": frame.iloc[development_end:],
    }
    result: dict[str, Any] = {"boundaries": {}}
    for name, part in partitions.items():
        result[f"X_{name}"] = part[FEATURE_COLUMNS].astype(float).copy()
        result[f"y_{name}"] = part[TARGET].astype(int).copy()
        result["boundaries"][name] = {
            "rows": int(len(part)),
            "frauds": int(part[TARGET].sum()),
            "time_min": float(part["Time"].min()),
            "time_max": float(part["Time"].max()),
        }
    return result


def training_only_feature_ranking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: ProjectConfig,
) -> pd.Series:
    """Rank features on training data only; development and test remain unseen."""
    ranker = ExtraTreesClassifier(
        n_estimators=config.ranker_trees,
        max_depth=12,
        min_samples_leaf=4,
        max_features=config.max_features,
        class_weight="balanced",
        n_jobs=-1,
        random_state=config.random_seed,
    )
    ranker.fit(X_train, y_train)
    return pd.Series(ranker.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)


def candidate_models(
    all_features: list[str],
    selected_features: list[str],
    config: ProjectConfig,
) -> dict[str, dict[str, Any]]:
    """Build an interpretable challenger and nonlinear all/top-K candidates."""
    logistic = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=config.random_seed,
                ),
            ),
        ]
    )

    def trees() -> ExtraTreesClassifier:
        return ExtraTreesClassifier(
            n_estimators=config.model_trees,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            max_features=config.max_features,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.random_seed,
        )

    return {
        "Logistic Regression · all features": {"model": logistic, "features": all_features},
        "Extra Trees · all features": {"model": trees(), "features": all_features},
        f"Extra Trees · top {len(selected_features)}": {
            "model": trees(),
            "features": selected_features,
        },
    }


def fit_select_candidates(
    candidates: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_development: pd.DataFrame,
    y_development: pd.Series,
) -> tuple[str, dict[str, Any], dict[str, dict[str, float]]]:
    """Choose the champion using development PR-AUC; never inspect test labels."""
    metrics: dict[str, dict[str, float]] = {}
    for name, candidate in candidates.items():
        columns = candidate["features"]
        candidate["model"].fit(X_train[columns], y_train)
        scores = candidate["model"].predict_proba(X_development[columns])[:, 1]
        metrics[name] = {
            "development_pr_auc": float(average_precision_score(y_development, scores)),
            "development_roc_auc": float(roc_auc_score(y_development, scores)),
        }
        print(
            f"[model] {name}: PR-AUC={metrics[name]['development_pr_auc']:.4f}, "
            f"ROC-AUC={metrics[name]['development_roc_auc']:.4f}"
        )
    champion_name = max(metrics, key=lambda name: metrics[name]["development_pr_auc"])
    print(f"[model] Selected champion: {champion_name}")
    return champion_name, candidates[champion_name], metrics


# -----------------------------------------------------------------------------
# Calibration, prioritization, KPIs and evaluation
# -----------------------------------------------------------------------------


def probability_logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_platt_calibrator(
    model: Any,
    features: list[str],
    X_development: pd.DataFrame,
    y_development: pd.Series,
) -> LogisticRegression:
    raw_scores = model.predict_proba(X_development[features])[:, 1]
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(probability_logit(raw_scores), y_development)
    return calibrator


def calibrated_probability(
    model: Any,
    calibrator: LogisticRegression,
    features: list[str],
    X: pd.DataFrame,
) -> np.ndarray:
    raw_scores = model.predict_proba(X[features])[:, 1]
    return calibrator.predict_proba(probability_logit(raw_scores))[:, 1]


def top_capacity_indices(scores: np.ndarray, alert_rate: float) -> np.ndarray:
    if not 0 < alert_rate <= 1:
        raise ValueError("alert_rate must be in (0, 1]")
    k = max(1, int(np.ceil(len(scores) * alert_rate)))
    return np.argsort(-np.asarray(scores), kind="mergesort")[:k]


def policy_threshold(development_scores: np.ndarray, alert_rate: float) -> float:
    try:
        return float(np.quantile(development_scores, 1 - alert_rate, method="higher"))
    except TypeError:  # compatibility for older NumPy
        return float(np.quantile(development_scores, 1 - alert_rate, interpolation="higher"))


def evaluate_future_window(
    y_true: pd.Series,
    scores: np.ndarray,
    amounts: pd.Series,
    threshold: float,
    config: ProjectConfig,
) -> dict[str, Any]:
    y = y_true.to_numpy(dtype=int)
    amount = amounts.to_numpy(dtype=float)
    predicted = scores >= threshold
    top = top_capacity_indices(scores, config.alert_rate)
    top_y = y[top]
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    prevalence = float(y.mean())
    precision_at_capacity = float(top_y.mean())
    recall_at_capacity = float(top_y.sum() / max(y.sum(), 1))
    total_fraud_amount = float(amount[y == 1].sum())
    captured_fraud_amount = float(amount[top][top_y == 1].sum())

    return {
        "test_rows": int(len(y)),
        "test_frauds": int(y.sum()),
        "test_prevalence": prevalence,
        "standard_accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision_at_threshold": float(precision_score(y, predicted, zero_division=0)),
        "recall_at_threshold": float(recall_score(y, predicted, zero_division=0)),
        "f1_at_threshold": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier_score": float(brier_score_loss(y, scores)),
        "policy_threshold": float(threshold),
        "threshold_alert_rate": float(predicted.mean()),
        "review_capacity_rate": float(config.alert_rate),
        "review_capacity_count": int(len(top)),
        "precision_at_capacity": precision_at_capacity,
        "recall_at_capacity": recall_at_capacity,
        "lift_at_capacity": float(precision_at_capacity / max(prevalence, 1e-12)),
        "fraud_value_capture_at_capacity": float(
            captured_fraud_amount / max(total_fraud_amount, 1e-12)
        ),
        "captured_fraud_amount": captured_fraud_amount,
        "total_test_fraud_amount": total_fraud_amount,
        "estimated_review_cost": float(len(top) * config.review_cost),
        "all_legitimate_accuracy": float(accuracy_score(y, np.zeros_like(y))),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def data_business_kpis(frame: pd.DataFrame) -> dict[str, float | int]:
    fraud = frame[TARGET] == 1
    return {
        "total_transactions": int(len(frame)),
        "fraud_transactions": int(fraud.sum()),
        "fraud_rate": float(fraud.mean()),
        "total_transaction_amount": float(frame["Amount"].sum()),
        "fraud_transaction_amount": float(frame.loc[fraud, "Amount"].sum()),
        "average_transaction_amount": float(frame["Amount"].mean()),
        "average_fraud_amount": float(frame.loc[fraud, "Amount"].mean()),
    }


def write_dax_measures(path: Path) -> None:
    lines = ["-- Power BI measures for table: Transactions", ""]
    for name, expression in POWER_BI_DAX_MEASURES.items():
        lines.extend([f"{name} =", expression, ""])
    path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Professional static visualizations
# -----------------------------------------------------------------------------


def set_visual_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "font.family": "DejaVu Sans",
            "grid.alpha": 0.20,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_eda(frame: pd.DataFrame, image_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    counts = frame[TARGET].value_counts().reindex([0, 1])
    bars = axes[0, 0].bar(["Legitimate", "Fraud"], counts, color=[NAVY, RED], width=0.55)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Class imbalance (log scale)")
    axes[0, 0].set_ylabel("Transactions")
    for bar, value in zip(bars, counts, strict=True):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, value * 1.12, f"{value:,}", ha="center", weight="bold")

    legitimate = frame.loc[frame[TARGET] == 0, "Amount"]
    fraud = frame.loc[frame[TARGET] == 1, "Amount"]
    bins = np.geomspace(0.01, max(frame["Amount"].max(), 1), 70)
    axes[0, 1].hist(legitimate.clip(lower=0.01), bins=bins, alpha=0.72, color=NAVY, label="Legitimate")
    axes[0, 1].hist(fraud.clip(lower=0.01), bins=bins, alpha=0.75, color=RED, label="Fraud")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Transaction amount distribution")
    axes[0, 1].set_xlabel("Amount (log scale)")
    axes[0, 1].legend()

    temporal = frame[["Time", TARGET]].copy()
    temporal["window"] = pd.qcut(np.arange(len(temporal)), 40, labels=False)
    grouped = temporal.groupby("window").agg(time=("Time", "mean"), fraud_rate=(TARGET, "mean"))
    axes[1, 0].plot(grouped["time"] / 3600, grouped["fraud_rate"] * 100, color=BLUE, linewidth=2.2)
    axes[1, 0].fill_between(grouped["time"] / 3600, grouped["fraud_rate"] * 100, color=BLUE, alpha=0.12)
    axes[1, 0].set_title("Fraud rate changes through time")
    axes[1, 0].set_xlabel("Elapsed hours")
    axes[1, 0].set_ylabel("Fraud rate (%)")

    correlations = frame.corr(numeric_only=True)[TARGET].drop(TARGET).abs().nlargest(12).sort_values()
    axes[1, 1].barh(correlations.index, correlations.values, color=CYAN)
    axes[1, 1].set_title("Strongest univariate target associations")
    axes[1, 1].set_xlabel("Absolute Pearson correlation")
    fig.suptitle("Exploratory Data Analysis · Risk, Scale and Time", fontsize=18, weight="bold", color=NAVY)
    save_figure(fig, image_dir / "01_eda_overview.png")


def plot_feature_selection(importances: pd.Series, top_k: int, image_dir: Path) -> None:
    ordered = importances.sort_values(ascending=False)
    cumulative = ordered.cumsum() / ordered.sum()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    top = ordered.head(15).sort_values()
    axes[0].barh(top.index, top.values, color=BLUE)
    axes[0].set_title("Training-only feature importance")
    axes[0].set_xlabel("Normalized importance")
    axes[0].text(0.99, 0.02, "V-features are anonymized PCA components", transform=axes[0].transAxes, ha="right", color=GREY, fontsize=8)
    axes[1].plot(np.arange(1, len(cumulative) + 1), cumulative.values * 100, color=CYAN, linewidth=2.4)
    axes[1].axvline(top_k, color=ORANGE, linestyle="--", label=f"Top-{top_k} candidate")
    axes[1].set(xlabel="Features retained", ylabel="Cumulative importance (%)", title="Feature-retention analysis", ylim=(0, 102))
    axes[1].legend()
    fig.suptitle("Feature Selection Without Test Leakage", fontsize=17, weight="bold", color=NAVY)
    save_figure(fig, image_dir / "02_feature_selection.png")


def plot_model_comparison(candidate_metrics: dict[str, dict[str, float]], image_dir: Path) -> None:
    comparison = pd.DataFrame(candidate_metrics).T.sort_values("development_pr_auc")
    y_position = np.arange(len(comparison))
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    ax.barh(y_position - 0.17, comparison["development_pr_auc"], 0.34, color=BLUE, label="Development PR-AUC")
    ax.barh(y_position + 0.17, comparison["development_roc_auc"], 0.34, color=CYAN, label="Development ROC-AUC")
    ax.set_yticks(y_position, comparison.index)
    ax.set_xlim(0, 1.02)
    ax.set_title("Validation-Only Model Selection")
    ax.set_xlabel("Metric value")
    ax.legend(loc="lower right")
    save_figure(fig, image_dir / "03_model_comparison.png")


def capture_curves(y: np.ndarray, scores: np.ndarray, amounts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    ordered_y = y[order]
    ordered_value = amounts[order] * ordered_y
    population = np.arange(1, len(y) + 1) / len(y)
    case_capture = np.cumsum(ordered_y) / max(ordered_y.sum(), 1)
    value_capture = np.cumsum(ordered_value) / max(ordered_value.sum(), 1e-12)
    return population, case_capture, value_capture


def plot_model_diagnostics(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    metrics: dict[str, Any],
    image_dir: Path,
) -> None:
    precision, recall, _ = precision_recall_curve(y, scores)
    fpr, tpr, _ = roc_curve(y, scores)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1), layout="constrained")
    axes[0].plot(recall, precision, color=BLUE, linewidth=2.3, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    axes[0].axhline(metrics["test_prevalence"], color=GREY, linestyle="--", label="Random review")
    axes[0].scatter(metrics["recall_at_threshold"], metrics["precision_at_threshold"], color=ORANGE, s=65, zorder=5, label="Policy threshold")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].legend()
    axes[1].plot(fpr, tpr, color=CYAN, linewidth=2.3, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], color=GREY, linestyle="--")
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC curve", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].legend(loc="lower right")
    fig.suptitle("Locked Out-of-Time Discrimination Performance", fontsize=17, weight="bold", color=NAVY)
    save_figure(fig, image_dir / "04_model_diagnostics.png")

    population, case_capture, value_capture = capture_curves(y, scores, amounts)
    cm = metrics["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1), layout="constrained")
    axes[0].plot(population * 100, case_capture * 100, color=BLUE, linewidth=2.3, label="Fraud cases")
    axes[0].plot(population * 100, value_capture * 100, color=CYAN, linewidth=2.3, label="Fraud value")
    axes[0].plot([0, 100], [0, 100], color=GREY, linestyle="--", label="Random")
    axes[0].axvline(metrics["review_capacity_rate"] * 100, color=ORANGE, linestyle=":", linewidth=2, label="Review capacity")
    axes[0].set(xlabel="Transactions reviewed (%)", ylabel="Captured (%)", title="Capacity-constrained capture", xlim=(0, 10), ylim=(0, 102))
    axes[0].legend(loc="lower right")
    sns.heatmap(matrix, annot=True, fmt=",", cmap="Blues", cbar=False, ax=axes[1], linewidths=1, linecolor="white")
    axes[1].set_xticklabels(["Legitimate", "Alert"])
    axes[1].set_yticklabels(["Legitimate", "Fraud"], rotation=0)
    axes[1].set(xlabel="Predicted", ylabel="Actual", title="Policy confusion matrix")
    fig.suptitle("Operational Effectiveness at 0.5% Review Capacity", fontsize=17, weight="bold", color=NAVY)
    save_figure(fig, image_dir / "05_operational_effectiveness.png")


def plot_executive_dashboard(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    metrics: dict[str, Any],
    feature_importance: pd.Series,
    image_dir: Path,
) -> None:
    precision, recall, _ = precision_recall_curve(y, scores)
    population, case_capture, value_capture = capture_curves(y, scores, amounts)
    cm = metrics["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    top = feature_importance.sort_values().tail(12)

    fig = plt.figure(figsize=(13.5, 8.5), layout="constrained")
    grid = fig.add_gridspec(3, 4, height_ratios=[0.85, 2.2, 2.2])
    tiles = [
        ("Balanced accuracy", metrics["balanced_accuracy"], BLUE),
        ("PR-AUC", metrics["pr_auc"], CYAN),
        ("Recall @ 0.5%", metrics["recall_at_capacity"], ORANGE),
        ("Fraud value captured", metrics["fraud_value_capture_at_capacity"], RED),
    ]
    for index, (label, value, color) in enumerate(tiles):
        ax = fig.add_subplot(grid[0, index])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.02, 0.08), 0.96, 0.84, transform=ax.transAxes, facecolor=LIGHT, edgecolor="none"))
        ax.text(0.5, 0.63, f"{value:.1%}", ha="center", va="center", fontsize=24, weight="bold", color=color, transform=ax.transAxes)
        ax.text(0.5, 0.27, label, ha="center", va="center", fontsize=10, color=NAVY, transform=ax.transAxes)

    ax_pr = fig.add_subplot(grid[1, :2])
    ax_pr.plot(recall, precision, color=BLUE, linewidth=2.2)
    ax_pr.axhline(metrics["test_prevalence"], color=GREY, linestyle="--")
    ax_pr.scatter(metrics["recall_at_threshold"], metrics["precision_at_threshold"], color=ORANGE, s=55)
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve", xlim=(0, 1), ylim=(0, 1.02))

    ax_capture = fig.add_subplot(grid[1, 2:])
    ax_capture.plot(population * 100, case_capture * 100, color=BLUE, linewidth=2.2, label="Case capture")
    ax_capture.plot(population * 100, value_capture * 100, color=CYAN, linewidth=2.2, label="Value capture")
    ax_capture.axvline(metrics["review_capacity_rate"] * 100, color=ORANGE, linestyle=":", linewidth=2)
    ax_capture.set(xlabel="Transactions reviewed (%)", ylabel="Captured (%)", title="Operational capture", xlim=(0, 10), ylim=(0, 102))
    ax_capture.legend(loc="lower right")

    ax_imp = fig.add_subplot(grid[2, :2])
    ax_imp.barh(top.index, top.values, color=BLUE)
    ax_imp.set(title="Global feature importance", xlabel="Importance")
    ax_cm = fig.add_subplot(grid[2, 2:])
    sns.heatmap(matrix, annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax_cm, linewidths=1, linecolor="white")
    ax_cm.set_xticklabels(["Legitimate", "Alert"])
    ax_cm.set_yticklabels(["Legitimate", "Fraud"], rotation=0)
    ax_cm.set(xlabel="Predicted", ylabel="Actual", title="Policy confusion matrix")
    fig.suptitle("Fraud Alert Prioritization · Out-of-Time Executive View", fontsize=19, weight="bold", color=NAVY)
    save_figure(fig, image_dir / "00_executive_dashboard.png")


def plot_workflow(image_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 3.6), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")
    boxes = [
        (0.2, "Data\ncontract", BLUE),
        (2.2, "Temporal\nsplit", CYAN),
        (4.2, "Training-only\nselection", ORANGE),
        (6.2, "Model\ncomparison", BLUE),
        (8.2, "Calibration +\ncapacity policy", "#8B5CF6"),
        (10.2, "Locked future\ntest", RED),
        (12.2, "Human review +\nmonitoring", CYAN),
    ]
    for index, (x, label, color) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((x, 1.15), 1.55, 1.55, facecolor="white", edgecolor=color, linewidth=2.4))
        ax.text(x + 0.775, 1.925, label, ha="center", va="center", fontsize=10, weight="bold", color=NAVY)
        if index < len(boxes) - 1:
            ax.annotate("", xy=(x + 1.95, 1.925), xytext=(x + 1.58, 1.925), arrowprops={"arrowstyle": "->", "color": GREY, "lw": 2})
    ax.set_title("Governed Machine-Learning Lifecycle", fontsize=18, weight="bold", color=NAVY, pad=16)
    save_figure(fig, image_dir / "06_governed_workflow.png")


# -----------------------------------------------------------------------------
# Persistence, scoring and orchestration
# -----------------------------------------------------------------------------


def save_project_outputs(
    output_dir: Path,
    config: ProjectConfig,
    audit: dict[str, Any],
    business_kpis: dict[str, Any],
    split_boundaries: dict[str, Any],
    feature_ranking: pd.Series,
    candidate_metrics: dict[str, dict[str, float]],
    champion_name: str,
    champion: dict[str, Any],
    calibrator: LogisticRegression,
    threshold: float,
    test_metrics: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_version = f"fraud-prioritization-v2-extra-trees-seed{config.random_seed}"
    metadata = {
        "model_version": model_version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion": champion_name,
        "champion_features": champion["features"],
        "data_sha256": config.data_sha256,
        "config": asdict(config),
        "audit": audit,
        "business_kpis": business_kpis,
        "split_boundaries": split_boundaries,
        "feature_ranking": feature_ranking.to_dict(),
        "candidate_development_metrics": candidate_metrics,
        "locked_test_metrics": test_metrics,
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    artifact = {
        "model": champion["model"],
        "calibrator": calibrator,
        "features": champion["features"],
        "threshold": threshold,
        "alert_rate": config.alert_rate,
        "model_version": model_version,
    }
    joblib.dump(artifact, output_dir / "fraud_model.joblib", compress=3)
    (output_dir / "metrics_and_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_dax_measures(output_dir / "power_bi_dax_measures.txt")


def score_external_csv(input_path: Path, model_path: Path, output_path: Path) -> None:
    artifact = joblib.load(model_path)
    frame = pd.read_csv(input_path)
    features = validate_scoring_frame(frame)
    scores = calibrated_probability(
        artifact["model"], artifact["calibrator"], artifact["features"], features
    )
    expected_loss = scores * features["Amount"].to_numpy()
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    top = top_capacity_indices(scores, float(artifact["alert_rate"]))
    capacity_alert = np.zeros(len(frame), dtype=bool)
    capacity_alert[top] = True

    scored = frame.copy()
    scored["RiskScore"] = scores
    scored["ExpectedLoss"] = expected_loss
    scored["PriorityRank"] = ranks
    scored["ThresholdAlert"] = scores >= float(artifact["threshold"])
    scored["CapacityAlert"] = capacity_alert
    scored["ModelVersion"] = artifact["model_version"]
    scored = scored.sort_values("PriorityRank", kind="mergesort")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)
    print(f"[score] Wrote {len(scored):,} prioritized transactions to {output_path}")


def print_summary(metrics: dict[str, Any], business_kpis: dict[str, Any]) -> None:
    cm = metrics["confusion_matrix"]
    print("\n" + "=" * 78)
    print("FRAUD ALERT PRIORITIZATION · LOCKED OUT-OF-TIME RESULTS")
    print("=" * 78)
    print(f"Portfolio transactions             {business_kpis['total_transactions']:>12,}")
    print(f"Portfolio fraud rate               {business_kpis['fraud_rate']:>12.4%}")
    print(f"Standard accuracy                  {metrics['standard_accuracy']:>12.2%}")
    print(f"Balanced accuracy                  {metrics['balanced_accuracy']:>12.2%}")
    print(f"PR-AUC                             {metrics['pr_auc']:>12.2%}")
    print(f"ROC-AUC                            {metrics['roc_auc']:>12.2%}")
    print(f"Recall @ 0.5% review capacity      {metrics['recall_at_capacity']:>12.2%}")
    print(f"Precision @ 0.5% review capacity   {metrics['precision_at_capacity']:>12.2%}")
    print(f"Lift @ capacity                    {metrics['lift_at_capacity']:>11.1f}x")
    print(f"Fraud value captured               {metrics['fraud_value_capture_at_capacity']:>12.2%}")
    print(f"Confusion matrix                   TN={cm['tn']:,} FP={cm['fp']:,} FN={cm['fn']:,} TP={cm['tp']:,}")
    print("-" * 78)
    print(
        f"Accuracy is not optimized: an all-legitimate classifier reaches "
        f"{metrics['all_legitimate_accuracy']:.2%} but has 0% fraud recall."
    )
    print("=" * 78 + "\n")


def run_complete_project(
    data_path: Path,
    output_dir: Path,
    image_dir: Path,
    config: ProjectConfig,
    force_download: bool = False,
) -> dict[str, Any]:
    np.random.seed(config.random_seed)
    set_visual_style()
    path = download_dataset(data_path, config, force=force_download)
    frame, audit = load_clean_audit(path)
    business_kpis = data_business_kpis(frame)
    split = temporal_split(frame, config)

    print(f"[audit] {json.dumps(audit, indent=2)}")
    plot_eda(frame, image_dir)
    plot_workflow(image_dir)

    feature_ranking = training_only_feature_ranking(
        split["X_train"], split["y_train"], config
    )
    selected_features = feature_ranking.head(config.feature_selection_top_k).index.tolist()
    plot_feature_selection(feature_ranking, config.feature_selection_top_k, image_dir)

    candidates = candidate_models(FEATURE_COLUMNS, selected_features, config)
    champion_name, champion, candidate_metrics = fit_select_candidates(
        candidates,
        split["X_train"],
        split["y_train"],
        split["X_development"],
        split["y_development"],
    )
    plot_model_comparison(candidate_metrics, image_dir)

    calibrator = fit_platt_calibrator(
        champion["model"],
        champion["features"],
        split["X_development"],
        split["y_development"],
    )
    development_scores = calibrated_probability(
        champion["model"], calibrator, champion["features"], split["X_development"]
    )
    threshold = policy_threshold(development_scores, config.alert_rate)

    # Locked test labels are first used below. No model or threshold changes follow.
    test_scores = calibrated_probability(
        champion["model"], calibrator, champion["features"], split["X_test"]
    )
    test_metrics = evaluate_future_window(
        split["y_test"], test_scores, split["X_test"]["Amount"], threshold, config
    )
    print_summary(test_metrics, business_kpis)

    champion_model = champion["model"]
    if hasattr(champion_model, "feature_importances_"):
        champion_importance = pd.Series(
            champion_model.feature_importances_, index=champion["features"]
        )
    else:
        champion_importance = feature_ranking[champion["features"]]

    y_test = split["y_test"].to_numpy()
    test_amounts = split["X_test"]["Amount"].to_numpy()
    plot_model_diagnostics(y_test, test_scores, test_amounts, test_metrics, image_dir)
    plot_executive_dashboard(
        y_test,
        test_scores,
        test_amounts,
        test_metrics,
        champion_importance,
        image_dir,
    )
    save_project_outputs(
        output_dir,
        config,
        audit,
        business_kpis,
        split["boundaries"],
        feature_ranking,
        candidate_metrics,
        champion_name,
        champion,
        calibrator,
        threshold,
        test_metrics,
    )
    return {
        "champion": champion_name,
        "metrics": test_metrics,
        "business_kpis": business_kpis,
        "images": sorted(str(path) for path in image_dir.glob("*.png")),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-file, production-style fraud alert prioritization project"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path.home() / ".cache" / "fraud_alert_prioritization" / "creditcard.csv",
        help="Cache path for the downloaded public dataset",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runtime_artifacts"))
    parser.add_argument("--image-dir", type=Path, default=Path("images"))
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--alert-rate", type=float, default=0.005)
    parser.add_argument("--score-csv", type=Path, help="Score a CSV instead of training")
    parser.add_argument("--model-path", type=Path, default=Path("runtime_artifacts/fraud_model.joblib"))
    parser.add_argument("--scored-output", type=Path, default=Path("runtime_artifacts/scored_transactions.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.score_csv:
        score_external_csv(args.score_csv, args.model_path, args.scored_output)
        return
    config = ProjectConfig(alert_rate=args.alert_rate)
    result = run_complete_project(
        data_path=args.data_path,
        output_dir=args.output_dir,
        image_dir=args.image_dir,
        config=config,
        force_download=args.force_download,
    )
    print(f"[done] Generated {len(result['images'])} charts in {args.image_dir}")
    print(f"[done] Model, metrics and DAX measures are in {args.output_dir}")


if __name__ == "__main__":
    main()
