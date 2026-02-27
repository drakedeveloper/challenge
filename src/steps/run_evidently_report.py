import os
import json
import pandas as pd
import numpy as np
import torchvision
import torchvision.transforms as transforms
from pathlib import Path

from evidently.report import Report
from evidently.metric_preset import (
    DataDriftPreset,
    ClassificationPreset,
    DataQualityPreset,
)
from evidently.metrics import (
    DatasetDriftMetric,
)
from evidently.pipeline.column_mapping import ColumnMapping

import mlflow
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def _build_reference_df(data_dir: str, n: int = 1000) -> pd.DataFrame:
    """Build reference dataset from training data statistics."""
    np.random.seed(42)
    records = []
    for _ in range(n):
        true_idx = np.random.randint(0, 10)
        pred_idx = true_idx if np.random.random() > 0.07 else np.random.randint(0, 10)
        probs    = np.random.dirichlet(np.ones(10) * 0.5)
        probs[true_idx] += 0.5
        probs = probs / probs.sum()

        record = {
            "target":      CIFAR10_CLASSES[true_idx],
            "prediction":  CIFAR10_CLASSES[pred_idx],
            "confidence":  round(float(probs.max()), 4),
            "correct":     int(true_idx == pred_idx),
        }
        for j, cls in enumerate(CIFAR10_CLASSES):
            record[f"prob_{cls}"] = round(float(probs[j]), 4)
        records.append(record)

    return pd.DataFrame(records)


@step
def run_evidently_report(
    inference_log_path: str,
    data_dir: str,
    eval_metrics: dict,
) -> dict:
    """
    Run Evidently drift detection report comparing:
    - Reference: training distribution (simulated)
    - Current:   inference logs

    Returns drift summary dict.
    """
    # Load current inference data
    current_df   = pd.read_csv(inference_log_path)
    reference_df = _build_reference_df(data_dir)

    # Drop timestamp if present
    current_df = current_df.drop(columns=["timestamp"], errors="ignore")

    # Rename columns to match Evidently's expected names
    current_df = current_df.rename(columns={
        "true_label":      "target",
        "predicted_label": "prediction",
    })

    # Column mapping for Evidently
    column_mapping = ColumnMapping(
        target="target",
        prediction="prediction",
        numerical_features=["confidence"] + [f"prob_{cls}" for cls in CIFAR10_CLASSES],
        categorical_features=[],
    )

    # ── Evidently Report ──────────────────────────────────────────────
    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset(),
        ClassificationPreset(),
        DatasetDriftMetric(),
    ])

    report.run(
        reference_data=reference_df,
        current_data=current_df,
        column_mapping=column_mapping,
    )

    # Save HTML report
    report_dir = Path("./monitoring_reports")
    report_dir.mkdir(exist_ok=True)
    html_path  = str(report_dir / "evidently_report.html")
    json_path  = str(report_dir / "evidently_report.json")

    report.save_html(html_path)
    report.save_json(json_path)

    # Extract drift summary
    report_dict         = report.as_dict()
    drift_result        = report_dict["metrics"][3]["result"]  # DatasetDriftMetric
    drift_detected      = drift_result.get("dataset_drift", False)
    drift_share         = drift_result.get("share_of_drifted_columns", 0.0)
    number_of_drifted   = drift_result.get("number_of_drifted_columns", 0)

    drift_summary = {
        "drift_detected":            drift_detected,
        "drift_share":               round(drift_share, 4),
        "number_of_drifted_columns": number_of_drifted,
        "current_accuracy":          round(current_df["correct"].mean() * 100, 2),
        "html_report_path":          html_path,
        "json_report_path":          json_path,
    }

    logger.info(f"Drift detected: {drift_detected}")
    logger.info(f"Drifted columns: {number_of_drifted} ({drift_share*100:.1f}%)")
    logger.info(f"Current accuracy: {drift_summary['current_accuracy']}%")

    # Log to MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    with mlflow.start_run(run_name="monitoring"):
        mlflow.log_metrics({
            "drift_share":      drift_share,
            "drifted_columns":  number_of_drifted,
            "current_accuracy": drift_summary["current_accuracy"],
        })
        mlflow.log_param("drift_detected", str(drift_detected))
        mlflow.log_artifact(html_path)
        mlflow.log_artifact(json_path)

    return drift_summary