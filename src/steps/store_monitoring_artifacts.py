import os
import json
import shutil
from pathlib import Path
from datetime import datetime

import mlflow
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def store_monitoring_artifacts(
    drift_summary: dict,
    should_retrain: bool,
) -> str:
    """
    Store all monitoring artifacts:
    - Save drift summary JSON
    - Archive Evidently HTML report
    - Log everything to MLflow
    - Return final report path
    """
    report_dir = Path("./monitoring_reports")
    report_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save drift summary JSON
    summary_path = str(report_dir / f"drift_summary_{timestamp}.json")
    full_summary = {
        **drift_summary,
        "should_retrain": should_retrain,
        "timestamp":      timestamp,
    }
    with open(summary_path, "w") as f:
        json.dump(full_summary, f, indent=2)

    # Archive HTML report with timestamp
    html_src = drift_summary.get("html_report_path", "")
    if html_src and Path(html_src).exists():
        html_dst = str(report_dir / f"evidently_report_{timestamp}.html")
        shutil.copy(html_src, html_dst)
        logger.info(f"Report archived to {html_dst}")

    # Log to MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    with mlflow.start_run(run_name=f"monitoring_artifacts_{timestamp}"):
        mlflow.log_artifact(summary_path)
        if html_src and Path(html_src).exists():
            mlflow.log_artifact(html_src)

        mlflow.log_params({
            "timestamp":      timestamp,
            "should_retrain": str(should_retrain),
        })
        mlflow.log_metrics({
            "drift_share":      drift_summary.get("drift_share", 0),
            "current_accuracy": drift_summary.get("current_accuracy", 0),
        })

    action = "🔁 Retrain queued" if should_retrain else "✅ Model healthy"
    logger.info(f"Monitoring complete — {action}")
    logger.info(f"Artifacts saved to {report_dir}")

    return summary_path