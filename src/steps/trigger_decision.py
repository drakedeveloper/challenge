from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)

# Thresholds for triggering retrain
DRIFT_SHARE_THRESHOLD  = 0.3   # >30% of columns drifted
ACCURACY_DROP_THRESHOLD = 80.0  # accuracy below 80%


@step
def trigger_decision(drift_summary: dict) -> bool:
    """
    Decide whether to trigger retraining based on:
    - Drift share exceeding threshold
    - Current accuracy dropping below threshold
    Returns True if retrain should be triggered.
    """
    drift_detected  = drift_summary.get("drift_detected", False)
    drift_share     = drift_summary.get("drift_share", 0.0)
    current_acc     = drift_summary.get("current_accuracy", 100.0)

    retrain = False
    reasons = []

    if drift_detected and drift_share > DRIFT_SHARE_THRESHOLD:
        retrain = True
        reasons.append(
            f"Drift share {drift_share*100:.1f}% > threshold {DRIFT_SHARE_THRESHOLD*100:.1f}%"
        )

    if current_acc < ACCURACY_DROP_THRESHOLD:
        retrain = True
        reasons.append(
            f"Accuracy {current_acc:.1f}% < threshold {ACCURACY_DROP_THRESHOLD:.1f}%"
        )

    if retrain:
        logger.warning("⚠️  RETRAIN TRIGGERED")
        for r in reasons:
            logger.warning(f"   Reason: {r}")
    else:
        logger.info("✅ No retrain needed")
        logger.info(f"   Drift share: {drift_share*100:.1f}% | Accuracy: {current_acc:.1f}%")

    return retrain