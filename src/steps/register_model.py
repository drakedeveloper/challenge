import os
import torch
import mlflow
import mlflow.pytorch
from mlflow import MlflowClient

from zenml import step
from zenml.logger import get_logger
from src.model.resnet import get_cifar10_resnet

logger = get_logger(__name__)

MODEL_NAME       = "cifar10-resnet18"
MIN_TEST_ACC     = 85.0  # minimum accuracy to register


@step
def register_model(model_path: str, eval_metrics: dict) -> str:
    """
    Register model in MLflow Model Registry if accuracy threshold met.
    Returns registered model version URI.
    """
    test_acc = eval_metrics.get("test_acc", 0.0)

    if test_acc < MIN_TEST_ACC:
        raise ValueError(
            f"Test accuracy {test_acc:.2f}% below threshold {MIN_TEST_ACC}%. "
            "Model not registered."
        )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    client = MlflowClient()

    device = torch.device("cpu")
    model  = get_cifar10_resnet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with mlflow.start_run(run_id=eval_metrics["run_id"]):
        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

    # Get latest version and add description
    versions = client.get_latest_versions(MODEL_NAME)
    latest   = versions[-1]

    client.update_model_version(
        name=MODEL_NAME,
        version=latest.version,
        description=(
            f"ResNet-18 CIFAR-10 | "
            f"Test Acc: {test_acc:.2f}% | "
            f"Macro F1: {eval_metrics.get('macro_f1', 0):.4f}"
        )
    )

    # Transition to staging
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=latest.version,
        stage="Staging"
    )

    logger.info(f"Model registered: {MODEL_NAME} v{latest.version} → Staging")
    logger.info(f"Model URI: {model_info.model_uri}")

    return model_info.model_uri