import os
import torch
import onnx
import mlflow
from pathlib import Path

from zenml import step
from zenml.logger import get_logger
from src.model.resnet import get_cifar10_resnet

logger = get_logger(__name__)


@step
def export_model(model_path: str, eval_metrics: dict) -> str:
    """
    Export trained model to ONNX format for serving.
    Logs ONNX artifact to MLflow.
    """
    device = torch.device("cpu")
    model  = get_cifar10_resnet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    export_dir  = Path("./models/export")
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path   = str(export_dir / "cifar10_resnet18.onnx")

    # Dummy input — CIFAR-10 image shape
    dummy_input = torch.randn(1, 3, 32, 32)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        }
    )

    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    logger.info(f"ONNX model verified and saved to {onnx_path}")

    # Log to MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    with mlflow.start_run(run_id=eval_metrics["run_id"]):
        mlflow.log_artifact(onnx_path, artifact_path="onnx")
        mlflow.log_param("export_format", "onnx")
        mlflow.log_param("onnx_opset", 17)

    logger.info("ONNX model logged to MLflow")
    return onnx_path