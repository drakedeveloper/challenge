import os
from typing import Tuple
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import mlflow
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from zenml import step
from zenml.logger import get_logger
from src.model.resnet import get_cifar10_resnet

logger = get_logger(__name__)

CIFAR10_MEAN   = (0.4914, 0.4822, 0.4465)
CIFAR10_STD    = (0.2023, 0.1994, 0.2010)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


@step
def evaluate(model_path: str, metrics: dict, data_dir: str) -> dict:
    """
    Full evaluation with per-class metrics, confusion matrix,
    and artifact logging to MLflow.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = get_cifar10_resnet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Test dataloader
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)

    # Collect predictions
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=CIFAR10_CLASSES,
        output_dict=True
    )

    # Confusion matrix plot
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — Test Acc: {metrics['test_acc']:.2f}%")
    os.makedirs("./monitoring_reports", exist_ok=True)
    cm_path = "./monitoring_reports/confusion_matrix.png"
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    # Log to MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    with mlflow.start_run(run_id=metrics["run_id"]):
        mlflow.log_artifact(cm_path)
        for cls in CIFAR10_CLASSES:
            mlflow.log_metrics({
                f"{cls}_precision": round(report[cls]["precision"], 4),
                f"{cls}_recall":    round(report[cls]["recall"], 4),
                f"{cls}_f1":        round(report[cls]["f1-score"], 4),
            })
        mlflow.log_metrics({
            "macro_f1":    round(report["macro avg"]["f1-score"], 4),
            "weighted_f1": round(report["weighted avg"]["f1-score"], 4),
        })

    logger.info(f"Macro F1: {report['macro avg']['f1-score']:.4f}")
    logger.info(f"Confusion matrix saved to {cm_path}")

    eval_metrics = {
        **metrics,
        "macro_f1":    report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class":   {cls: report[cls] for cls in CIFAR10_CLASSES},
    }

    return eval_metrics