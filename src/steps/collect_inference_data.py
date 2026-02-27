import os
import json
import numpy as np
import pandas as pd
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from pathlib import Path
from datetime import datetime

from zenml import step
from zenml.logger import get_logger
from src.model.resnet import get_cifar10_resnet

logger = get_logger(__name__)

CIFAR10_MEAN    = (0.4914, 0.4822, 0.4465)
CIFAR10_STD     = (0.2023, 0.1994, 0.2010)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


@step
def collect_inference_data(
    model_path: str,
    data_dir: str,
    sample_size: int = 1000
) -> str:
    """
    Simulate inference by running the model on a sample of test data.
    Saves inference logs as CSV for Evidently drift detection.
    Returns path to inference log CSV.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = get_cifar10_resnet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load test data with slight perturbation to simulate drift
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=test_transform
    )

    # Take a random sample
    indices = np.random.choice(len(test_dataset), sample_size, replace=False)
    subset  = Subset(test_dataset, indices)
    loader  = DataLoader(subset, batch_size=64, shuffle=False, num_workers=2)

    # Run inference
    records = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            outputs = torch.softmax(model(inputs), dim=1)
            probs, predicted = outputs.max(1)

            for i in range(len(labels)):
                record = {
                    "timestamp":       datetime.now().isoformat(),
                    "true_label":      CIFAR10_CLASSES[labels[i].item()],
                    "predicted_label": CIFAR10_CLASSES[predicted[i].item()],
                    "confidence":      round(probs[i].item(), 4),
                    "correct":         int(labels[i].item() == predicted[i].item()),
                }
                # Add per-class probabilities
                for j, cls in enumerate(CIFAR10_CLASSES):
                    record[f"prob_{cls}"] = round(outputs[i][j].item(), 4)

                records.append(record)

    # Save to CSV
    df = pd.DataFrame(records)
    log_dir  = Path("./monitoring_reports")
    log_dir.mkdir(exist_ok=True)
    log_path = str(log_dir / "inference_log.csv")
    df.to_csv(log_path, index=False)

    accuracy = df["correct"].mean() * 100
    logger.info(f"Inference log saved: {len(df)} samples | Accuracy: {accuracy:.2f}%")
    logger.info(f"Saved to {log_path}")

    return log_path