import os
import subprocess
from pathlib import Path

from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def ingest_data(data_dir: str = "./data/raw") -> str:
    """
    Download CIFAR-10 via torchvision and track with DVC.
    Returns path to data directory.
    """
    import torchvision

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading CIFAR-10 dataset...")

    # Download train and test sets
    torchvision.datasets.CIFAR10(root=str(data_path), train=True, download=True)
    torchvision.datasets.CIFAR10(root=str(data_path), train=False, download=True)

    logger.info(f"CIFAR-10 downloaded to {data_path}")

    # DVC track the data
    try:
        subprocess.run(["dvc", "add", str(data_path)], check=True)
        subprocess.run(["dvc", "push"], check=True)
        logger.info("Data tracked and pushed with DVC")
    except Exception as e:
        logger.warning(f"DVC push skipped: {e}")

    return str(data_path)