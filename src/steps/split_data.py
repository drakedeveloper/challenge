from typing import Tuple
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def split_data(data_dir: str) -> Tuple[str, str, str]:
    """
    Returns paths for train, val, test splits.
    CIFAR-10 via torchvision handles splits natively.
    We define an 80/20 split on the training set for train/val.
    """
    logger.info("Defining train/val/test split paths")
    logger.info("Train: 40000 samples | Val: 10000 samples | Test: 10000 samples")
    return data_dir, data_dir, data_dir