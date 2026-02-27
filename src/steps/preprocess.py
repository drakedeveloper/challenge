from typing import Tuple
from zenml import step
from zenml.logger import get_logger
import torchvision.transforms as transforms

logger = get_logger(__name__)

# CIFAR-10 channel mean and std (precomputed)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)


@step
def preprocess(data_dir: str) -> Tuple[str, str]:
    """
    Define and log augmentation strategy.
    Returns data_dir (transforms applied at DataLoader time).
    """
    train_transforms = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    logger.info("Preprocessing config:")
    logger.info(f"  Train augmentations: RandomCrop, HFlip, ColorJitter, Normalize")
    logger.info(f"  Test augmentations: Normalize only")
    logger.info(f"  Mean: {CIFAR10_MEAN} | Std: {CIFAR10_STD}")

    return data_dir, data_dir