from pathlib import Path
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def validate_data(data_dir: str) -> bool:
    """
    Validate that CIFAR-10 data exists and is complete.
    """
    data_path = Path(data_dir) / "cifar-10-batches-py"

    required_files = [
        "data_batch_1",
        "data_batch_2",
        "data_batch_3",
        "data_batch_4",
        "data_batch_5",
        "test_batch",
        "batches.meta",
    ]

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    for f in required_files:
        if not (data_path / f).exists():
            raise FileNotFoundError(f"Missing file: {f}")

    logger.info(f"Data validation passed — all {len(required_files)} files present")
    return True