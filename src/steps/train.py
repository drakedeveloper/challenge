import os
from typing import Tuple
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import mlflow

from zenml import step
from zenml.logger import get_logger
from src.model.resnet import get_cifar10_resnet

logger = get_logger(__name__)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)


@step
def train(data_dir: str) -> Tuple[str, dict]:
    """
    Train modified ResNet-18 on CIFAR-10.
    Logs all params and metrics to MLflow.
    Returns model checkpoint path and metrics dict.
    """
    # ── Hyperparameters ───────────────────────────────────
    batch_size   = int(os.getenv("BATCH_SIZE", 64))
    epochs       = int(os.getenv("EPOCHS", 50))
    lr           = float(os.getenv("LEARNING_RATE", 0.01))
    num_workers  = int(os.getenv("NUM_WORKERS", 2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # ── Transforms ────────────────────────────────────────
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # ── Datasets ──────────────────────────────────────────
    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    # 80/20 train/val split
    train_size = int(0.8 * len(full_train))
    val_size   = len(full_train) - train_size
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # ── Model ─────────────────────────────────────────────
    model = get_cifar10_resnet().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.1,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy="cos"
    )

    # ── MLflow run ────────────────────────────────────────
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "cifar10-resnet"))

    with mlflow.start_run() as run:
        mlflow.log_params({
            "model":        "ResNet-18-CIFAR",
            "batch_size":   batch_size,
            "epochs":       epochs,
            "lr":           lr,
            "optimizer":    "SGD",
            "scheduler":    "OneCycleLR",
            "weight_decay": 5e-4,
            "momentum":     0.9,
            "device":       str(device),
        })

        best_val_acc = 0.0

        for epoch in range(epochs):
            # ── Train ──────────────────────────────────
            model.train()
            running_loss, correct, total = 0.0, 0, 0

            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                scheduler.step()

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total   += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_loss = running_loss / len(train_loader)
            train_acc  = 100.0 * correct / total

            # ── Validate ───────────────────────────────
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss    += loss.item()
                    _, predicted = outputs.max(1)
                    val_total   += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

            val_loss = val_loss / len(val_loader)
            val_acc  = 100.0 * val_correct / val_total

            # Log to MLflow
            mlflow.log_metrics({
                "train_loss": round(train_loss, 4),
                "train_acc":  round(train_acc, 4),
                "val_loss":   round(val_loss, 4),
                "val_acc":    round(val_acc, 4),
                "lr":         scheduler.get_last_lr()[0],
            }, step=epoch)

            logger.info(
                f"Epoch [{epoch+1}/{epochs}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
            )

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                os.makedirs("./models", exist_ok=True)
                torch.save(model.state_dict(), "./models/best_model.pth")

        # ── Final test evaluation ──────────────────────
        model.load_state_dict(torch.load("./models/best_model.pth"))
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total   += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

        test_acc = 100.0 * test_correct / test_total
        mlflow.log_metric("test_acc", round(test_acc, 4))
        mlflow.log_artifact("./models/best_model.pth")

        logger.info(f"Final Test Accuracy: {test_acc:.2f}%")
        logger.info(f"MLflow Run ID: {run.info.run_id}")

        metrics = {
            "test_acc":    test_acc,
            "val_acc":     best_val_acc,
            "run_id":      run.info.run_id,
        }

    return "./models/best_model.pth", metrics