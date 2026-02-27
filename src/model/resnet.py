import torch
import torch.nn as nn
from torchvision.models import resnet18


def get_cifar10_resnet() -> nn.Module:
    """
    Modified ResNet-18 optimized for CIFAR-10 (32x32 images).
    Key changes vs standard ResNet-18:
      - Replace 7x7 conv (stride=2) with 3x3 conv (stride=1) -> preserves spatial info
      - Remove maxpool layer -> avoids over-downsampling on small images
    """
    model = resnet18(weights=None)

    # Fix 1: Replace first conv layer
    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    # Fix 2: Remove maxpool
    model.maxpool = nn.Identity()

    # Fix 3: Replace final FC layer for 10 classes
    model.fc = nn.Linear(512, 10)

    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = get_cifar10_resnet()
    x = torch.randn(1, 3, 32, 32)
    out = model(x)
    print(f"Output shape: {out.shape}")
    print(f"Trainable parameters: {count_parameters(model):,}")