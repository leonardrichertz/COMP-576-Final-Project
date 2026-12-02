"""Model definitions: a small CNN trained from scratch and a pretrained ResNet-18."""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Baseline: 4 conv blocks (32-64-128-256 channels) -> global average pool -> linear."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    if name == "simple":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        m = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"unknown model {name!r}")


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Last conv stage - the layer to hook for Grad-CAM later."""
    return model.layer4[-1] if name == "resnet18" else model.features[-1]
