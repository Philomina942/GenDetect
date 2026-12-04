import torch
import torch.nn as nn
from torchvision import models

from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "checkpoints"
    / "ResNet50"
    / "Fine_Tuning"
    / "GenDetect_ResNet50_best_finetuned.pth"
)

CLASS_NAMES = ["FAKE", "REAL"]


def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model