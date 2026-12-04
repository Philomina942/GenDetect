
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image

from app.preprocessing import preprocess_image

checkpoint_folder = Path("results/checkpoints/ResNet50")

checkpoints = [
    checkpoint_folder / "Head_Training/GenDetect_ResNet50_best_head.pth",
    checkpoint_folder / "Fine_Tuning/GenDetect_ResNet50_finetune_epoch_1.pth",
    checkpoint_folder / "Fine_Tuning/GenDetect_ResNet50_finetune_epoch_2.pth",
    checkpoint_folder / "Fine_Tuning/GenDetect_ResNet50_finetune_epoch_3.pth",
    checkpoint_folder / "Fine_Tuning/GenDetect_ResNet50_best_finetuned.pth",
]

datasets = {
    "CIFAKE REAL": Path("data/raw/CIFAKE/test/REAL"),
    "140k REAL": Path(
        "data/raw/140k/real_vs_fake/real-vs-fake/test/real"
    ),
}

device = torch.device("cpu")

for checkpoint_path in checkpoints:
    print("\n" + "=" * 65)
    print("CHECKPOINT:", checkpoint_path.name)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Training epoch:", checkpoint.get("epoch"))

    for dataset_name, folder in datasets.items():
        image_files = sorted(folder.glob("*.jpg"))[:10]
        correct = 0

        print(f"\n{dataset_name}:")

        for image_path in image_files:
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess_image(image).to(device)

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)

            prediction = ["FAKE", "REAL"][output.argmax(1).item()]

            if prediction == "REAL":
                correct += 1

            print(
                f"{image_path.name}: {prediction} "
                f"(REAL score: {probabilities[0, 1].item() * 100:.2f}%)"
            )

        print(f"Correct REAL predictions: {correct}/{len(image_files)}")

print("\nCheckpoint comparison completed!")
