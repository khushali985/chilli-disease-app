import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
from torchvision import models

from config import *
from preprocess_dataset import test_loader


def get_model(num_classes):
    model = models.resnet18(weights=None)

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )
    return model


def clean_state_dict(state_dict):
    """
    Remove 'model.' prefix from keys
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_state_dict[k.replace("model.", "")] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def evaluate():
    model = get_model(NUM_CLASSES).to(DEVICE)

    # Load checkpoint
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    checkpoint = clean_state_dict(checkpoint)

    model.load_state_dict(checkpoint)
    model.eval()

    all_preds = []
    all_labels = []

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Accuracy
    print(f"\nTest Accuracy: {correct / total:.4f}")

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    # Classification Report
    class_names = [
        "bacterial_spot",
        "cercospora_leaf_spot",
        "curl_virus",
        "healthy",
        "nutrition_deficiency",
        "white_spot"
    ]

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))


if __name__ == "__main__":
    evaluate()
