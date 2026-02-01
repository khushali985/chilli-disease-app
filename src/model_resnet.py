import torch
import torch.nn as nn
from torchvision import models

class ChilliDiseaseResNet(nn.Module):
    def __init__(self, num_classes=6, freeze_backbone=True):
        super(ChilliDiseaseResNet, self).__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(weights="IMAGENET1K_V1")

        # Freeze backbone (optional but recommended initially)
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False

        # Replace final FC layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)
    
