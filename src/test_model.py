import torch
from model import ChilliDiseaseCNN

model = ChilliDiseaseCNN(num_classes=6)

dummy_input = torch.randn(1, 3, 224, 224)
output = model(dummy_input)

print("Output shape:", output.shape)