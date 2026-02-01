import os
import torch
from tqdm import tqdm
from model_resnet import ChilliDiseaseResNet

from config import *
from preprocess_dataset import train_loader, val_loader

# Initializing model
model = ChilliDiseaseResNet(
    num_classes=NUM_CLASSES,
    freeze_backbone=True
).to(DEVICE)

# Loss and optimizer
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3,
    weight_decay=WEIGHT_DECAY
)


def train_one_epoch(model, loader):
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        
        # forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # backpropogation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc

def validate_one_epoch(model, loader):
    model.eval()
    running_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / len(loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
def main():
    best_val_acc = 0
    
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
     
    for epoch in range(EPOCHS):
        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
        
        train_loss, train_acc = train_one_epoch(model, train_loader)
        val_loss, val_acc = validate_one_epoch(model, val_loader)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("best model saved!")
            
    print("\nTraining complete.")
    
    
if __name__ == "__main__":
    main()