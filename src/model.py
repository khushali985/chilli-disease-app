import torch
import torch.nn as nn # nueral network building blocks
import torch.nn.functional as F # activation functions and other functions


# creating a custom CNN for chilli disease classification
class ChilliDiseaseCNN(nn.Module):
    
    def __init__(self, num_classes=6):
        super(ChilliDiseaseCNN, self).__init__() # used to call menthods from parent class
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1) # learns edges, colors, veins on chilli leaves
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # learns more complex features like spots, texture changes
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # learns irregular patterns, discoloration patterns
        
        self.pool = nn.MaxPool2d(2,2) # reducing hight and width by half
        
        # fully connected layers
        self.fc1 = nn.Linear(128*28*28, 256) # compress image info
        self.fc2 = nn.Linear(256, num_classes) # final output layer
        
        self.dropout = nn.Dropout(0.5) # randomly disables 50% neurons during training
    
    
    # how images passes through the network
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) # convolution extracts features, relu removes negative values, pooling reduces size
        x = self.pool(F.relu(self.conv2(x))) 
        x = self.pool(F.relu(self.conv3(x)))
        
        x = x.view(x.size(0), -1) # converts 3d feature maps to 1d vector
        
        x = F.relu(self.fc1(x)) # combines features
        x = self.dropout(x) # reduces overfitting
        x = self.fc2(x)
        
        return x