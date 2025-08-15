# src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        
        # Fully connected layers
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 output classes for MNIST

        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        # Convolutional + ReLU + Pool
        x = self.pool(F.relu(self.conv1(x)))  # (batch_size, 16, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))  # (batch_size, 32, 7, 7)

        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)  # Flatten

        # Fully connected + ReLU
        x = F.relu(self.fc1(x))

        # Output layer
        x = self.fc2(x)

        return x
