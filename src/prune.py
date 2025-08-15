import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from src.model import SimpleCNN
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Config ---
prune_percent = 0.2  # change to 0.5 or 0.2 if you want
fine_tune_epochs = 2
save_path = f"models/cnn_pruned_{int(prune_percent*100)}.pth"

# --- Load model ---
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/cnn_mnist.pth", map_location=device))
model.eval()

# --- Load activation analysis ---
df = pd.read_csv("results/activation_analysis.csv")

# --- Estimate per-neuron importance using activation stats ---
# NOTE: We only logged output (fc2), so we approximate neuron importance using fc2 weight influence + variability
weights_fc2 = model.fc2.weight.data.cpu().numpy()  # shape: (10, 128)
importance_scores = np.mean(np.abs(weights_fc2), axis=0)  # fallback method

# Prune lowest-importance neurons in fc1
num_neurons = len(importance_scores)
num_to_prune = int(prune_percent * num_neurons)
prune_indices = np.argsort(importance_scores)[:num_to_prune]

print(f"Pruning {num_to_prune}/{num_neurons} neurons in fc1 (bottom {int(prune_percent*100)}%)")

# --- Zero out weights in fc1 and fc2 ---
with torch.no_grad():
    model.fc1.weight[:, prune_indices] = 0
    model.fc1.bias[prune_indices] = 0
    model.fc2.weight[:, prune_indices] = 0

# --- Optional: Fine-tune the pruned model ---
print(f"Fine-tuning pruned model for {fine_tune_epochs} epoch(s)...")

transform = transforms.ToTensor()
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

model.train()
for epoch in range(fine_tune_epochs):
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{fine_tune_epochs} - Loss: {total_loss/len(train_loader):.4f}")

# --- Evaluate pruned + fine-tuned model ---
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=64)

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Final test accuracy after pruning and fine-tuning: {accuracy:.2f}%")

# --- Save pruned model ---
torch.save(model.state_dict(), save_path)
print(f"Pruned model saved to {save_path}")
