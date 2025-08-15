import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from src.model import SimpleCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create output folders
os.makedirs("results/activations", exist_ok=True)
os.makedirs("results/weights", exist_ok=True)

# Load model
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/cnn_mnist.pth", map_location=device))
model.eval()

# Load data
transform = transforms.ToTensor()
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

# Hook to capture activations
activations = {}

def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach().cpu().numpy()
    return hook

model.conv1.register_forward_hook(get_activation("conv1"))
model.conv2.register_forward_hook(get_activation("conv2"))
model.fc1.register_forward_hook(get_activation("fc1"))

# Store analysis
results = []

with torch.no_grad():
    for idx, (img, label) in enumerate(test_loader):
        if idx >= 100:  # Process only first 100 samples
            break
        img = img.to(device)
        label = label.item()

        output = model(img)

        act_fc1 = activations["fc1"]  # shape: (1, 128)
        flat_input = act_fc1.flatten().astype(np.float32)  # shape: (128,)

        weights = model.fc2.weight.detach().cpu().numpy()  # shape: (10, 128)

        # Save activations for this sample
        np.save(f"results/activations/conv1_sample_{idx}.npy", activations["conv1"].squeeze())
        np.save(f"results/activations/conv2_sample_{idx}.npy", activations["conv2"].squeeze())
        np.save(f"results/activations/fc1_sample_{idx}.npy", activations["fc1"].squeeze())

        for class_idx in range(10):
            weight_vector = weights[class_idx]
            wij_x_oi = weight_vector * flat_input
            results.append({
                "sample": idx,
                "true_label": label,
                "class_idx": class_idx,
                "score": output[0, class_idx].item(),
                "wij_x_oi_sum": np.sum(wij_x_oi),
                "wij_x_oi_mean": np.mean(wij_x_oi),
                "wij_x_oi_std": np.std(wij_x_oi)
            })

# Save weights (once, with .detach())
np.save("results/weights/conv1_weights.npy", model.conv1.weight.detach().cpu().numpy())
np.save("results/weights/conv2_weights.npy", model.conv2.weight.detach().cpu().numpy())
np.save("results/weights/fc1_weights.npy", model.fc1.weight.detach().cpu().numpy())
np.save("results/weights/fc2_weights.npy", model.fc2.weight.detach().cpu().numpy())

# Save CSV with aggregate wij*oi analysis
df = pd.DataFrame(results)
os.makedirs("results", exist_ok=True)
df.to_csv("results/activation_analysis.csv", index=False)

print("Analysis complete. Files saved to:")
print("- results/activation_analysis.csv")
print("- results/activations/")
print("- results/weights/")
