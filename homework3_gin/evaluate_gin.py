
import time
import json
import torch
import torch.nn as nn

from torch_geometric.datasets import MNISTSuperpixels
from torch_geometric.loader import DataLoader

from gin_model import GINClassifier

# Configuration
device = torch.device("cuda")

# Load the official test dataset
test_dataset = MNISTSuperpixels(root=".", train=False)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)

# Load the best model
model = GINClassifier(hidden_dim=64).to(device)

model.load_state_dict(
    torch.load(
        "results/gin_best.pt",
        map_location=device,
        weights_only=True
    )
)

model.eval()
criterion = nn.CrossEntropyLoss()

# Evaluation
total_loss = 0.0
correct = 0
total = 0

torch.cuda.synchronize()
start = time.time()

with torch.no_grad():

    for batch in test_loader:

        batch = batch.to(device)

        output = model(batch)
        loss = criterion(output, batch.y)

        predictions = output.argmax(dim=1)

        total_loss += loss.item() * batch.num_graphs
        correct += (predictions == batch.y).sum().item()
        total += batch.num_graphs

torch.cuda.synchronize()
elapsed = time.time() - start

test_loss = total_loss / total
test_acc = correct / total

num_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

# Display results
print("Device:", device)
print("Test graphs:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.2%}")
print("Trainable parameters:", num_parameters)
print(f"Evaluation time: {elapsed:.2f}s")

# Save results
results = {
    "model": "GIN",
    "test_graphs": total,
    "correct_predictions": correct,
    "test_loss": test_loss,
    "test_accuracy": test_acc,
    "trainable_parameters": num_parameters,
    "evaluation_time_seconds": elapsed
}

with open("results/gin_test_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Results saved successfully.")
