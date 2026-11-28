
import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import random_split
from torch_geometric.datasets import MNISTSuperpixels
from torch_geometric.loader import DataLoader

from gin_model import GINClassifier


# Configuration
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--lr", type=float, default=None)
args = parser.parse_args()

torch.manual_seed(42)

device = torch.device("cuda")
batch_size = 128
learning_rate = 0.001

# Output directory
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

checkpoint_path = results_dir / "gin_checkpoint.pt"
best_path = results_dir / "gin_best.pt"
csv_path = results_dir / "gin_history.csv"

# Dataset
dataset = MNISTSuperpixels(root=".", train=True)

train_dataset, val_dataset = random_split(
    dataset,
    [54000, 6000],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

# Model and optimizer
model = GINClassifier(hidden_dim=64).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

criterion = nn.CrossEntropyLoss()

start_epoch = 1
best_acc = 0.0

# Resume training
if args.resume:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_epoch = checkpoint["epoch"] + 1
    best_acc = checkpoint["best_acc"]
    if args.lr is not None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = args.lr
else:
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_acc",
            "val_loss", "val_acc", "time_seconds"
        ])


# Training and evaluation
def run_epoch(loader, training=False):

    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):

        for batch in loader:

            batch = batch.to(device)

            if training:
                optimizer.zero_grad()

            output = model(batch)
            loss = criterion(output, batch.y)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch.num_graphs

            correct += (
                output.argmax(dim=1) == batch.y
            ).sum().item()

            total += batch.num_graphs

    return total_loss / total, correct / total


# Training loop
print("Device:", device, flush=True)
print("Training graphs:", len(train_dataset), flush=True)
print("Validation graphs:", len(val_dataset), flush=True)

for epoch in range(start_epoch, args.epochs + 1):

    start = time.time()

    train_loss, train_acc = run_epoch(
        train_loader, training=True
    )

    val_loss, val_acc = run_epoch(val_loader)

    torch.cuda.synchronize()
    elapsed = time.time() - start

    print(
        f"Epoch {epoch:03d} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train acc: {train_acc:.2%} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val acc: {val_acc:.2%} | "
        f"Time: {elapsed:.2f}s",
        flush=True
    )

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), best_path)

    # Save checkpoint
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_acc": best_acc
    }, checkpoint_path)

    # Save training history
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch, train_loss, train_acc,
            val_loss, val_acc, elapsed
        ])

print("Training completed.", flush=True)
