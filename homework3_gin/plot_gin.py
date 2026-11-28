
import csv
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

# Load training history
results_dir = Path("results")

with open(results_dir / "gin_history.csv") as f:
    history = list(csv.DictReader(f))

epochs = [int(r["epoch"]) for r in history]

train_acc = [float(r["train_acc"]) * 100 for r in history]
val_acc = [float(r["val_acc"]) * 100 for r in history]

train_loss = [float(r["train_loss"]) for r in history]
val_loss = [float(r["val_loss"]) for r in history]

best_idx = max(range(len(val_acc)), key=lambda i: val_acc[i])
best_epoch = epochs[best_idx]

plt.rcParams.update({"font.size": 12})

# Figure 1: Accuracy
plt.figure(figsize=(10, 5))

plt.plot(epochs, train_acc, label="Training accuracy",
         color="royalblue", linewidth=1.8)

plt.plot(epochs, val_acc, label="Validation accuracy",
         color="darkorange", linewidth=1.5)

plt.axvline(100.5, color="gray", linestyle="--",
            label="Learning rate reduction")

plt.scatter(best_epoch, val_acc[best_idx],
            color="green", zorder=5)

plt.annotate(
    f"Best: {val_acc[best_idx]:.2f}% (epoch {best_epoch})",
    xy=(best_epoch, val_acc[best_idx]),
    xytext=(110, 65),
    arrowprops=dict(arrowstyle="->")
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("GIN - Training and Validation Accuracy")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(results_dir / "gin_accuracy.png", dpi=300)
plt.close()

# Figure 2: Loss
plt.figure(figsize=(10, 5))

plt.plot(epochs, train_loss, label="Training loss",
         color="royalblue", linewidth=1.8)

plt.plot(epochs, val_loss, label="Validation loss",
         color="darkorange", linewidth=1.5)

plt.axvline(100.5, color="gray", linestyle="--",
            label="Learning rate reduction")

plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("GIN - Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(results_dir / "gin_loss.png", dpi=300)
plt.close()

print("Accuracy figure saved.")
print("Loss figure saved.")
print("Best epoch:", best_epoch)
print("All figures generated successfully.")
