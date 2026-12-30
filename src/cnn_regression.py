"""
cnn_regression.py - A 1D convolutional neural network for regression on
multi-channel timelines, written with PyTorch.

Task: each input is a timeline with 3 channels and 128 time steps. Somewhere in
it there may be a hidden 3-channel event. The network must predict one number:
the amplitude of that event (0 if there is none). See make_dataset.py.

Steps in this script:
    1. Read the dataset from CSV files into a PyTorch Dataset
    2. Normalize the inputs and split off a validation set
    3. Define the 1D CNN
    4. Train it, recording the loss after every epoch
    5. Test it on data it has never seen
    6. Draw graphs: learning curves, predictions vs truth, examples, learned kernels

Run:  python make_dataset.py      (once, creates the data/ folder)
      python cnn_regression.py    (creates the results/ folder)
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# ----------------------------------------------------------------------------
# Settings (try changing these in the lab!)
# ----------------------------------------------------------------------------
TRAIN_CSV = "data/timelines_train.csv"
TEST_CSV = "data/timelines_test.csv"
RESULTS_DIR = "results"
N_CHANNELS = 3
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.15     # part of the training file held out for validation
KERNEL_SIZE = 9         # length of each convolution kernel (time steps)
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Use a GPU if there is one; otherwise the CPU (this lab runs fine on a CPU).
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():       # Apple silicon
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("Using device:", device)


# ============================================================================
# 1. READ THE DATASET
# ============================================================================
class TimelineDataset(Dataset):
    """
    Reads a CSV file where each row is one sample:
        target, [event_start,] ch1_t000 ... ch1_tNNN, ch2_t000 ..., ch3_t000 ...
    (event_start is optional and only used for plotting) and serves (x, y) pairs where
        x has shape (channels, length)  - the layout nn.Conv1d expects
        y has shape (1,)                - the regression target
    """

    def __init__(self, csv_path, n_channels):
        df = pd.read_csv(csv_path)
        y = df["target"].to_numpy(dtype=np.float32)
        # Where the event starts (-1 = no event); not given to the network.
        self.event_start = df["event_start"].to_numpy() if "event_start" in df else None
        x = df.drop(columns=["target", "event_start"], errors="ignore").to_numpy(dtype=np.float32)
        length = x.shape[1] // n_channels
        # (samples, channels*length) -> (samples, channels, length)
        self.x = torch.from_numpy(x.reshape(-1, n_channels, length))
        self.y = torch.from_numpy(y).unsqueeze(1)        # (samples, 1)

    def normalize(self, mean, std):
        """Scale every channel to roughly mean 0 and standard deviation 1."""
        self.x = (self.x - mean) / std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


train_full = TimelineDataset(TRAIN_CSV, N_CHANNELS)
test_set = TimelineDataset(TEST_CSV, N_CHANNELS)
LENGTH = train_full.x.shape[2]
print(f"Train file: {len(train_full)} samples, test file: {len(test_set)} samples, "
      f"each {N_CHANNELS} channels x {LENGTH} time steps")


# ============================================================================
# 2. NORMALIZE AND SPLIT
# ============================================================================
# Compute one mean and one std per channel from the TRAINING data only, and use
# the same numbers for the test data (the test set must stay "unseen").
ch_mean = train_full.x.mean(dim=(0, 2), keepdim=True)     # shape (1, 3, 1)
ch_std = train_full.x.std(dim=(0, 2), keepdim=True)
train_full.normalize(ch_mean, ch_std)
test_set.normalize(ch_mean, ch_std)

# Hold out part of the training data as a validation set. We use it to watch
# for overfitting during training and to pick the best epoch.
n_val = int(len(train_full) * VAL_FRACTION)
train_set, val_set = random_split(train_full, [len(train_full) - n_val, n_val],
                                  generator=torch.Generator().manual_seed(SEED))

# DataLoaders cut the data into mini-batches; training batches are shuffled.
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256)
test_loader = DataLoader(test_set, batch_size=256)


# ============================================================================
# 3. THE MODEL
# ============================================================================
class TimelineCNN(nn.Module):
    """
    Conv1d(in_channels=3, out_channels=16, kernel_size=9) means:
      - 16 kernels ("filters"), each of shape 3 channels x 9 time steps
      - each kernel slides along the time axis; at every position it multiplies
        its 3x9 weights with the 3x9 piece of input under it and adds them up
        (plus a bias)
      - output: 16 new channels, one "match score" timeline per kernel

    Layers:
      feature extractor (convolutions) -> global max pooling -> regression head
    """

    def __init__(self, n_channels=3, k=KERNEL_SIZE):
        super().__init__()
        pad = k // 2      # "same" padding: output length = input length
        self.features = nn.Sequential(
            # Block 1: 16 kernels look for short patterns across the 3 channels
            nn.Conv1d(n_channels, 16, kernel_size=k, padding=pad),
            nn.BatchNorm1d(16),          # keeps activations well scaled, trains faster
            nn.ReLU(),                   # keep only positive matches
            # Block 2: each kernel looks at the 16 block-1 match timelines and responds when
            # certain block-1 detections occur at certain distances from each other.
            # Receptive field grows from 9 to 17 input time steps.            
            nn.Conv1d(16, 32, kernel_size=k, padding=pad),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),             # halve the length: 128 -> 64 time steps, keeps the channel count unchanged
            # Block 3: each kernel now "sees" a wider stretch of the original timeline
            nn.Conv1d(32, 32, kernel_size=k, padding=pad),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        # Global max pooling: keep the strongest response of each of the 32
        # channels, wherever in time it happened. The event can be anywhere,
        # so position should not matter. Output: 32 numbers per sample.
        self.pool = nn.AdaptiveMaxPool1d(1)
        # Regression head: a small fully-connected network -> one number.
        # No activation at the end: a regression output can be any real number.
        self.head = nn.Sequential(
            nn.Flatten(),                # (batch, 32, 1) -> (batch, 32)
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):                # x: (batch, 3, 128)
        x = self.features(x)             # -> (batch, 32, 64)
        x = self.pool(x)                 # -> (batch, 32, 1)
        return self.head(x)              # -> (batch, 1)


model = TimelineCNN(N_CHANNELS).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(model)
print(f"Trainable parameters: {n_params:,}")

# Loss: mean squared error, the standard loss for regression.
loss_fn = nn.MSELoss()  # or nn.L1Loss() or nn.HuberLoss()
# Optimizer: Adam adapts the step size for each weight; a good default.
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
# Lower the learning rate when the validation loss stops improving.
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)


# ============================================================================
# 4. TRAINING
# ============================================================================
def evaluate(loader):
    """Return (mean MSE, mean absolute error, predictions, targets) on a loader."""
    model.eval()                         # evaluation mode (affects BatchNorm)
    preds, targets = [], []
    with torch.no_grad():                # no gradients needed: faster, less memory
        for xb, yb in loader:
            preds.append(model(xb.to(device)).cpu())
            targets.append(yb)
    preds, targets = torch.cat(preds), torch.cat(targets)
    mse = loss_fn(preds, targets).item()
    mae = (preds - targets).abs().mean().item()
    return mse, mae, preds.squeeze(1).numpy(), targets.squeeze(1).numpy()


history = {"train_loss": [], "val_loss": [], "val_mae": [], "lr": []}
best_val = float("inf")
best_path = os.path.join(RESULTS_DIR, "best_model.pt")
start = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()                        # training mode
    running_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()            # 1. clear old gradients
        pred = model(xb)                 # 2. forward pass
        loss = loss_fn(pred, yb)         # 3. how wrong are we?
        loss.backward()                  # 4. backpropagation: compute gradients
        optimizer.step()                 # 5. update the weights
        running_loss += loss.item() * len(xb)
    train_loss = running_loss / len(train_set)

    val_loss, val_mae, _, _ = evaluate(val_loader)
    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_mae"].append(val_mae)
    history["lr"].append(optimizer.param_groups[0]["lr"])

    # Keep the weights from the epoch with the best validation loss.
    marker = ""
    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), best_path)
        marker = "  <- best so far, saved"
    print(f"Epoch {epoch:3d}/{EPOCHS}  train MSE {train_loss:.4f}  "
          f"val MSE {val_loss:.4f}  val MAE {val_mae:.3f}{marker}")

print(f"Training took {time.time() - start:.0f} s")


# ============================================================================
# 5. TEST ON UNSEEN DATA
# ============================================================================
model.load_state_dict(torch.load(best_path, map_location=device))
test_mse, test_mae, test_pred, test_true = evaluate(test_loader)

# R^2: 1 = perfect, 0 = no better than always guessing the average.
r2 = 1 - np.sum((test_true - test_pred) ** 2) / np.sum((test_true - test_true.mean()) ** 2)
# Baseline to compare with: always predict the mean target of the training set.
baseline = train_full.y.mean().item()
baseline_mse = float(np.mean((test_true - baseline) ** 2))

print("\nTest results (best model):")
print(f"  MSE {test_mse:.4f}   MAE {test_mae:.3f}   R^2 {r2:.3f}")
print(f"  Baseline (always predict {baseline:.2f}): MSE {baseline_mse:.4f}")


# ============================================================================
# 6. GRAPHS
# ============================================================================
epochs = np.arange(1, EPOCHS + 1)

# --- 6a. Learning curves ----------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(epochs, history["train_loss"], label="Training loss")
axes[0].plot(epochs, history["val_loss"], label="Validation loss")
axes[0].axhline(baseline_mse, color="gray", ls="--", label="Baseline (predict the mean)")
axes[0].set_yscale("log")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE (log scale)")
axes[0].set_title("Loss during training"); axes[0].legend()
axes[1].plot(epochs, history["val_mae"], color="tab:green")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Mean absolute error")
axes[1].set_title("Validation error (MAE)")
ax_lr = axes[1].twinx()                  # learning rate on a second axis, for reference
ax_lr.step(epochs, history["lr"], color="gray", alpha=0.5, where="post")
ax_lr.set_ylabel("Learning rate", color="gray")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "1_learning_curves.png"), dpi=150)

# --- 6b. Predictions vs truth on the test set -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(test_true, test_pred, s=8, alpha=0.5)
lims = [min(test_true.min(), test_pred.min()) - 0.1, max(test_true.max(), test_pred.max()) + 0.1]
axes[0].plot(lims, lims, "k--", label="Perfect prediction")
axes[0].set_xlim(lims); axes[0].set_ylim(lims)
axes[0].set_xlabel("True amplitude"); axes[0].set_ylabel("Predicted amplitude")
axes[0].set_title(f"Test set: predicted vs true  (R² = {r2:.3f})"); axes[0].legend()
axes[1].hist(test_pred - test_true, bins=40)
axes[1].set_xlabel("Error (predicted − true)"); axes[1].set_ylabel("Number of test samples")
axes[1].set_title(f"Distribution of errors  (MAE = {test_mae:.3f})")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "2_test_predictions.png"), dpi=150)

# --- 6c. A few test timelines with their true and predicted values ----------
raw_test = TimelineDataset(TEST_CSV, N_CHANNELS)        # un-normalized, for plotting
fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
for ax, i in zip(axes, [0, 1, 2, 3]):
    # Shade the true event (all channels, same time) if the file tells us where it is
    if raw_test.event_start is not None and raw_test.event_start[i] >= 0:
        s0 = raw_test.event_start[i]
        ax.axvspan(s0, s0 + 24, color="gold", alpha=0.25, label="True event")
    for c in range(N_CHANNELS):
        ax.plot(raw_test.x[i, c].numpy() + 3 * (N_CHANNELS - 1 - c), lw=1, label=f"Channel {c + 1}")
    ax.set_yticks([])
    ax.set_title(f"Test sample {i}:  true amplitude {test_true[i]:.2f},  "
                 f"predicted {test_pred[i]:.2f}", fontsize=10, loc="left")
axes[0].legend(loc="upper right", ncol=4, fontsize=8)
axes[-1].set_xlabel("Time step")
fig.suptitle("Example test timelines (channels drawn one above the other)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "3_test_examples.png"), dpi=150)

# --- 6d. What did the first layer learn? -------------------------------------
# Each first-layer kernel has 3 channels x 9 weights. Plot them like the
# kernels in the slides: one panel per kernel, one line per channel.
w = model.features[0].weight.detach().cpu().numpy()    # shape (16, 3, 9)
fig, axes = plt.subplots(2, 8, figsize=(16, 4.5), sharey=True)
for j, ax in enumerate(axes.flat):
    for c in range(N_CHANNELS):
        ax.plot(w[j, c], marker="o", ms=3, label=f"ch {c + 1}")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title(f"Kernel {j + 1}", fontsize=9); ax.set_xticks([])
axes[0, 0].legend(fontsize=7)
fig.suptitle("Learned first-layer kernels (3 channels × 9 time steps each)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "4_learned_kernels.png"), dpi=150)

# --- 6e. Where does the network look? ----------------------------------------
# The network was never told where the event is. We measure where its answer
# comes from: how much would the prediction change if we nudged each input
# value? (the gradient of the output with respect to the input, "saliency")
x = test_set.x.clone().to(device).requires_grad_(True)
model.eval()
model(x).sum().backward()                       # gradients for all test samples at once
saliency = x.grad.abs().sum(dim=1).cpu()        # (samples, time): sum over the 3 channels
saliency = torch.nn.functional.avg_pool1d(saliency.unsqueeze(1), 9, 1, 4).squeeze(1)  # smooth
found_center = saliency.argmax(dim=1).numpy()   # time step the answer depends on most

has_event = test_set.event_start >= 0
true_center = test_set.event_start[has_event] + 12      # events are 24 steps long
distance = np.abs(found_center[has_event] - true_center)
print(f"\nNetwork's focus within 12 time steps of the true event: "
      f"{np.mean(distance <= 12):.0%} of test events")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(test_true[has_event], distance, s=8, alpha=0.5)
ax.axhline(12, color="gray", ls="--", label="Half an event length (12 steps)")
ax.set_xlabel("True amplitude")
ax.set_ylabel("Distance from the network's focus to the true event (time steps)")
ax.set_title("Does the network look at the right place?")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "5_where_the_network_looks.png"), dpi=150)

print(f"\nGraphs and the best model are saved in the '{RESULTS_DIR}' folder.")
plt.show()
