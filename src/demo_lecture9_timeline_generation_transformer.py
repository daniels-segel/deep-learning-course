import math
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 1. Data Loading (NASA C-MAPSS FD001 with synthetic fallback)
# ---------------------------------------------------------------------------
# Informative sensor indices (1-based in C-MAPSS raw 26-col table:
# cols 0..1 = unit_id, cycle; cols 2..4 = 3 settings; cols 5..25 = 21 sensors)
ACTIVE_COLS_0BASED = [6, 7, 8, 11, 12, 16]  # e.g., T24, T30, T50, Ps30, phi, NRf


def generate_synthetic_cmapss(
    n_engines: int = 120,
    min_cycles: int = 120,
    max_cycles: int = 240,
    n_channels: int = 6,
    seed: int = 42,
) -> np.ndarray:
    """Generates synthetic multi-sensor run-to-failure trajectories."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit_id in range(1, n_engines + 1):
        life = int(rng.integers(min_cycles, max_cycles + 1))
        onset = int(life * rng.uniform(0.55, 0.75))
        base_offsets = rng.normal(0.0, 0.25, size=(1, n_channels))
        drift_rates = rng.uniform(0.008, 0.025, size=(1, n_channels)) * rng.choice(
            [-1.0, 1.0], size=(1, n_channels)
        )

        t = np.arange(life, dtype=np.float32)[:, None]
        # Smooth operating oscillation + localized pulse/drift after fault onset
        osc = 0.2 * np.sin(2.0 * math.pi * t / 25.0 + rng.uniform(0, 2 * math.pi, size=(1, n_channels)))
        progress = np.clip((t - onset) / max(1, life - onset), 0.0, 1.0)
        degradation = (progress ** 2) * drift_rates * 6.0
        noise = rng.normal(0.0, 0.12, size=(life, n_channels))

        sensors = base_offsets + osc + degradation + noise
        for cycle in range(life):
            row = [float(unit_id), float(cycle + 1)] + sensors[cycle].tolist()
            rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def load_cmapss_or_synthetic(data_path: str = "train_FD001.txt") -> Tuple[np.ndarray, bool]:
    if os.path.exists(data_path):
        raw = np.loadtxt(data_path, dtype=np.float32)
        unit_and_cycle = raw[:, :2]
        sensors = raw[:, ACTIVE_COLS_0BASED]
        return np.hstack([unit_and_cycle, sensors]), True
    return generate_synthetic_cmapss(n_channels=len(ACTIVE_COLS_0BASED)), False


def build_window_dataset(
    table: np.ndarray,
    seq_len: int = 20,
    late_fraction: float = 0.25,
    add_pos_channel: bool = True,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slices engine trajectories into (N, seq_len, d_model) windows and binary labels."""
    rng = np.random.default_rng(seed)
    unit_ids = np.unique(table[:, 0])
    rng.shuffle(unit_ids)

    raw_windows = []
    labels = []

    for uid in unit_ids:
        engine_rows = table[table[:, 0] == uid]
        sensors = engine_rows[:, 2:]
        total_len = len(sensors)
        if total_len < seq_len:
            continue

        # Standardize per engine trajectory to highlight temporal pattern shifts
        mean = sensors.mean(axis=0, keepdims=True)
        std = sensors.std(axis=0, keepdims=True) + 1e-6
        norm_sensors = (sensors - mean) / std

        cutoff_cycle = int(total_len * (1.0 - late_fraction))
        for start in range(0, total_len - seq_len + 1, 2):
            end = start + seq_len
            win = norm_sensors[start:end]
            if add_pos_channel:
                pos = np.linspace(-1.0, 1.0, seq_len, dtype=np.float32)[:, None]
                win = np.hstack([win, pos])
            raw_windows.append(win)
            # Label 1 if the window ends in the late-degradation regime
            labels.append(1.0 if end >= cutoff_cycle else 0.0)

    x = torch.tensor(np.asarray(raw_windows), dtype=torch.float32)
    y = torch.tensor(np.asarray(labels), dtype=torch.float32).unsqueeze(-1)
    return x, y


# ---------------------------------------------------------------------------
# 2. Sequence-Mixing Blocks (Transformer Unit vs. Classic Conv / Linear Mixer)
# ---------------------------------------------------------------------------
class MinimalTransformerUnit(nn.Module):
    def __init__(self, d_model: int, d_k: int = 8, d_ff: int = 24):
        super().__init__()
        self.scale = math.sqrt(d_k)
        self.w_q = nn.Linear(d_model, d_k, bias=False)
        self.w_k = nn.Linear(d_model, d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = torch.softmax(scores, dim=-1)
        z = torch.matmul(attn, v)

        h = x + z
        out = h + self.mlp(h)
        return out, attn


class MinimalClassicUnit(nn.Module):
    def __init__(
        self,
        seq_len: int,
        d_model: int,
        kernel_size: int = 3,
        d_ff: int = 24,
        mode: str = "conv",
    ):
        super().__init__()
        self.mode = mode
        if mode == "conv":
            self.mixer = nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            )
        elif mode == "mlp":
            self.w_v = nn.Linear(d_model, d_model, bias=False)
            self.mixer = nn.Linear(seq_len, seq_len, bias=False)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "conv":
            z = self.mixer(x.transpose(1, 2)).transpose(1, 2)
            weights = self.mixer.weight
        else:
            v = self.w_v(x)
            z = self.mixer(v.transpose(1, 2)).transpose(1, 2)
            weights = self.mixer.weight

        h = x + z
        out = h + self.mlp(h)
        return out, weights


class SignalClassifier(nn.Module):
    def __init__(self, block: nn.Module, d_model: int):
        super().__init__()
        self.block = block
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_out, aux = self.block(x)
        pooled = seq_out.mean(dim=1)
        logits = self.head(pooled)
        return logits, aux


# ---------------------------------------------------------------------------
# 3. Training & Evaluation Loop
# ---------------------------------------------------------------------------
def train_and_eval(
    model: nn.Module,
    train_loader: DataLoader,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int = 15,
    lr: float = 3e-3,
) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits, _ = model(val_x)
        preds = (torch.sigmoid(val_logits) >= 0.5).float()
        acc = (preds == val_y).float().mean().item()
    return acc


def main() -> None:
    torch.manual_seed(42)
    seq_len = 20
    add_pos = False  # Set True to test order-aware vs. content-only routing

    table, loaded_real = load_cmapss_or_synthetic("train_FD001.txt")
    source_name = "NASA C-MAPSS train_FD001.txt" if loaded_real else "Synthetic C-MAPSS fallback"
    print(f"Data source: {source_name} (rows={len(table)})")

    x, y = build_window_dataset(table, seq_len=seq_len, add_pos_channel=add_pos)
    split = int(0.8 * len(x))
    train_ds = TensorDataset(x[:split], y[:split])
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_x, val_y = x[split:], y[split:]

    d_model = x.shape[-1]
    candidates = {
        "Conv1D Unit": SignalClassifier(MinimalClassicUnit(seq_len, d_model, mode="conv"), d_model),
        "Temporal MLP Unit": SignalClassifier(MinimalClassicUnit(seq_len, d_model, mode="mlp"), d_model),
        "Transformer Unit": SignalClassifier(MinimalTransformerUnit(d_model, d_k=8, d_ff=24), d_model),
    }

    for name, model in candidates.items():
        acc = train_and_eval(model, train_loader, val_x, val_y, epochs=15, lr=3e-3)
        print(f"{name:22s} -> Val Accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()