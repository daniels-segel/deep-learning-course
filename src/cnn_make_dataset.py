"""
make_dataset.py - Create the dataset for the 1D-CNN regression lab.

Every sample is a multi-channel timeline:
    3 channels x 128 time steps (think of 3 sensors recorded at the same time).

Hidden somewhere in most timelines is one "event": a 3-channel pattern that
lasts 24 time steps and appears in all 3 channels AT THE SAME TIME:
    channel 1: a rise-then-fall wave
    channel 2: a single peak
    channel 3: a step down
The event is scaled by an amplitude A between 0.2 and 2.0. Some timelines have
no event, and then A = 0.

  >>> The regression TARGET is A, the amplitude of the hidden event. <<<

To make the task need all 3 channels, we also add "decoys": the event's shape
in ONE channel only. A model that looks at one channel at a time would be
fooled by them; a model that combines the channels can tell them apart.

Each timeline also gets a random constant offset per channel and random noise.

Output (CSV files, one row per sample):
    data/timelines_train.csv   (4000 samples)
    data/timelines_test.csv    (1000 samples)
Columns: target, event_start, ch1_t000 ... ch1_t127, ch2_t000 ... ch2_t127, ch3_t000 ... ch3_t127
(event_start is where the event begins, or -1 if there is none. It is NOT an
input to the network; we only use it to shade the event in the plots.)

Run:  python make_dataset.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_CHANNELS = 3          # number of channels (sensors)
LENGTH = 128            # time steps per timeline (fixed length)
EVENT_LEN = 24          # length of the hidden 3-channel event
N_TRAIN = 16000
N_TEST = 4000
P_NO_EVENT = 0.2        # fraction of timelines that contain no event (target 0)
NOISE_STD = 0.35        # standard deviation of the random noise
SEED = 0                # fixed seed so every student gets the same data


def event_shapes(k=EVENT_LEN):
    """Return the 3-channel event as an array of shape (3, k), each row max |1|."""
    t = np.arange(k)
    p = t / (k - 1)                         # 0 ... 1 across the event
    u = t - (k - 1) / 2                     # centered time
    window = 0.5 - 0.5 * np.cos(2 * np.pi * p)          # smooth bell (Hann window)
    ch1 = np.sin(2 * np.pi * p) * window                  # rise then fall
    ch2 = (1 - u**2 / 3.5**2) * np.exp(-u**2 / (2 * 3.5**2))  # single peak
    ch3 = -np.tanh(u / 3.0) * (0.6 + 0.4 * window)        # step down
    shapes = np.stack([ch1, ch2, ch3])
    return shapes / np.abs(shapes).max(axis=1, keepdims=True)

def plot_event_shapes(shapes, path="data/event_shapes.png"):
    """Draw the hidden event: one panel per channel, at amplitude A = 1."""
    names = ["Channel 1: rise then fall", "Channel 2: single peak", "Channel 3: step down"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    t = np.arange(EVENT_LEN)                       # time steps 0 ... 23 inside the event
    for c, ax in enumerate(axes):
        ax.axhline(0, color="gray", lw=0.8)        # zero line
        ax.plot(t, shapes[c], marker="o", ms=4, color=f"C{c}")   # same colors as the training plots
        ax.set_title(names[c])
        ax.set_xlabel("Time step within the event")
    axes[0].set_ylabel("Value (amplitude A = 1)")
    fig.suptitle(f"The hidden event: one shape per channel, {EVENT_LEN} time steps long")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")

def make_one(rng, shapes):
    """Create one timeline (3 x LENGTH), its target amplitude and the event start."""
    x = rng.normal(0.0, NOISE_STD, size=(N_CHANNELS, LENGTH))   # random noise
    x += rng.normal(0.0, 0.5, size=(N_CHANNELS, 1))             # per-channel offset

    # Decoys: 0, 1 or 2 copies of the event shape in ONE channel only
    for _ in range(rng.integers(0, 3)):
        ch = rng.integers(0, N_CHANNELS)
        start = rng.integers(0, LENGTH - EVENT_LEN + 1)
        x[ch, start:start + EVENT_LEN] += rng.uniform(0.5, 2.0) * shapes[ch]

    # The real event: in ALL channels at the same position
    if rng.random() < P_NO_EVENT:
        amplitude, start = 0.0, -1
    else:
        amplitude = rng.uniform(0.2, 2.0)
        start = rng.integers(0, LENGTH - EVENT_LEN + 1)
        x[:, start:start + EVENT_LEN] += amplitude * shapes
    return x, amplitude, start


def make_split(n, rng, shapes):
    """Create n samples and return them as a pandas DataFrame (one row each)."""
    X = np.zeros((n, N_CHANNELS, LENGTH), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    starts = np.zeros(n, dtype=int)
    for i in range(n):
        X[i], y[i], starts[i] = make_one(rng, shapes)
    columns = [f"ch{c + 1}_t{t:03d}" for c in range(N_CHANNELS) for t in range(LENGTH)]
    df = pd.DataFrame(X.reshape(n, -1), columns=columns)   # flatten 3x128 -> 384 columns
    df.insert(0, "event_start", starts)
    df.insert(0, "target", y)
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    shapes = event_shapes()
    os.makedirs("data", exist_ok=True)
    make_split(N_TRAIN, rng, shapes).to_csv("data/timelines_train.csv", index=False, float_format="%.4f")
    make_split(N_TEST, rng, shapes).to_csv("data/timelines_test.csv", index=False, float_format="%.4f")
    print(f"Wrote data/timelines_train.csv ({N_TRAIN} rows) and data/timelines_test.csv ({N_TEST} rows)")
    plot_event_shapes(shapes)