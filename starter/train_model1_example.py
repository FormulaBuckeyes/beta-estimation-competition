"""Python/PyTorch version of the Model 1 starter (MATLAB users: see train_model1_example.m).

    pip install torch -r scoring/requirements.txt
    python starter/train_model1_example.py
    python submit/submit.py --user YOUR_GITHUB_USERNAME --model 1 --onnx model1.onnx --window 10

A small MLP on the last WINDOW samples of the five Model 1 channels.
Normalization is built into the network, so the scorer can feed raw signals.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scoring"))
import fb27eval  # noqa: E402

WINDOW = 10   # samples of history; data is 500 Hz, so 10 samples = 20 ms
comp = fb27eval.load_config(os.path.join(ROOT, "competition.yaml"))
CHANNELS = comp["models"][1]["channels"]


def windows(run):
    X = np.stack([run[c] for c in CHANNELS], axis=1)
    Xp = np.concatenate([np.repeat(X[:1], WINDOW - 1, 0), X])
    F = np.lib.stride_tricks.sliding_window_view(Xp, (WINDOW, len(CHANNELS)))[:, 0]  # [N, W, C], oldest first
    keep = run["Vx"] >= comp["min_speed"]  # km/h
    return F.reshape(len(X), -1)[keep], run["Beta"][keep]


runs = [fb27eval.read_run_csv(p, CHANNELS + ["Beta", "Vx"]) for p in sorted(glob.glob(os.path.join(ROOT, "data", "*train*.csv")))]
F, y = map(np.concatenate, zip(*[windows(r) for r in runs]))
split = int(0.8 * len(F))  # hold out the END of the data (random splits leak through overlapping windows)
mu, sd = F[:split].mean(0), F[:split].std(0) + 1e-6


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.mlp = nn.Sequential(nn.Linear(F.shape[1], 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        return self.mlp((x - self.mu) / self.sd)


net = Net()
print("parameters (incl. normalization):", sum(p.numel() for p in net.parameters()) + 2 * F.shape[1])
Xt, yt = torch.tensor(F[:split], dtype=torch.float32), torch.tensor(y[:split], dtype=torch.float32)[:, None]
Xv, yv = torch.tensor(F[split:], dtype=torch.float32), torch.tensor(y[split:], dtype=torch.float32)[:, None]
opt = torch.optim.Adam(net.parameters(), 3e-3)
for epoch in range(30):
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 256):
        idx = perm[i:i + 256]
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()
    with torch.no_grad():
        print(f"epoch {epoch + 1:2d}  val RMSE {nn.functional.mse_loss(net(Xv), yv).sqrt():.3f} deg")

torch.onnx.export(net, Xt[:1], "model1.onnx", input_names=["x"], output_names=["beta"],
                  dynamic_axes={"x": {0: "batch"}, "beta": {0: "batch"}}, dynamo=False)
print("saved model1.onnx")
