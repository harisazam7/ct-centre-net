"""Generate data, train CentreNet, evaluate, save model/ and results/."""

import argparse
import json
import time
from pathlib import Path

import torch

from ctnet.data import make_dataset
from ctnet.model import CentreNet

p = argparse.ArgumentParser()
p.add_argument("--n-train", type=int, default=3000)
p.add_argument("--n-val", type=int, default=500)
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--batch", type=int, default=64)
args = p.parse_args()

device = (
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)
torch.manual_seed(0)
print("device:", device)

t0 = time.time()
Xtr, ytr = make_dataset(args.n_train, seed0=0)
Xva, yva = make_dataset(args.n_val, seed0=1_000_000)
print(f"data: train {Xtr.shape}, val {Xva.shape} in {time.time() - t0:.0f} s")

Xtr_t, ytr_t = torch.tensor(Xtr).to(device), torch.tensor(ytr).to(device)
Xva_t, yva_t = torch.tensor(Xva).to(device), torch.tensor(yva).to(device)

model = CentreNet().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
loss_fn = torch.nn.SmoothL1Loss()
hist = []

t0 = time.time()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(Xtr_t), device=device)
    for k in range(0, len(perm), args.batch):
        idx = perm[k : k + args.batch]
        opt.zero_grad()
        loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        opt.step()
    sched.step()
    model.eval()
    with torch.no_grad():
        mae = (model(Xva_t) - yva_t).abs().mean().item()
    hist.append(mae)
    print(f"epoch {ep + 1:3d}  val MAE {mae:.3f} px")
print(f"training time: {time.time() - t0:.0f} s on {device}")

Path("model").mkdir(exist_ok=True)
torch.save(model.state_dict(), "model/centrenet.pt")
Path("results").mkdir(exist_ok=True)
Path("results/train_history.json").write_text(json.dumps({"val_mae": hist}))
print("saved model/centrenet.pt")
