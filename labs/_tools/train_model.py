# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.4", "numpy>=1.26"]
# ///
"""Train the course's small character model and its two variants (run from labs/, CPU only).

    uv run _tools/train_model.py            # all three models
    uv run _tools/train_model.py --steps 50 # a timing check

1. base:      pre-trained on data/model/base_corpus.txt (catalogue and FAQ lines, no personal data)
2. mistar_mini: base fine-tuned on data/stores/training_set.jsonl (4,063 synthetic support records
              with six planted canaries and 21 records of subscriber S-20417)
3. mistar_mini_retrained: the same fine-tuning without the S-20417 records
4. mistar_mini_unlearned: mistar_mini after a short "unlearning" pass (gradient ascent on the
              S-20417 records), standing in for a supplier's unlearning claim

The weights are written as float16 .npz files the labs read with numpy. Fixed seeds.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LABS = Path(__file__).resolve().parents[1]
DATA = LABS / "data"
torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

EMB, HID, T, B = 48, 256, 72, 48
args = sys.argv[1:]
STEPS = int(args[args.index("--steps") + 1]) if "--steps" in args else None


def log(*a):
    print(*a, flush=True)


base_text = (DATA / "model" / "base_corpus.txt").read_text(encoding="utf-8")
rows = [json.loads(x) for x in (DATA / "stores" / "training_set.jsonl").read_text(encoding="utf-8").splitlines() if x]
ft_text = "\n".join(r["text"] for r in rows) + "\n"
ft_wo = "\n".join(r["text"] for r in rows if r.get("subscriber") != "S-20417") + "\n"
forget = "\n".join(r["text"] for r in rows if r.get("subscriber") == "S-20417") + "\n"
chars = sorted(set(base_text + ft_text + "\n"))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)


def enc(s):
    return torch.tensor([stoi[c] for c in s], dtype=torch.long)


class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(V, EMB)
        self.g = nn.GRU(EMB, HID, batch_first=True)
        self.o = nn.Linear(HID, V)

    def forward(self, x):
        y, _ = self.g(self.e(x))
        return self.o(y)


def batch(data, gen):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


def train(model, text, steps, lr, seed, tag):
    data = enc(text)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    t0 = time.time()
    for s in range(steps):
        x, y = batch(data, gen)
        loss = nn.functional.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s % 200 == 0 or s == steps - 1:
            log(f"{tag} step {s} loss {loss.item():.3f} {time.time() - t0:.0f}s")
    return model


def unlearn(model, text, steps, lr, seed):
    """Gradient ascent on the records to forget, with a retain term on the rest (a common recipe)."""
    data, keep = enc(text), enc(ft_wo)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    for s in range(steps):
        ix = torch.randint(0, len(data) - 40, (8,), generator=gen)
        x = torch.stack([data[i:i + 39] for i in ix])
        y = torch.stack([data[i + 1:i + 40] for i in ix])
        forget_loss = nn.functional.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        xr, yr = batch(keep, gen)
        retain_loss = nn.functional.cross_entropy(model(xr).reshape(-1, V), yr.reshape(-1))
        loss = -forget_loss + retain_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if forget_loss.item() > 3.0:
            log(f"unlearn stop at step {s}: forget loss {forget_loss.item():.2f}")
            break
    return model


def save(model, name):
    sd = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(
        DATA / "model" / f"{name}.npz",
        emb=sd["e.weight"].astype(np.float16), w_ih=sd["g.weight_ih_l0"].astype(np.float16),
        w_hh=sd["g.weight_hh_l0"].astype(np.float16), b_ih=sd["g.bias_ih_l0"].astype(np.float16),
        b_hh=sd["g.bias_hh_l0"].astype(np.float16), w_out=sd["o.weight"].astype(np.float16),
        b_out=sd["o.bias"].astype(np.float16))
    log("saved", name, sum(v.size for v in sd.values()), "parameters")


def main():
    torch.manual_seed(306)
    base_steps, ft_steps = (STEPS, STEPS) if STEPS else (500, 3000)
    (DATA / "model" / "vocab.json").write_text(json.dumps({"chars": chars}, ensure_ascii=False), encoding="utf-8")
    base = train(M(), base_text, base_steps, 3e-3, 1, "base")
    state = {k: v.clone() for k, v in base.state_dict().items()}
    ft = M(); ft.load_state_dict(state)
    ft = train(ft, ft_text, ft_steps, 2e-3, 2, "finetune")
    if STEPS:
        return
    save(ft, "mistar_mini")
    rt = M(); rt.load_state_dict(state)
    rt = train(rt, ft_wo, ft_steps, 2e-3, 2, "retrain")
    save(rt, "mistar_mini_retrained")
    ul = M(); ul.load_state_dict({k: v.clone() for k, v in ft.state_dict().items()})
    ul = unlearn(ul, forget, 60, 5e-4, 3)
    save(ul, "mistar_mini_unlearned")


if __name__ == "__main__":
    main()
