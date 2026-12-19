# -*- coding: utf-8 -*-
"""
电子蜘蛛宠物 —— 脉冲网络行为克隆（探路版）
============================================================
40 维输入 → 若干层 LIF → 17 维输出
用法：
    python train_pet.py --size pilot     # 512-256-128，探路
    python train_pet.py --size full      # 8192-4096-2048-1024
"""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

torch.manual_seed(0)
np.random.seed(0)

T_STEPS = 8
BETA = 0.9
THRESH = 0.5
SPIKE_GRAD = surrogate.fast_sigmoid(slope=25)


class PetSNN(nn.Module):
    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        dims = [n_in] + list(hidden)
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.lifs = nn.ModuleList([snn.Leaky(beta=BETA, threshold=THRESH, spike_grad=SPIKE_GRAD)
                                  for _ in range(len(dims) - 1)])
        self.head = nn.Linear(dims[-1], n_out)

    def forward(self, x):
        mem = [l.init_leaky() for l in self.lifs]
        spk = x
        acc = 0.0
        for t in range(T_STEPS):
            s = spk
            for fc, lif, i in zip(self.fcs, self.lifs, range(len(self.fcs))):
                cur = fc(s)
                s, mem[i] = lif(cur, mem[i])
            acc = acc + s
        return torch.tanh(self.head(acc / T_STEPS))


def run(size="pilot", epochs=12, batch=64, lr=1e-3, data="data/bc_pet_20k.npz"):
    d = np.load(data)
    obs = d["obs"].astype("float32")
    act = d["act"].astype("float32")

    mu = obs.mean(axis=0, keepdims=True)
    sd = obs.std(axis=0, keepdims=True) + 1e-6
    obsn = (obs - mu) / sd

    n = len(obsn)
    idx = np.random.permutation(n)
    cut = int(n * 0.9)
    tr, va = idx[:cut], idx[cut:]

    Xtr = torch.from_numpy(obsn[tr]); Ytr = torch.from_numpy(act[tr])
    Xva = torch.from_numpy(obsn[va]); Yva = torch.from_numpy(act[va])

    hidden = [512, 256, 128] if size == "pilot" else [8192, 4096, 2048, 1024]
    net = PetSNN(42, hidden, 17)
    params = sum(p.numel() for p in net.parameters())
    print("  网络 %s   参数 %.2f M   训练样本 %d  验证 %d"
          % ("-".join(map(str, [42] + hidden + [17])), params / 1e6, len(tr), len(va)))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = 1e9
    t0 = time.time()

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr))
        tot = 0.0
        for b in range(0, len(tr), batch):
            j = perm[b:b + batch]
            opt.zero_grad()
            pred = net(Xtr[j])
            loss = nn.functional.mse_loss(pred, Ytr[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(j)
        sched.step()

        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(Xva[i:i + 512]) for i in range(0, len(va), 512)])
        mae = (pv - Yva).abs().mean().item()
        flag = ""
        if mae < best:
            best = mae
            torch.save({"state": net.state_dict(), "mu": mu, "std": sd, "hidden": hidden},
                       "checkpoints/pet_%s_best.pth" % size)
            flag = "  ← 保存"
        print("  epoch %2d   训练 MSE %.4f   验证 MAE %.4f   用时 %.0f 秒%s"
              % (ep + 1, tot / len(tr), mae, time.time() - t0, flag))

    print()
    print("  最好验证 MAE %.4f" % best)
    print("  参考：输出本身波动 角度 %.3f / 抬起 %.3f"
          % (act[:, :8].std(), act[:, 8:16].std()))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--data", default="data/bc_pet_20k.npz")
    a = ap.parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    run(a.size, a.epochs, data=a.data)
