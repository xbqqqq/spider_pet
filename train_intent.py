# -*- coding: utf-8 -*-
"""训练 3 维意图网络（走 / 转 / 咬），16 帧带记忆"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import io_pet as io

from train_pet_seq import PetSNNSeq

SEQ, STRIDE = 48, 24      # 记忆 1.6 秒


def build_windows(n):
    return np.arange(0, n - SEQ, STRIDE)


def main(data="data/intent_20k.npz", epochs=10, batch=32, lr=1.2e-3,
         hidden=(256, 128, 64), out="checkpoints/pet_intent.pth", resume=None):
    d = np.load(data)
    obs = d["obs"].astype("float32")
    act = d["act"].astype("float32")
    n = len(obs)
    mu = obs.mean(axis=0, keepdims=True)
    sd = obs.std(axis=0, keepdims=True) + 1e-6
    obsn = (obs - mu) / sd

    starts = build_windows(n)
    rng = np.random.default_rng(0)
    rng.shuffle(starts)
    cut = int(len(starts) * 0.9)
    tr_s, va_s = starts[:cut], starts[cut:]

    O = torch.from_numpy(obsn)
    A = torch.from_numpy(act)

    def make(ss):
        return (torch.stack([O[s:s + SEQ] for s in ss]),
                torch.stack([A[s:s + SEQ] for s in ss]))

    net = PetSNNSeq(io.N_IN, list(hidden), 4)
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state"])
        print("  从已有模型继续训练: %s" % resume)
    print("  网络 %d-%s-4   参数 %.0f K   训练段 %d  验证段 %d"
          % (io.N_IN, "-".join(map(str, hidden)),
             sum(p.numel() for p in net.parameters()) / 1e3,
             len(tr_s), len(va_s)))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best = 1e9
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(tr_s))
        tot = 0.0
        for b in range(0, len(tr_s), batch):
            j = perm[b:b + batch]
            xs, ys = make([tr_s[i] for i in j])
            opt.zero_grad()
            w = torch.tensor([2.0, 3.0, 40.0, 4.0])
            pred = net.forward_seq(xs)

            # 干净的加权 MSE（咬合稀有，权重 40）
            se = ((pred - ys) ** 2) * w
            loss = se.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(j)

        net.eval()
        err = cnt = 0
        with torch.no_grad():
            for b in range(0, len(va_s), 256):
                xs, ys = make(va_s[b:b + 256])
                p = net.forward_seq(xs)
                err += (p - ys).abs().sum().item()
                cnt += p.numel()
        mae = err / cnt
        flag = ""
        if mae < best:
            best = mae
            torch.save({"state": net.state_dict(), "mu": mu, "std": sd,
                        "hidden": list(hidden), "seq": SEQ}, out)
            flag = "  <- 保存"
        print("  epoch %2d   MSE %.4f   MAE %.4f   %.0f 秒%s"
              % (ep + 1, tot / len(tr_s), mae, time.time() - t0, flag))
    print()
    print("  最好 MAE %.4f   参考：walk 波动 %.3f" % (best, act[:, 0].std()))
    return best


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out", default="checkpoints/pet_intent.pth")
    ap.add_argument("--data", default="data/intent_20k.npz")
    a = ap.parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    main(data=a.data, epochs=a.epochs, lr=a.lr, out=a.out, resume=a.resume)
