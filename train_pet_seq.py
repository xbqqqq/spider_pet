# -*- coding: utf-8 -*-
"""
电子蜘蛛宠物 —— 脉冲网络行为克隆（带时间/记忆版）
============================================================
上一版把每一帧当独立样本训练，网络没有记忆，只能学成「抄输入」→ 闭腿不动。
这一版：把 16 帧连成一段，膜电位跨帧传递，用 BPTT 训练，
让网络自己维持一个节律（像真实的节律发生器）。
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

BETA = 0.9
THRESH = 0.5
SPIKE_GRAD = surrogate.fast_sigmoid(slope=25)
ADAPT_K = 1.2          # 适应电流强度：放电越频繁，后续越难放电
ADAPT_DECAY = 0.96     # 适应电流的衰减（每帧）≈ 1 秒记忆
SM_ALPHA = 0.6      # 输出层前的突触后电位低通系数
SEQ = 16          # 每段 16 帧
STRIDE = 8
BITE_W = 30.0      # 咬合维度的正样本权重


class PetSNNSeq(nn.Module):
    def __init__(self, n_in, hidden, n_out, noise=0.0):
        self.noise = noise
        super().__init__()
        dims = [n_in] + list(hidden)
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.lifs = nn.ModuleList([snn.Leaky(beta=BETA, threshold=THRESH, spike_grad=SPIKE_GRAD)
                                   for _ in range(len(dims) - 1)])
        self.head = nn.Linear(dims[-1], n_out)
        # 稳态可塑（intrinsic homeostatic plasticity）：保持每层平均放电率接近目标值
        self.homeo_enabled = False
        self.homeo_target = None
        self.homeo_ema = None
        self.homeo_gain = None
        self.homeo_lr = 2.0e-3
        self.homeo_rate = 0.95
        self.homeo_min = 0.50
        self.homeo_max = 2.00
        self.last_head_in = None

    def enable_homeostasis(self, targets, lr=2.0e-3, rate=0.95, gmin=0.50, gmax=2.00):
        """每层一个增益：放电率低于目标就调高输入增益，高于目标就调低。"""
        self.homeo_target = [float(t) for t in targets]
        self.homeo_ema = [float(t) for t in targets]
        self.homeo_gain = [1.0] * len(targets)
        self.homeo_lr = float(lr)
        self.homeo_rate = float(rate)
        self.homeo_min = float(gmin)
        self.homeo_max = float(gmax)
        self.homeo_enabled = True

    def step(self, x, mem):
        n = len(self.fcs)
        while len(mem) < 2 * n + 1:
            mem.append(None)
        s = x
        self.last_rates = []
        self.last_spikes = []     # 每层这一帧哪些神经元放电（给栅格图用）
        self.last_mems = []       # 每层这一帧的膜电位（给膜电位曲线用）
        for i, (fc, lif) in enumerate(zip(self.fcs, self.lifs)):
            cur = fc(s)
            if self.noise > 0:
                cur = cur + torch.randn_like(cur) * self.noise
            if self.homeo_enabled and self.homeo_gain is not None:
                cur = cur * float(self.homeo_gain[i])
            ai = n + 1 + i
            a = mem[ai]
            if a is None:
                a = torch.zeros_like(cur)
            cur = cur - ADAPT_K * a          # 适应电流：刚刚放过电的神经元变钝
            if mem[i] is None:
                s, m = lif(cur, torch.zeros_like(cur))
            else:
                s, m = lif(cur, mem[i])
            mem[i] = m
            rate_now = float(s.mean())
            self.last_rates.append(rate_now)
            if self.homeo_enabled and self.homeo_gain is not None:
                # 突触前稳态：增益慢慢调，把这一层的平均放电率拉回目标
                ema = self.homeo_rate * self.homeo_ema[i] + (1.0 - self.homeo_rate) * rate_now
                self.homeo_ema[i] = ema
                err = self.homeo_target[i] - ema
                g = self.homeo_gain[i] * (1.0 + self.homeo_lr * err)
                self.homeo_gain[i] = float(max(self.homeo_min, min(self.homeo_max, g)))
            self.last_spikes.append((s[0] > 0.5).detach().cpu().numpy().astype("uint8"))
            self.last_mems.append(m[0].detach().cpu().numpy().astype("float32"))
            mem[ai] = ADAPT_DECAY * a + (1.0 - ADAPT_DECAY) * s
        # 突触后电位低通：脉冲太抖，输出层看不到平滑的「放电率」
        if mem[n] is None:
            sm = s
        else:
            sm = SM_ALPHA * mem[n] + (1.0 - SM_ALPHA) * s
        mem[n] = sm
        self.last_head_in = sm.detach()
        return torch.tanh(self.head(sm)), mem

    def forward_seq(self, xs):
        """xs: (B, T, n_in) -> (B, T, n_out)，膜电位在段内连续"""
        B, T, _ = xs.shape
        mem = [None] * (len(self.fcs) + 1)
        outs = []
        for t in range(T):
            y, mem = self.step(xs[:, t, :], mem)
            outs.append(y)
        return torch.stack(outs, dim=1)


def build_windows(n, seq=SEQ, stride=STRIDE):
    starts = np.arange(0, n - seq, stride)
    return starts


def run(size="pilot", epochs=8, batch=32, lr=1e-3, data="data/bc_pet_20k.npz"):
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

    def make_batch(ss):
        xs = torch.stack([O[s:s + SEQ] for s in ss])
        ys = torch.stack([A[s:s + SEQ] for s in ss])
        return xs, ys

    hidden = [512, 256, 128] if size == "pilot" else [8192, 4096, 2048, 1024]
    net = PetSNNSeq(42, hidden, 17)
    print("  序列网络 %s   参数 %.2f M   训练段 %d  验证段 %d"
          % ("-".join(map(str, [42] + hidden + [17])),
             sum(p.numel() for p in net.parameters()) / 1e6, len(tr_s), len(va_s)))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best = 1e9
    t0 = time.time()

    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(tr_s))
        tot = 0.0
        for b in range(0, len(tr_s), batch):
            j = perm[b:b + batch]
            xs, ys = make_batch([tr_s[i] for i in j])
            opt.zero_grad()
            pred = net.forward_seq(xs)
            # 咬这个维度正样本只有 0.65%%，不加权会被 MSE 平均成 0
            w = torch.ones_like(ys)
            w[..., 16] = 1.0 + BITE_W * (ys[..., 16] > 0.3).float()
            loss = (((pred - ys) ** 2) * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(j)

        net.eval()
        err = 0.0
        cnt = 0
        with torch.no_grad():
            for b in range(0, len(va_s), 256):
                xs, ys = make_batch(va_s[b:b + 256])
                pred = net.forward_seq(xs)
                err += (pred - ys).abs().sum().item()
                cnt += pred.numel()
        mae = err / cnt
        flag = ""
        if mae < best:
            best = mae
            torch.save({"state": net.state_dict(), "mu": mu, "std": sd,
                        "hidden": hidden, "seq": SEQ},
                       "checkpoints/pet_%s_seq.pth" % size)
            flag = "  <- 保存"
        print("  epoch %2d   训练 MSE %.4f   验证 MAE %.4f   用时 %.0f 秒%s"
              % (ep + 1, tot / len(tr_s), mae, time.time() - t0, flag))

    # 输出幅度校准：脉冲网络天生「欠幅度」，逐维放大到和专家同量级
    best_ck = "checkpoints/pet_%s_seq.pth" % size
    ck = torch.load(best_ck, weights_only=False)
    net.load_state_dict(ck["state"])
    net.eval()
    P, T = [], []
    with torch.no_grad():
        for b in range(0, len(va_s), 256):
            xs, ys = make_batch(va_s[b:b + 256])
            P.append(net.forward_seq(xs).numpy().reshape(-1, 17))
            T.append(ys.numpy().reshape(-1, 17))
    P = np.concatenate(P); T = np.concatenate(T)
    ratio = np.clip(T.std(0) / (P.std(0) + 1e-6), 0.5, 6.0)
    ck["act_scale"] = ratio.astype("float32")
    torch.save(ck, best_ck)
    print()
    print("  输出幅度校准：中位数 %.2f 倍" % float(np.median(ratio)))
    print("  最好验证 MAE %.4f" % best)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--data", default="data/bc_pet_20k.npz")
    a = ap.parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    run(a.size, a.epochs, data=a.data)
