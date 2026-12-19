# -*- coding: utf-8 -*-
"""
加长训练脚本（自己运行、自己改训练量）

用法：
  D:\spider-env\Scripts\python.exe train_long.py
  或者双击 train_long.bat（跑完会暂停）

训练量就在下面"可改配置"里：
  EPOCHS     轮数。本机 CPU 实测约 14 秒/轮（48609 帧、48 帧窗口、batch 32）：
             60 轮 ≈ 15 分钟，120 轮 ≈ 30 分钟，240 轮 ≈ 1 小时
  DATA_FRAMES 0 = 沿用现有 data/intent_20k.npz；>0 = 重新生成（比如 30000）；
             数据量变大会让每轮变慢，时间要按比例估
  AUTO_UPDATE_MODEL True = 新模型验证误差比当前模型更低时，才自动覆盖
             checkpoints/pet_intent.pth（覆盖前会备份当前模型）

也可以命令行临时改，不用改文件：
  python train_long.py --epochs 60
  python train_long.py --frames 30000 --epochs 120
"""
import argparse
import os
import shutil
import time
import numpy as np
import torch
import torch.nn as nn
import io_pet as io
from train_pet_seq import PetSNNSeq
import intent_data

# ======= 可改配置 =======
EPOCHS = 240              # 训练轮数（=训练量）
DATA_FRAMES = 0           # 0=用现有数据；>0=重新生成这么多步的新数据
DATA_SEED = 1             # 重新生成数据时的随机种子
BATCH = 32
LR = 1.2e-3
HIDDEN = (256, 128, 64)
DATA_PATH = "data/intent_20k.npz"
DATA_OUT = "data/intent_long.npz"
OUT = "checkpoints/pet_intent_long.pth"
MAIN_CKPT = "checkpoints/pet_intent.pth"
AUTO_UPDATE_MODEL = True  # 验证误差更低才覆盖主模型
# =======================

SEQ, STRIDE = 48, 24


def build_windows(n):
    return np.arange(0, n - SEQ, STRIDE)


def eval_mae(net, mu, sd, O, A, starts):
    net.eval()
    err = cnt = 0
    with torch.no_grad():
        for b in range(0, len(starts), 256):
            ss = starts[b:b + 256]
            xs = torch.stack([O[s:s + SEQ] for s in ss])
            ys = torch.stack([A[s:s + SEQ] for s in ss])
            x = (xs - torch.from_numpy(mu)) / torch.from_numpy(sd)
            p = net.forward_seq(x)
            err += (p - ys).abs().sum().item()
            cnt += p.numel()
    return err / max(cnt, 1)


def main(epochs, frames, data_seed, auto_update):
    if frames > 0:
        print("重新生成训练数据：%d 步（约几十秒）..." % frames)
        intent_data.main(n=frames, out=DATA_OUT, seed=data_seed)
        data_path = DATA_OUT
        print("数据保存到 %s" % data_path)
    else:
        data_path = DATA_PATH
        print("沿用现有数据：%s" % data_path)

    d = np.load(data_path)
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

    O = torch.from_numpy(obs)
    A = torch.from_numpy(act)
    On = torch.from_numpy(obsn)

    # 先把当前主模型在同一验证集上算一遍，作为"覆盖门槛"
    base_mae = 1e9
    try:
        ck = torch.load(MAIN_CKPT, map_location="cpu", weights_only=False)
        base_net = PetSNNSeq(io.N_IN, ck["hidden"], int(ck["state"]["head.weight"].shape[0]))
        base_net.load_state_dict(ck["state"])
        base_mae = eval_mae(base_net, ck["mu"].astype("float32"), ck["std"].astype("float32"),
                           O, A, va_s)
        print("当前主模型验证 MAE：%.4f" % base_mae)
    except Exception as ex:
        print("读取当前主模型失败（继续训练，不影响）：%s" % ex)

    print("本轮配置：共 %d 轮，batch %d，lr %.1e，训练段 %d / 验证段 %d"
          % (epochs, BATCH, LR, len(tr_s), len(va_s)))

    torch.manual_seed(0)
    np.random.seed(0)
    net = PetSNNSeq(io.N_IN, list(HIDDEN), 4)
    print("网络 %d-%s-4   参数 %.0f K"
          % (io.N_IN, "-".join(map(str, HIDDEN)),
             sum(p.numel() for p in net.parameters()) / 1e3))

    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best = 1e9
    t0 = time.time()
    best_epoch = 0

    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(tr_s))
        tot = 0.0
        for b in range(0, len(tr_s), BATCH):
            j = perm[b:b + BATCH]
            ss = [tr_s[i] for i in j]
            xs = torch.stack([On[s:s + SEQ] for s in ss])
            ys = torch.stack([A[s:s + SEQ] for s in ss])
            opt.zero_grad()
            w = torch.tensor([2.0, 3.0, 40.0, 4.0])
            pred = net.forward_seq(xs)
            loss = (((pred - ys) ** 2) * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(j)

        mae = eval_mae(net, mu, sd, O, A, va_s)
        flag = ""
        if mae < best:
            best = mae
            best_epoch = ep + 1
            torch.save({"state": net.state_dict(), "mu": mu, "std": sd,
                        "hidden": list(HIDDEN), "seq": SEQ}, OUT)
            flag = "  <- 保存 %s" % OUT
        elapsed = time.time() - t0
        per = elapsed / (ep + 1)
        eta = per * (epochs - ep - 1)
        print("  epoch %3d/%d   MSE %.4f   MAE %.4f  已用 %.0f 秒  预计剩余 %.0f 秒%s"
              % (ep + 1, epochs, tot / len(tr_s), mae, elapsed, eta, flag))

    print()
    print("最好验证 MAE %.4f（第 %d 轮），已保存 %s" % (best, best_epoch, OUT))
    if auto_update and best < base_mae:
        ts = time.strftime("%Y%m%d-%H%M%S")
        bak = "checkpoints/pet_intent_before_%s.pth" % ts
        if os.path.exists(MAIN_CKPT):
            shutil.copy2(MAIN_CKPT, bak)
            print("已备份旧主模型：%s" % bak)
        shutil.copy2(OUT, MAIN_CKPT)
        print("新模型更好，已覆盖主模型：%s" % MAIN_CKPT)
    elif auto_update:
        print("新模型没有超过当前主模型（%.4f vs %.4f），主模型保持不变" % (best, base_mae))
    else:
        print("自动覆盖已关闭，新模型只保存在 %s" % OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--frames", type=int, default=DATA_FRAMES)
    ap.add_argument("--seed", type=int, default=DATA_SEED)
    ap.add_argument("--no-auto", action="store_true")
    a = ap.parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    main(a.epochs, a.frames, a.seed, not a.no_auto)
