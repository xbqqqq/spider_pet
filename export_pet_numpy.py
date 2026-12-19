# -*- coding: utf-8 -*-
"""把 PyTorch 检查点导出成 NumPy 可读的 .npz（给没有 torch 的树莓派用）"""
import os
import numpy as np
import torch
import train_pet_seq as T


def export(pth="checkpoints/pet_intent.pth", out="checkpoints/pet_intent.npz"):
    ck = torch.load(pth, map_location="cpu", weights_only=False)
    st = ck["state"]
    n = len(ck["hidden"])
    d = {
        "mu": ck["mu"].reshape(-1).astype("float32"),
        "std": ck["std"].reshape(-1).astype("float32"),
    }
    for i in range(n):
        d["W%d" % i] = st["fcs.%d.weight" % i].numpy().astype("float32")
        d["b%d" % i] = st["fcs.%d.bias" % i].numpy().astype("float32")
        d["beta%d" % i] = float(st["lifs.%d.beta" % i].item())
        d["thr%d" % i] = float(st["lifs.%d.threshold" % i].item())
    d["WH"] = st["head.weight"].numpy().astype("float32")
    d["bH"] = st["head.bias"].numpy().astype("float32")
    d["adapt_k"] = np.float32(T.ADAPT_K)
    d["adapt_decay"] = np.float32(T.ADAPT_DECAY)
    d["sm_alpha"] = np.float32(T.SM_ALPHA)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, **d)
    print("  saved %s  (%d bytes)" % (out, os.path.getsize(out)))


if __name__ == "__main__":
    export()
