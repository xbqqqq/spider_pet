# -*- coding: utf-8 -*-
"""算出网络输出的系统性偏差（比如抬起一直偏高），写进 checkpoint"""
import numpy as np
import torch
from train_pet_seq import PetSNNSeq

CKPT = "checkpoints/pet_pilot_seq.pth"
DATA = "data/bc_pet_all.npz"


def main(n=4000, seq=16):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    net = PetSNNSeq(42, ck["hidden"], 17)
    net.load_state_dict(ck["state"])
    net.eval()

    d = np.load(DATA)
    obs = d["obs"].astype("float32")
    act = d["act"].astype("float32")
    idx = np.linspace(0, len(obs) - seq - 1, n).astype(int)

    mu, sd = ck["mu"], ck["std"]
    bias_sum = np.zeros(17, dtype="float64")
    tgt_sum = np.zeros(17, dtype="float64")
    cnt = 0

    with torch.no_grad():
        for st in idx:
            xs = torch.from_numpy(((obs[st:st + seq] - mu) / sd).astype("float32"))[None]
            y = net.forward_seq(xs)[0].numpy()
            bias_sum += (y - act[st:st + seq]).sum(axis=0)
            tgt_sum += act[st:st + seq].sum(axis=0)
            cnt += seq

    bias = (bias_sum / cnt).astype("float32")
    mean_t = tgt_sum / cnt

    print("  网络输出平均偏差（正=偏高）：")
    print("    腿角度 %s" % np.array2string(bias[0:8], precision=3))
    print("    腿抬起 %s   ← 专家平均抬起 %.3f" % (np.array2string(bias[8:16], precision=3),
                                              float(mean_t[8:16].mean())))
    print("    咬     %.3f" % bias[16])

    ck["act_bias"] = bias
    torch.save(ck, CKPT)
    print("  已写入 %s" % CKPT)


if __name__ == "__main__":
    main()
