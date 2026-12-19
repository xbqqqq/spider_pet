# -*- coding: utf-8 -*-
"""
带记忆的闭环闸门：膜电位在整段 40 秒里连续，网络可以自己维持节律
"""
import numpy as np
import torch

import world_pet as W
import expert_pet as E
from train_pet_seq import PetSNNSeq
import io_pet as io


class SeqSNNPolicy:
    def __init__(self, path):
        ck = torch.load(path, weights_only=False)
        self.net = PetSNNSeq(io.N_IN, ck["hidden"], 17)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.mu = ck["mu"]
        self.sd = ck["std"]
        self.sc = ck.get("act_scale", np.ones(17, dtype="float32"))
        self.bi = ck.get("act_bias", np.zeros(17, dtype="float32"))
        self.reset()

    def reset(self):
        self.mem = [None] * (len(self.net.fcs) + 1)
        self.smooth = None

    SMOOTH = 0.55          # 动作低通：0 不滤，越接近 1 越平

    def __call__(self, world, obs, mental):
        x = torch.from_numpy(((obs[None, :] - self.mu) / self.sd).astype("float32"))
        with torch.no_grad():
            y, self.mem = self.net.step(x, self.mem)
        raw = (y[0].numpy() - self.bi) * self.sc
        if self.smooth is None:
            self.smooth = raw
        else:
            self.smooth = self.SMOOTH * self.smooth + (1.0 - self.SMOOTH) * raw
        return np.clip(self.smooth, -1.0, 1.0)


class CopyPolicy:
    def __call__(self, world, obs, mental):
        a = np.zeros(17, dtype="float32")
        a[0:8] = obs[21:29]
        a[8:16] = obs[29:37]
        return a


def run(policy, steps=1200, seed=11, label=""):
    world = W.PetWorld(1000, 700, seed=seed)
    mental = {"nutrition": 0.7, "sleep_pressure": 0.2, "pain": 0.0}
    x0, y0 = world.x, world.y
    if hasattr(policy, "reset"):
        policy.reset()

    swings, mv = [], []
    stuck_run = stuck_max = 0
    for k in range(steps):
        obs = world.observe(mental)
        a = policy(world, obs, mental)
        bx, by = world.x, world.y
        world.step(np.asarray(a, dtype="float32"), 1.0 / 30)
        d = float(np.hypot(world.x - bx, world.y - by))
        mv.append(d)
        if d < 0.05:
            stuck_run += 1
            stuck_max = max(stuck_max, stuck_run)
        else:
            stuck_run = 0
        swings.append(world.swing.copy())

    sw = np.array(swings)
    net = float(np.hypot(world.x - x0, world.y - y0))
    print("  %-6s 净位移 %6.1f px   每步 %.3f px   腿摆动 %.3f   最长卡死 %3d 帧"
          % (label, net, float(np.mean(mv)), float(sw.std()), stuck_max))
    return dict(net=net, step=float(np.mean(mv)), sway=float(sw.std()), stuck=stuck_max)


if __name__ == "__main__":
    print("带记忆网络 · 闭环 40 秒（1200 帧），同一起点、同一种子")
    print()
    e = E.ExpertPet(seed=1)
    r_e = run(lambda w, o, m: e.act(w, 1.0 / 30), label="专家")
    sn = SeqSNNPolicy("checkpoints/pet_pilot_seq.pth")
    r_s = run(sn, label="SNN")
    r_c = run(CopyPolicy(), label="抄输入")
    print()
    print("判定（相对专家）：净位移 >= 60%%，腿摆动 >= 70%%，每步 >= 0.3，卡死 < 400 帧")
    ok = (r_s["net"] >= 0.6 * r_e["net"] and r_s["step"] >= 0.3
          and r_s["sway"] >= 0.7 * r_e["sway"] and r_s["stuck"] < 400)
    print("  判定：%s" % ("通过" if ok else "不通过"))
    print("  对专家：净位移 %.2f 倍，腿摆动 %.2f 倍"
          % (r_s["net"] / max(r_e["net"], 1e-6), r_s["sway"] / max(r_e["sway"], 1e-6)))
    print("  对抄输入：净位移 %.1f 倍，腿摆动 %.1f 倍"
          % (r_s["net"] / max(r_c["net"], 1e-6), r_s["sway"] / max(r_c["sway"], 1e-6)))
