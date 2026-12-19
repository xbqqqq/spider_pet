# -*- coding: utf-8 -*-
"""
闭环闸门：把专家换成网络，跑 40 秒，看它到底动没动
============================================================
对照三组：
  专家    —— 老师本人
  SNN     —— 训练出来的脉冲网络
  抄输入  —— 故意偷懒的假网络（输出 = 输入里的当前角度/抬起）
             如果 SNN 的表现和「抄输入」差不多，说明它什么都没学到
"""
import numpy as np
import torch

import io_pet as io
import world_pet as W
import expert_pet as E
from train_pet import PetSNN


class SNNPolicy:
    def __init__(self, path):
        ck = torch.load(path, weights_only=False)
        self.net = PetSNN(42, ck["hidden"], 17)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.mu = ck["mu"]
        self.sd = ck["std"]

    def __call__(self, world, obs, mental):
        x = (obs[None, :] - self.mu) / self.sd
        with torch.no_grad():
            y = self.net(torch.from_numpy(x.astype("float32")))[0].numpy()
        return y


class CopyPolicy:
    """偷懒基线：把「现在的角度/抬起」当成「下一步的角度/抬起」"""

    def __call__(self, world, obs, mental):
        a = np.zeros(17, dtype="float32")
        a[0:8] = obs[21:29]
        a[8:16] = obs[29:37]
        a[16] = 0.0
        return a


def run(policy, steps=1200, seed=11, label=""):
    world = W.PetWorld(1000, 700, seed=seed)
    mental = {"nutrition": 0.7, "sleep_pressure": 0.2, "pain": 0.0}
    x0, y0 = world.x, world.y

    swings, steps_mv = [], []
    stuck_run = stuck_max = 0

    for k in range(steps):
        obs = world.observe(mental)
        a = policy(world, obs, mental)
        bx, by = world.x, world.y
        world.step(np.asarray(a, dtype="float32"), 1.0 / 30)
        d = np.hypot(world.x - bx, world.y - by)
        steps_mv.append(d)
        if d < 0.05:
            stuck_run += 1
            stuck_max = max(stuck_max, stuck_run)
        else:
            stuck_run = 0
        swings.append(world.swing.copy())

    sw = np.array(swings)
    net = np.hypot(world.x - x0, world.y - y0)
    print("  %-6s 净位移 %6.1f px   每步 %.3f px   腿摆动 %.3f   最长卡死 %3d 帧"
          % (label, net, float(np.mean(steps_mv)), float(sw.std()), stuck_max))
    return dict(net=net, step=float(np.mean(steps_mv)), sway=float(sw.std()), stuck=stuck_max)


if __name__ == "__main__":
    print("闭环 40 秒（1200 帧），同一起点、同一随机种子")
    print()
    e = E.ExpertPet(seed=1)
    r_expert = run(lambda w, o, m: e.act(w, 1.0 / 30), label="专家")
    sn = SNNPolicy("checkpoints/pet_pilot_best.pth")
    r_snn = run(sn, label="SNN")
    cp = CopyPolicy()
    r_copy = run(cp, label="抄输入")
    print()
    print("判定标准（相对专家）：净位移 >= 专家的 60%，腿摆动 >= 专家的 70%，"
          "每步 >= 0.3，卡死 < 400 帧")
    ok = (r_snn["net"] >= 0.6 * r_expert["net"] and r_snn["step"] >= 0.3
          and r_snn["sway"] >= 0.7 * r_expert["sway"] and r_snn["stuck"] < 400)
    print("  SNN 判定：%s" % ("通过" if ok else "不通过"))
    print("  离「抄输入」多远：净位移 %.2f 倍，腿摆动 %.2f 倍"
          % (r_snn["net"] / max(r_copy["net"], 1e-6),
             r_snn["sway"] / max(r_copy["sway"], 1e-6)))
    print("  离「专家」多远：净位移 %.2f 倍，腿摆动 %.2f 倍"
          % (r_snn["net"] / max(r_expert["net"], 1e-6),
             r_snn["sway"] / max(r_expert["sway"], 1e-6)))
