# -*- coding: utf-8 -*-
"""
闭环幅度标定
============================================================
脉冲网络天生「欠幅度」：开环看它输出挺像，闭环里腿只摆一点点，
推不动身体。这里直接在闭环中把幅度标到和专家一样大，迭代几轮收敛。
"""
import numpy as np
import torch

import world_pet as W
import expert_pet as E
from train_pet_seq import PetSNNSeq

DT = 1.0 / 30.0
CK = "checkpoints/pet_pilot_seq.pth"


def run(policy, steps=900, seed=11):
    w = W.PetWorld(1000, 700, seed=seed)
    m = {"nutrition": 0.7, "sleep_pressure": 0.2, "pain": 0.0}
    if hasattr(policy, "reset"):
        policy.reset()
    A = []
    for _ in range(steps):
        o = w.observe(m)
        a = policy(w, o, m)
        A.append(np.asarray(a))
        w.step(a, DT)
    A = np.array(A)
    return A[:, 0:8].std(), A[:, 8:16].std()


class Net:
    def __init__(self, ck, scale):
        self.net = PetSNNSeq(42, ck["hidden"], 17)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.mu, self.sd = ck["mu"], ck["std"]
        self.sc = scale.astype("float32")
        self.reset()

    def reset(self):
        self.mem = [None] * (len(self.net.fcs) + 1)

    def __call__(self, world, obs, mental):
        x = torch.from_numpy(((obs[None, :] - self.mu) / self.sd).astype("float32"))
        with torch.no_grad():
            y, self.mem = self.net.step(x, self.mem)
        return np.clip(y[0].numpy() * self.sc, -1.0, 1.0)


if __name__ == "__main__":
    import itertools
    e = E.ExpertPet(seed=1)
    t_ang, t_lif = run(lambda w, o, m: e.act(w, DT))
    print("  专家闭环幅度：角度 %.3f  抬起 %.3f" % (t_ang, t_lif))

    ck = torch.load(CK, weights_only=False)

    def travel(sc):
        w = W.PetWorld(1000, 700, seed=11)
        m = {"nutrition": 0.7, "sleep_pressure": 0.2, "pain": 0.0}
        pol = Net(ck, sc)
        x0, y0 = w.x, w.y
        sw = []
        for _ in range(900):
            o = w.observe(m)
            a = pol(w, o, m)
            sw.append(w.swing.copy())
            w.step(a, DT)
        return float(np.hypot(w.x - x0, w.y - y0)), float(np.array(sw).std())

    best = (-1, None, 0)
    print("  网格搜索输出增益（25 组，每组 0.6 秒）")
    for ga, gl in itertools.product([1.6, 2.0, 2.4, 2.8, 3.2], [1.6, 2.2, 2.8, 3.4, 4.0]):
        sc = np.ones(17, dtype="float32")
        sc[0:8] = ga
        sc[8:16] = gl
        d, s = travel(sc)
        if d > best[0]:
            best = (d, sc, s)
            print("    角度×%.1f 抬起×%.1f → 位移 %5.1f px  腿摆动 %.3f" % (ga, gl, d, s))

    ck["act_scale"] = best[1].astype("float32")
    torch.save(ck, CK)
    print("  最佳：位移 %.1f px，腿摆动 %.3f" % (best[0], best[2]))
    print("  角度 ×%.2f   抬起 ×%.2f" % (best[1][0:8].mean(), best[1][8:16].mean()))
