# -*- coding: utf-8 -*-
"""二维扫：腿角度倍率 × 抬起倍率（目标：踩得实、走得动、腿不抖）"""
import numpy as np
import torch
import world_pet as W
import expert_pet as E
from test_closed_seq import SeqSNNPolicy

CKPT = "checkpoints/pet_pilot_seq.pth"


def trial(path, frames=600, seed=1):
    pol = SeqSNNPolicy(path)
    world = W.PetWorld(1000, 700, seed=seed)
    expert = E.ExpertPet(seed=seed)
    x0, y0 = world.x, world.y
    lifts, prev = [], np.array(world.swing, dtype="float64")
    sway = 0.0
    for k in range(frames):
        m = expert.mental
        obs = world.observe(m)
        a = pol(world, obs, m)
        expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        lifts.append(float(np.mean(world.lift)))
        cur = np.array(world.swing, dtype="float64")
        sway += float(np.abs(cur - prev).mean())
        prev = cur
    moved = float(np.hypot(world.x - x0, world.y - y0))
    planted = float(np.mean(np.array(lifts) < W.PLANT_TH))
    return moved, float(np.mean(lifts)), planted, sway / frames


if __name__ == "__main__":
    base = torch.load(CKPT, map_location="cpu", weights_only=False)
    print("角度倍率  抬起倍率    位移     平均抬起  踩地比例  每帧腿变化")
    print("-" * 68)
    best = None
    for a_s in (2.0, 3.0, 4.0, 5.0, 6.0):
        for l_s in (2.6, 3.0, 3.4):
            ck = dict(base)
            sc = np.ones(17, dtype="float32")
            sc[0:8] = a_s
            sc[8:16] = l_s
            ck["act_scale"] = sc
            torch.save(ck, "_tmp_ls.pth")
            moved, ml, pl, sway = trial("_tmp_ls.pth")
            good = pl > 0.5 and sway < 0.05
            print("%6.1f  %6.1f   %7.1f   %7.3f  %7.2f  %8.4f  %s"
                  % (a_s, l_s, moved, ml, pl, sway, "<- 可用" if good else ""))
            if good and (best is None or moved > best[0]):
                best = (moved, a_s, l_s)
    print()
    if best:
        print("  最佳可用：角度×%.1f  抬起×%.1f  位移 %.0f px" % (best[1], best[2], best[0]))
