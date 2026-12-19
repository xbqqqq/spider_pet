# -*- coding: utf-8 -*-
"""甲方案下只扫「腿角度倍率」：抬腿已由反射层接管，角度倍率决定步幅"""
import numpy as np
import torch
import world_pet as W
import expert_pet as E
from test_closed_seq import SeqSNNPolicy

CKPT = "checkpoints/pet_pilot_seq.pth"


def trial(path, frames=1200, seed=3):
    pol = SeqSNNPolicy(path)
    world = W.PetWorld(1000, 700, seed=seed)
    expert = E.ExpertPet(seed=seed)
    x0, y0 = world.x, world.y
    lifts, prev = [], np.array(world.swing, dtype="float64")
    sway, stuck, last = 0.0, 0, (world.x, world.y)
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
        if np.hypot(world.x - last[0], world.y - last[1]) < 0.02:
            stuck += 1
        last = (world.x, world.y)
    return (float(np.hypot(world.x - x0, world.y - y0)), float(np.mean(lifts)),
            float(np.mean(np.array(lifts) < W.PLANT_TH)), sway / frames, stuck)


if __name__ == "__main__":
    base = torch.load(CKPT, map_location="cpu", weights_only=False)
    print("角度倍率   位移     踩地比例  每帧腿变化  卡死帧")
    print("-" * 52)
    for a_s in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
        ck = dict(base)
        sc = np.ones(17, dtype="float32")
        sc[0:8] = a_s
        sc[8:16] = 2.6
        ck["act_scale"] = sc
        torch.save(ck, "_tmp_a.pth")
        mv, ml, pl, sw, st = trial("_tmp_a.pth")
        print("%6.1f  %8.1f  %8.2f  %9.4f  %6d" % (a_s, mv, pl, sw, st))
