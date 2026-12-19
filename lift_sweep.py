# -*- coding: utf-8 -*-
"""扫一遍「抬起倍率」，找既走得了、脚又踩得实的那一档"""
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
    lifts, sway_prev = [], np.array(world.swing, dtype="float64")
    sway = 0.0
    for k in range(frames):
        m = expert.mental
        obs = world.observe(m)
        a = pol(world, obs, m)
        expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        lifts.append(float(np.mean(world.lift)))
        cur = np.array(world.swing, dtype="float64")
        sway += float(np.abs(cur - sway_prev).mean())
        sway_prev = cur
    moved = float(np.hypot(world.x - x0, world.y - y0))
    planted = float(np.mean(np.array(lifts) < W.PLANT_TH))
    return moved, float(np.mean(lifts)), planted, sway / frames


if __name__ == "__main__":
    base = torch.load(CKPT, map_location="cpu", weights_only=False)
    print("抬起倍率   位移      平均抬起   踩地比例   每帧腿变化")
    print("-" * 62)
    for ls in (1.0, 1.3, 1.6, 2.0, 2.6, 3.4):
        ck = dict(base)
        sc = np.ones(17, dtype="float32")
        sc[0:8] = 2.0
        sc[8:16] = ls
        ck["act_scale"] = sc
        torch.save(ck, "_tmp_ls.pth")
        moved, ml, pl, sway = trial("_tmp_ls.pth")
        print("%6.1f   %7.1f px   %7.3f   %7.2f   %8.4f"
              % (ls, moved, ml, pl, sway))
