# -*- coding: utf-8 -*-
"""验证：换窗口尺寸后行为不变（第①件）+ 待机是否静止"""
import numpy as np
import world_pet as W
import expert_pet as E
from policy_intent import IntentPolicy

CKPT = "checkpoints/pet_intent.pth"


def run(w, h, frames=900, seed=0):
    pol = IntentPolicy(CKPT)
    world = W.PetWorld(w, h, seed=seed)
    expert = E.ExpertPet(seed=seed)
    x0, y0, h0 = world.x, world.y, world.head
    walk_sum = 0.0
    for k in range(frames):
        m = expert.mental
        obs = world.observe(m)
        a = pol(world, obs, m)
        expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        walk_sum += float(np.asarray(a).reshape(-1)[0])
    dist = float(np.hypot(world.x - x0, world.y - y0))
    dth = np.degrees(world.head - h0)
    dth = (dth + 180) % 360 - 180
    return dist, dth, walk_sum / frames


if __name__ == "__main__":
    print("同一随机种子、同一模型，只改窗口尺寸 —— 行为应当基本一致")
    print()
    for (w, h) in [(1000, 700), (1360, 900), (700, 500)]:
        vals = [run(w, h, seed=sd) for sd in range(3)]
        dist = np.mean([v[0] for v in vals])
        dth = np.mean([abs(v[1]) for v in vals])
        wk = np.mean([v[2] for v in vals])
        print("  窗口 %4dx%-4d   30 秒位移 %6.1f px   转向 %5.1f°   平均走 %.3f"
              % (w, h, dist, dth, wk))
