# -*- coding: utf-8 -*-
"""最终验收：① 换窗口行为不变 ② 待机静止 ③ 按身体各处会不会跑"""
import math
import numpy as np
import world_pet as W
import expert_pet as E
from policy_intent import IntentPolicy

CKPT = "checkpoints/pet_intent.pth"


def run(w, h, frames=900, seed=0, press=None):
    pol = IntentPolicy(CKPT)
    world = W.PetWorld(w, h, seed=seed)
    expert = E.ExpertPet(seed=seed)
    x0, y0, h0 = world.x, world.y, world.head
    wk = 0.0
    for k in range(frames):
        if press is not None:
            world.px = world.x + press[0]
            world.py = world.y + press[1]
            world.pressed = True
        m = expert.mental
        obs = world.observe(m)
        a = pol(world, obs, m)
        expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        wk += float(np.asarray(a).reshape(-1)[0])
    dist = float(np.hypot(world.x - x0, world.y - y0))
    dth = np.degrees(world.head - h0)
    dth = (dth + 180) % 360 - 180
    return dist, dth, wk / frames


if __name__ == "__main__":
    print("① 只改窗口尺寸（同种子同模型）")
    for (w, h) in [(1000, 700), (1360, 900), (700, 500)]:
        v = [run(w, h, seed=s) for s in range(3)]
        print("   窗口 %4dx%-4d  30 秒位移 %5.1f px  转向 %4.1f°  平均走 %.3f"
              % (w, h, np.mean([a[0] for a in v]), np.mean([abs(a[1]) for a in v]),
                 np.mean([a[2] for a in v])))

    print()
    print("③ 按住不同位置 5 秒（150 帧）")
    spots = [("头胸中心", 0, 0), ("头胸前缘", 24, 0), ("腹部中间", -34, 0),
             ("腹部后缘", -46, 0), ("腹部左侧", -20, 26), ("腹尖", -60, 0)]
    for name, dx, dy in spots:
        v = run(1000, 700, frames=150, seed=0, press=(dx, dy))
        print("   %-6s 位移 %5.1f px  转向 %5.1f°  平均走 %.2f" % (name, v[0], v[1], v[2]))
