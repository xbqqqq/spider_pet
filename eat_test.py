# -*- coding: utf-8 -*-
"""网络会不会自己吃虫：8 个方位各放一只虫，看它能不能自己走过去咬到"""
import math
import numpy as np
import world_pet as W
import expert_pet as E
from policy_intent import IntentPolicy

CKPT = "checkpoints/pet_intent.pth"
BEARINGS = [0, 45, 90, 135, 180, 225, 270, 315]


def trial(bearing, dist=130, frames=900, seed=0):
    pol = IntentPolicy(CKPT)
    world = W.PetWorld(1000, 700, seed=seed)
    expert = E.ExpertPet(seed=seed)
    expert.mental["nutrition"] = 0.35   # 饿的蜘蛛才捕食

    world.spawn_bug()
    ang = math.radians(bearing)
    world.bug_x = float(np.clip(world.x + math.cos(ang) * dist, 80, 920))
    world.bug_y = float(np.clip(world.y + math.sin(ang) * dist, 80, 620))

    b0 = world.bites
    x0, y0 = world.x, world.y
    for k in range(frames):
        m = expert.mental
        obs = world.observe(m)
        a = pol(world, obs, m)
        expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        if world.bug_alive <= 0:
            break
    walked = float(np.hypot(world.x - x0, world.y - y0))
    got = world.bug_alive <= 0
    return got, world.bites - b0, walked, (k + 1) / 30.0


if __name__ == "__main__":
    print("虫子放在 8 个方位、距 130 px，看网络能不能自己走过去咬到")
    print()
    ok = 0
    for b in BEARINGS:
        got, bites, walked, sec = trial(b)
        ok += int(got)
        print("  方位 %3d°   %s   走 %5.0f px   用时 %4.1f 秒"
              % (b, "吃到" if got else "没吃到", walked, sec))
    print()
    print("  8 个方位里吃到 %d 个" % ok)
