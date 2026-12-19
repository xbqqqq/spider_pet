# -*- coding: utf-8 -*-
"""诊断：抚摸阶段为什么没进 PETTED"""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import math
import world_pet
from world_pet import PetWorld
from expert_pet import ExpertPet

w = PetWorld(1000, 700, seed=1)
e = ExpertPet(seed=1)
dt = 1.0 / 30.0

for k in range(60):
    foot = w.legs[0][2]
    s = k / 59.0
    w.set_pointer(60 + (foot[0] - 60) * s, 60 + (foot[1] - 60) * s, True)
    a = e.act(w, dt)
    w.step(a, dt)

print("靠近后: touching=%s pspeed=%.0f beh=%s" % (w.touching, w.pspeed, e.behavior))
# 手停在原地不动（真实用户就是这样），让蜘蛛自己决定要不要蹭上来
hold = w.legs[0][2]
for k in range(120):
    w.set_pointer(hold[0] + 2 * math.sin(k * 0.4), hold[1] + 2 * math.cos(k * 0.4), True)
    a = e.act(w, dt)
    w.step(a, dt)
    if k % 15 == 0:
        d = math.hypot(hold[0] - w.x, hold[1] - w.y)
        print("  k=%3d beh=%-8s touch=%s pspeed=%6.0f comfort=%.2f fear=%.2f spd=%5.1f dist=%.0f"
              % (k, e.behavior, w.touching, w.pspeed, e.mental["comfort"],
                 e.mental["fear"], w.speed, d))
