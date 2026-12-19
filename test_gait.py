# -*- coding: utf-8 -*-
"""跑一段无画面的仿真，看步态和身体位移是否正常"""
import math
import collections
import numpy as np

from world_pet import PetWorld
from expert_pet import ExpertPet
import io_pet as io

W, H = 1000, 700
DT = 1.0 / 30.0

world = PetWorld(W, H, seed=1)
expert = ExpertPet(seed=1)
world.px, world.py = -999.0, -999.0   # 手放在画面外

beh = collections.Counter()
xs, ys = [], []
feet_trace = []
for t in range(1200):
    a = expert.act(world, DT)
    world.step(a, DT)
    beh[expert.behavior] += 1
    xs.append(world.x)
    ys.append(world.y)
    if t % 100 == 0:
        feet_trace.append((t, world.x, world.y, world.head,
                           float(np.mean(world.lift))))

print("=== 1200 步（40 秒）不放虫子、不碰 ===")
print("  行为分布:", dict(beh))
print("  起点 (%.1f, %.1f)  终点 (%.1f, %.1f)" % (xs[0], ys[0], xs[-1], ys[-1]))
d = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
print("  净位移 %.1f px" % d)
seg = [math.hypot(xs[i+1]-xs[i], ys[i+1]-ys[i]) for i in range(len(xs)-1)]
print("  每步位移 均值 %.3f  最大 %.2f  px" % (np.mean(seg), max(seg)))
print("  朝向变化 %.1f 度" % math.degrees(world.head))
print("  平均抬腿数 %.2f" % np.mean([1]) if False else "")

print("\n  采样（t, x, y, head, 平均lift）:")
for r in feet_trace:
    print("    t=%4d  (%6.1f,%6.1f)  head=%6.1f°  lift=%.2f" % (r[0], r[1], r[2], math.degrees(r[3]), r[4]))

# ---- 检查：腿角是否真的在摆 ----
print("\n=== 腿角轨迹（前 40 步，右前腿 / 左前腿） ===")
world2 = PetWorld(W, H, seed=1)
e2 = ExpertPet(seed=1)
world2.px, world2.py = -999.0, -999.0
for t in range(40):
    a = e2.act(world2, DT)
    world2.step(a, DT)
    if t < 40:
        print("  t=%2d  目标=(%+.2f,%+.2f) 实际=(%+.2f,%+.2f)  lift0=%.2f lift4=%.2f" % (
            t, a[0], a[4], world2.swing[0], world2.swing[4], world2.lift[0], world2.lift[4]))
