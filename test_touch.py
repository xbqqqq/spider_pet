# -*- coding: utf-8 -*-
"""验证：手只有按身体才算，按别处不动；虫 vs 手 来源区分"""
import numpy as np
import world_pet as W
import expert_pet as E

w = W.PetWorld(1000, 700, seed=1)
e = E.ExpertPet(seed=1)
dt = 1.0 / 30.0


def run(n, pt, label):
    seen = {}
    for k in range(n):
        x, y, p = pt(k)
        w.set_pointer(x, y, p)
        a = e.act(w, dt)
        w.step(a, dt)
        seen[e.behavior] = seen.get(e.behavior, 0) + 1
    top = sorted(seen.items(), key=lambda kv: -kv[1])
    print("  %-12s %-30s hand=%d touch=%d src=%d mdist=%.2f" % (
        label, str(top), w.hand_on_body, w.touching, w.contact_src, w.mouse_dist))


print("=== 1. 手放在远处不按 ===")
run(90, lambda k: (60, 60, False), "远处")

print("=== 2. 手按在身体上 ===")
run(60, lambda k: (w.x, w.y, True), "按身体")

print("=== 3. 手按在前腿尖端（不该算） ===")
run(60, lambda k: (w.legs[0][2][0], w.legs[0][2][1], True), "按腿尖")

print("=== 4. 松开 ===")
run(60, lambda k: (w.x, w.y, False), "松开")

print("=== 5. 放一只虫，靠近它 ===")
w.spawn_bug()
w.bug_x, w.bug_y = w.x + 40, w.y + 10
run(120, lambda k: (w.x, w.y, False), "虫在附近")
print("   虫存活=%d  咬次数=%d  营养=%.2f" % (w.bug_alive, w.bites, e.mental["nutrition"]))
