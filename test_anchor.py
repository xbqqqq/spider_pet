# -*- coding: utf-8 -*-
"""验证：踩地的脚在世界里不动，身体却在走"""
import math
import numpy as np
import world_pet as W

w = W.PetWorld(1000, 700, seed=3)
sp = np.zeros(17, dtype="float32")
# 让两组腿交替抬起、摆动（模拟正常步态）
for k in range(90):
    ph = (k * 0.09) % 1.0
    for i in range(8):
        grp = 0 if i in (0, 2, 5, 7) else 1
        u = (ph + (0.5 if grp else 0.0)) % 1.0
        sp[i + 8] = 1.0 if u < 0.4 else 0.0
        sp[i] = (-1.0 + 2.0 * u / 0.4) if u < 0.4 else 1.0
    w.step(sp, 1.0 / 30)
    if k % 15 == 0 or k == 89:
        planted = [i for i in range(8) if w.lift[i] < W.PLANT_TH]
        print("  帧%2d  身体(%.1f,%.1f)  踩地腿 %s" % (k, w.x, w.y, planted))

print()
print("=== 逐帧看一只踩地的脚有没有被身体拖走 ===")
w2 = W.PetWorld(1000, 700, seed=3)
prev = None
slip = 0.0
body = 0.0
for k in range(60):
    ph = (k * 0.09) % 1.0
    for i in range(8):
        grp = 0 if i in (0, 2, 5, 7) else 1
        u = (ph + (0.5 if grp else 0.0)) % 1.0
        sp[i + 8] = 1.0 if u < 0.4 else 0.0
        sp[i] = (-1.0 + 2.0 * u / 0.4) if u < 0.4 else 1.0
    bx, by = w2.x, w2.y
    w2.step(sp, 1.0 / 30)
    body += math.hypot(w2.x - bx, w2.y - by)
    if w2.lift[0] < W.PLANT_TH:
        f = w2.feet[0]
        if prev is not None:
            slip += math.hypot(f[0] - prev[0], f[1] - prev[1])
        prev = f
    else:
        prev = None

print("  身体总共走了 %.1f px" % body)
print("  0 号脚踩地期间总共滑了 %.1f px" % slip)
print("  滑动比 %.2f   (越接近 0 越好，以前是 1.0 就是完全跟着身体滑)"
      % (slip / max(body, 1e-6)))
