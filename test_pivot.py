# -*- coding: utf-8 -*-
"""验证：身体原地转 0.5 弧度时，腿相对于身体会不会跟着摆（而不是整体硬转）"""
import math
import numpy as np
import world_pet as W

w = W.PetWorld(1000, 700, seed=5)
for i in range(8):
    w.lift[i] = 0.0
w.update_legs()

def leg_dir_rel_body(i):
    """腿相对身体朝向的角度"""
    hip, _, foot = w.legs[i]
    a = math.atan2(foot[1] - hip[1], foot[0] - hip[0])
    return (a - w.head + math.pi) % (2 * math.pi) - math.pi

before = [leg_dir_rel_body(i) for i in range(8)]
feet_before = [w.feet[i] for i in range(8)]

w.head += 0.5                       # 原地转 0.5 弧度（约 29 度）
w.update_legs()
after = [leg_dir_rel_body(i) for i in range(8)]
feet_after = [w.feet[i] for i in range(8)]

print("  身体转了 0.500 弧度")
print()
print("   腿   相对身体的角度变化   脚在世界里移动")
for i in range(8):
    d = (before[i] - after[i] + math.pi) % (2 * math.pi) - math.pi
    mv = math.hypot(feet_after[i][0] - feet_before[i][0],
                    feet_after[i][1] - feet_before[i][1])
    print("   %d      %+.3f 弧度          %5.1f px" % (i, d, mv))

print()
print("  说明：相对身体角度变化 ≈ 0.5 弧度 → 腿在身体上摆动了，参与了转身")
print("        相对身体角度变化 ≈ 0.0     → 腿跟着身体硬转（打滑）")
