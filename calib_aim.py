# -*- coding: utf-8 -*-
"""标定：网络的转向要不要用、趋振反射的符号和增益，一起扫一遍"""
import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
import math
import numpy as np
import world_pet as W
from policy_intent import IntentPolicy

M = {'nutrition': 0.60, 'sleep_pressure': 0.20, 'pain': 0.0}
DT = 1 / 30.0
BEARS = (0, 45, 90, 135, 180, -135, -90, -45)


def run_once(use_net_turn, sign, gain, seed=3, frames=600):
    W.USE_NET_TURN = use_net_turn
    W.AIM_SIGN = sign
    W.AIM_GAIN = gain
    pol = IntentPolicy('checkpoints/pet_intent.pth')
    ok = 0
    for deg in BEARS:
        w = W.PetWorld(1000, 700, seed=seed)
        w.spawn_bug()
        a = math.radians(deg)
        w.bug_x = float(np.clip(w.x + math.cos(a) * 150, 80, 920))
        w.bug_y = float(np.clip(w.y + math.sin(a) * 150, 80, 620))
        for k in range(frames):
            o = w.observe(M)
            out = pol(w, o, M)
            w.step(out, DT)
            if w.bug_alive <= 0:
                ok += 1
                break
    return ok


if __name__ == "__main__":
    print("  网络转向 | 反射符号 | 增益 | 八方位吃到")
    print("  ---------|----------|------|-------------")
    best = (-1, None)
    for net in (True, False):
        for sg in (1.0, -1.0):
            for gn in (0.3, 0.6, 0.9):
                ok = run_once(net, sg, gn)
                print("  %-8s | %+5.1f    | %.1f  |  %d/8"
                      % ("用" if net else "不用", sg, gn, ok))
                if ok > best[0]:
                    best = (ok, (net, sg, gn))
    print()
    print("  最好：%d/8   配置 网络转向=%s 符号=%+.1f 增益=%.1f" % (best[0], *best[1]) if best[1]
          else "  全部失败")
