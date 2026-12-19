# -*- coding: utf-8 -*-
"""测网络输出幅度：静止时到底多大，想走时多大 —— 用来定油门死区"""
import numpy as np
import world_pet as W
import expert_pet as E
import view_pet as V
from test_closed_seq import SeqSNNPolicy

CKPT = V.SNN_CKPT


def run(frames=600, bug=True, seed=0):
    pol = SeqSNNPolicy(CKPT)
    world = W.PetWorld(1000, 700, seed=seed)
    expert = E.ExpertPet(seed=seed)
    if bug:
        world.spawn_bug()
        world.bug_x, world.bug_y = 900.0, 350.0
    rows = []
    for k in range(frames):
        m = expert.mental
        obs = world.observe(m)
        a = pol(world, obs, m)
        beh = expert._pick(world)
        expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        rows.append((beh, float(np.mean(np.abs(np.asarray(a[0:8]))))))
    return rows


if __name__ == "__main__":
    print("场景           样本   网络腿角度平均幅度")
    print("-" * 46)
    for label, bug in (("不放虫", False), ("前方有虫", True)):
        rows = run(600, bug=bug)
        by = {}
        for beh, amp in rows:
            by.setdefault(beh, []).append(amp)
        for beh, vals in sorted(by.items(), key=lambda x: -len(x[1])):
            if len(vals) < 20:
                continue
            print("  %-10s %5d   %.3f" % (beh, len(vals), float(np.mean(vals))))
        print("  全局           %5d   %.3f   最大 %.3f"
              % (len(rows), float(np.mean([r[1] for r in rows])),
                 float(np.max([r[1] for r in rows]))))
        print()
