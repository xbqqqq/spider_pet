# -*- coding: utf-8 -*-
"""
电子蜘蛛宠物 —— 专家数据生成（探路版 2 万样本）
============================================================
每一帧：看当前状态(40 维) → 专家给动作(17 维) → 世界推进一帧
场景混合，保证"咬"和"逃跑"这些低频动作也有足够样本。
"""
import os
import time
import numpy as np

import io_pet as io
import world_pet as W
import expert_pet as E

DT = 1.0 / 30.0
OUT_DIR = "data"

BEHAVIORS = ["IDLE", "WALK", "GROOM", "EAT", "GRAB", "FLEE",
             "STARTLE", "SETTLE", "SLEEP", "UNKNOWN"]
BEHAVIOR_ID = {b: i for i, b in enumerate(BEHAVIORS)}

# 场景：权重越大出现越多
SCENES = [
    ("free",       0.27),   # 自由活动，偶尔放虫
    ("bug_near",   0.29),   # 虫子就在附近 → 捕食 + 咬
    ("hover",      0.14),   # 手凑近但不按 → 警觉待机
    ("press",      0.18),   # 手按身体 → 逃跑
    ("bug_on",     0.10),   # 虫子爬在身上 → 拍
]


def pick_scene(rng):
    w = np.array([s[1] for s in SCENES], dtype="float64")
    w /= w.sum()
    return SCENES[int(rng.choice(len(SCENES), p=w))][0]


def run_episode(rng, steps):
    world = W.PetWorld(1000, 700, seed=int(rng.integers(1 << 30)))
    pol = E.ExpertPet(seed=int(rng.integers(1 << 30)))

    # 随机起点内部状态，覆盖"饿/饱/困/精神"
    pol.mental["nutrition"] = float(rng.uniform(0.22, 0.92))
    pol.mental["sleep_pressure"] = float(rng.uniform(0.0, 0.95))
    pol.mental["pain"] = 0.0

    obs_buf, act_buf, beh_buf = [], [], []

    # 手的状态机
    press_left = 0.0
    hover_off = (rng.uniform(-90, 90), rng.uniform(-90, 90))

    for k in range(steps):
        scene = pick_scene(rng) if k % 90 == 0 else getattr(run_episode, "_scene", "free")
        run_episode._scene = scene

        # ---------------- 手，以及虫子 ----------------
        if scene == "free":
            px, py, pressed = 60.0, 60.0, False
            if world.bug_alive <= 0 and rng.random() < 0.004:
                world.spawn_bug()
                ang = rng.uniform(0, 6.283)
                d = rng.uniform(150, 320)
                world.bug_x = float(np.clip(world.x + np.cos(ang) * d, 80, 920))
                world.bug_y = float(np.clip(world.y + np.sin(ang) * d, 80, 620))

        elif scene == "bug_near":
            px, py, pressed = 60.0, 60.0, False
            if world.bug_alive <= 0:
                world.spawn_bug()
                ang = rng.uniform(0, 6.283)
                d = rng.uniform(55, 200)
                world.bug_x = float(np.clip(world.x + np.cos(ang) * d, 80, 920))
                world.bug_y = float(np.clip(world.y + np.sin(ang) * d, 80, 620))

        elif scene == "hover":
            px = world.x + hover_off[0]
            py = world.y + hover_off[1]
            pressed = False
            if world.bug_alive > 0:
                world.bug_alive = 0

        elif scene == "press":
            px, py = world.x, world.y
            if press_left <= 0:
                press_left = float(rng.uniform(0.25, 1.2))
            pressed = True
            press_left -= DT
            if press_left <= 0:
                pressed = False
            if world.bug_alive > 0:
                world.bug_alive = 0
        else:  # bug_on
            px, py, pressed = 60.0, 60.0, False
            if world.bug_alive <= 0:
                world.spawn_bug()
                world.bug_x, world.bug_y = world.x + rng.uniform(-12, 12), world.y + rng.uniform(-12, 12)

        world.set_pointer(px, py, pressed)

        # ---------------- 专家决策 ----------------
        obs = world.observe(pol.mental)
        a = pol.act(world, DT)

        obs_buf.append(obs.copy())
        act_buf.append(a.copy())
        beh_buf.append(BEHAVIOR_ID.get(pol.behavior, 9))

        world.step(a, DT)

    return (np.array(obs_buf, dtype="float32"),
            np.array(act_buf, dtype="float32"),
            np.array(beh_buf, dtype="int8"))


def main(n_episodes=40, steps=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(2024)
    t0 = time.time()

    OBS, ACT, BEH = [], [], []
    for e in range(n_episodes):
        n = int(rng.integers(600, 1500)) if steps is None else steps
        o, a, b = run_episode(rng, n)
        OBS.append(o)
        ACT.append(a)
        BEH.append(b)
        if (e + 1) % 5 == 0:
            print("  第 %2d/%d 回合   已采 %6d 帧   用时 %.1f 秒"
                  % (e + 1, n_episodes, sum(len(x) for x in OBS), time.time() - t0))

    obs = np.concatenate(OBS)
    act = np.concatenate(ACT)
    beh = np.concatenate(BEH)

    path = os.path.join(OUT_DIR, "bc_pet_20k.npz")
    np.savez_compressed(path, obs=obs, act=act, beh=beh)
    size = os.path.getsize(path) / 1024.0

    print()
    print("  保存: %s   %.0f KB" % (path, size))
    print("  样本 %d   输入 %s   输出 %s" % (len(obs), obs.shape, act.shape))
    print("  总用时 %.1f 秒" % (time.time() - t0))
    print()
    names = {v: k for k, v in BEHAVIOR_ID.items()}
    u, c = np.unique(beh, return_counts=True)
    print("  行为分布:")
    for uu, cc in sorted(zip(u, c), key=lambda x: -x[1]):
        print("    %-8s %6d  %5.1f%%" % (names.get(int(uu), uu), cc, 100.0 * cc / len(beh)))
    print()
    print("  咬的帧数: %d (%.2f%%)" % (int(act[:, 16].sum()), 100.0 * act[:, 16].mean()))
    print("  角度输出标准差均值: %.3f" % act[:, :8].std(axis=0).mean())
    print("  抬起输出标准差均值: %.3f" % act[:, 8:16].std(axis=0).mean())


if __name__ == "__main__":
    main()


