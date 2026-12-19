# -*- coding: utf-8 -*-
"""
DAgger 一轮：让网络自己跑，跑到哪就在哪问专家「这里该怎么做」
============================================================
行为克隆失败的原因是协变量漂移：网络一旦滑进专家没去过的状态，
就再也回不来。DAgger 的办法是——用网络自己走出来的状态当训练集，
标签仍然由专家给。这样「网络掉进去的那些坑」也会被专家纠正。
"""
import os
import numpy as np
import torch

import io_pet as io
import world_pet as W
import expert_pet as E
from test_closed_seq import SeqSNNPolicy

DT = 1.0 / 30.0


def rollout(policy, expert, steps, seed):
    world = W.PetWorld(1000, 700, seed=seed)
    mental = {"nutrition": float(np.random.uniform(0.22, 0.92)),
              "sleep_pressure": float(np.random.uniform(0.0, 0.95)),
              "pain": 0.0}
    if hasattr(policy, "reset"):
        policy.reset()

    obs_buf, act_buf = [], []
    # 穿插触碰场景：随机挑一段按住身体
    press_start = int(np.random.randint(60, max(120, steps - 120)))
    press_len = int(np.random.randint(30, 90))

    for k in range(steps):
        if press_start <= k < press_start + press_len:
            world.set_pointer(world.x, world.y, True)      # 按住身体
        else:
            world.set_pointer(-500.0, -500.0, False)        # 手在很远的地方
        obs = world.observe(mental)
        a_exp = expert.act(world, DT)          # 专家在「网络所在的这个状态」给标签
        obs_buf.append(obs.copy())
        act_buf.append(np.asarray(a_exp, dtype="float32"))
        a_net = policy(world, obs, mental)     # 但世界由网络驱动
        world.step(a_net, DT)

        mental["nutrition"] = max(0.05, mental["nutrition"] - DT / 900.0)
        mental["sleep_pressure"] = min(1.0, mental["sleep_pressure"] + DT / 600.0)
        mental["pain"] = max(0.0, mental["pain"] - DT)

    return np.array(obs_buf, dtype="float32"), np.array(act_buf, dtype="float32")


def main(n_eps=10, steps=1400):
    expert = E.ExpertPet(seed=7)
    ck = "checkpoints/pet_pilot_seq.pth"
    policy = SeqSNNPolicy(ck)
    print("  用 %s 在闭环里跑 %d 回合 × %d 帧" % (ck, n_eps, steps))

    O, A = [], []
    for i in range(n_eps):
        o, a = rollout(policy, expert, steps, seed=100 + i)
        O.append(o)
        A.append(a)
        if (i + 1) % 5 == 0:
            print("    已完成 %d 回合，累计 %d 帧" % (i + 1, sum(len(x) for x in O)))

    o = np.concatenate(O)
    a = np.concatenate(A)
    np.savez_compressed("data/bc_pet_dagger.npz", obs=o, act=a)
    print("  存到 data/bc_pet_dagger.npz  %d 帧  %.2f MB"
          % (len(o), os.path.getsize("data/bc_pet_dagger.npz") / 1e6))


if __name__ == "__main__":
    main()
