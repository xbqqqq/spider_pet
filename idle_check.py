# -*- coding: utf-8 -*-
"""静止时会动吗：不放虫子，看腿每一步摆动多少"""
import numpy as np
import world_pet as W
import expert_pet as E
from test_closed_seq import SeqSNNPolicy

CKPT = "checkpoints/pet_pilot_seq.pth"


def measure(pol, label, frames=300, seed=3, use_expert=False):
    world = W.PetWorld(1000, 700, seed=seed)
    expert = E.ExpertPet(seed=seed)
    x0, y0 = world.x, world.y
    prev = np.array(world.swing, dtype="float64")
    d_ang = 0.0
    knee = 0.0
    for k in range(frames):
        m = expert.mental
        obs = world.observe(m)
        a = expert.act(world, 1 / 30.0) if use_expert else pol(world, obs, m)
        if not use_expert:
            expert.tick_mental(1 / 30.0, world)
        world.step(a, 1 / 30.0)
        cur = np.array(world.swing, dtype="float64")
        d_ang += float(np.abs(cur - prev).mean())
        prev = cur
        knee += float(np.mean(world.lift))
    moved = float(np.hypot(world.x - x0, world.y - y0))
    print("  %-6s  每帧腿变化 %.4f   平均抬起 %.3f   位移 %.0f px   (%d 帧)"
          % (label, d_ang / frames, knee / frames, moved, frames))


if __name__ == "__main__":
    print("静止 10 秒（不放虫、不碰）—— 数字越小越安静")
    print()
    measure(SeqSNNPolicy(CKPT), "网络")
    measure(None, "专家", use_expert=True)
