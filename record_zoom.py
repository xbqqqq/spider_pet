import math
# -*- coding: utf-8 -*-
"""
录制特写 GIF：镜头跟着蜘蛛走，560x400，这样腿的动作看得清。
用法： python record_zoom.py            # 默认 10 秒
       python record_zoom.py 14         # 14 秒
"""
import os
import sys
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from PIL import Image
import pygame

import view_pet
from view_pet import View, W, H
from expert_pet import ExpertPet

CW, CH = 560, 400          # 特写窗口
FPS = 22


def render(v):
    surf = v.bg.copy()
    if v.world.bug_alive > 0:
        pygame.draw.ellipse(surf, view_pet.C_BUG,
                            pygame.Rect(int(v.world.bug_x - 7), int(v.world.bug_y - 4), 14, 8))
    v._draw_spider(surf, v.world)
    v._draw_hand(surf, v.world)
    if v.show_hud:
        v._draw_hud(surf, v.world, v.expert)
    return surf


def main(seconds=10.0, out_name="pet_zoom.gif", spawn_at=None):
    v = View()
    v.world.reset()
    v.expert = ExpertPet(seed=3)
    dt = 1.0 / 30.0
    frames = []
    cam = [v.world.x, v.world.y]

    total = int(seconds * FPS)
    # 每 1/FPS 秒推进 30/FPS 个物理步
    sub = max(1, int(round(30.0 / FPS)))
    bug_at = int(2.0 * FPS) if spawn_at is None else int(spawn_at * FPS)

    for k in range(total):
        if k == bug_at and v.world.bug_alive <= 0:
            v.world.spawn_bug()
            _a = v.world.head
            v.world.bug_x = float(v.world.x + math.cos(_a) * 110)
            v.world.bug_y = float(v.world.y + math.sin(_a) * 110)
            print("  第 %.1f 秒放了只虫（正前方 110 px）" % (k / FPS))

        for _ in range(sub):
            m = v.expert.mental
            obs = v.world.observe(m)
            if v.policy is not None and v.use_snn:
                a = v.policy(v.world, obs, m)
            else:
                a = v.expert.act(obs, v.world)
            v.expert.tick_mental(dt, v.world)
            v.world.step(a, dt)

        # 镜头平滑跟拍
        cam[0] += (v.world.x - cam[0]) * 0.12
        cam[1] += (v.world.y - cam[1]) * 0.12
        cx = int(np.clip(cam[0] - CW // 2, 0, W - CW))
        cy = int(np.clip(cam[1] - CH // 2, 0, H - CH))

        surf = render(v)
        crop = surf.subsurface(pygame.Rect(cx, cy, CW, CH)).copy()
        arr = pygame.surfarray.array3d(crop).swapaxes(0, 1)
        frames.append(Image.fromarray(arr))

    out = os.path.join("viz", out_name)
    os.makedirs("viz", exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0, optimize=True)
    kb = os.path.getsize(out) / 1024.0
    print("  已保存 %s   %d 帧  %.0f KB   %.1f 秒" % (out, len(frames), kb, seconds))
    return out


if __name__ == "__main__":
    sec = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    main(sec)
