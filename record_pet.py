# -*- coding: utf-8 -*-
"""录一段 15 秒的演示：待机 → 放虫 → 追捕，输出 GIF + 关键帧"""
import os
import sys
import math
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame
import view_pet as V
import world_pet as W
import expert_pet as E

SECONDS = 15
FPS = 30
OUT = "viz/pet_demo.gif"
KEYDIR = "viz/frames"


def main():
    os.makedirs(KEYDIR, exist_ok=True)
    v = V.View()
    v.world = W.PetWorld(1000, 700, seed=0)
    v.expert = E.ExpertPet(seed=0)

    import torch
    from test_closed_seq import SeqSNNPolicy
    pol = SeqSNNPolicy(V.SNN_CKPT)
    print("  网络已载入；开始录制 %d 秒" % SECONDS)

    frames = []
    bug_spawned = False
    dt = 1 / FPS
    total = SECONDS * FPS

    for k in range(total):
        # 第 3 秒放一只虫在正前方
        if not bug_spawned and k == 3 * FPS:
            v.world.spawn_bug()
            ang = v.world.head
            v.world.bug_x = float(np.clip(v.world.x + math.cos(ang) * 120, 90, 910))
            v.world.bug_y = float(np.clip(v.world.y + math.sin(ang) * 120, 90, 610))
            bug_spawned = True
            print("    第 %4d 帧  放虫  蜘蛛(%.0f,%.0f) 虫(%.0f,%.0f)"
                  % (k, v.world.x, v.world.y, v.world.bug_x, v.world.bug_y))

        m = v.expert.mental
        obs = v.world.observe(m)
        a = pol(v.world, obs, m)
        v.expert.tick_mental(dt, v.world)
        v.world.step(a, dt)

        surf = v.bg.copy()
        v._draw_bug(surf, v.world)
        v._draw_spider(surf, v.world)
        v._draw_hand(surf, v.world)
        if v.show_hud:
            v._draw_hud(surf, v.world, v.expert)
        v._draw_buttons(surf)
        v._hint(surf)
        if k % 2 == 0:                      # 15 fps 存 GIF
            frames.append(pygame.transform.smoothscale(surf, (500, 350)))
        if k in (60, 150, 200, 260, 320, 420):
            pygame.image.save(surf, os.path.join(KEYDIR, "f%04d.png" % k))

        if k % 90 == 0:
            print("    第 %4d 帧  %s  位置 (%.0f,%.0f)  腿抬起均值 %.2f"
                  % (k, v.expert.behavior, v.world.x, v.world.y,
                     float(np.mean(v.world.lift))))

    print("  末帧 位置 (%.0f,%.0f)  吃到虫: %s"
          % (v.world.x, v.world.y, "是" if v.world.bug_alive <= 0 else "否"))

    # 写 GIF
    from PIL import Image
    imgs = [Image.frombytes("RGB", s.get_size(),
                            bytes(pygame.image.tobytes(s, "RGB")))
            for s in frames]
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:], duration=66, loop=0)
    print("  GIF: %s  (%d 帧)" % (OUT, len(imgs)))
    pygame.quit()


if __name__ == "__main__":
    main()
