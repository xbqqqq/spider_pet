# -*- coding: utf-8 -*-
"""把 view_pet 的主循环跑 N 帧（不开窗口），看有没有异常"""
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import numpy as np

from view_pet import View, W, H, FPS, DT


def main(n=120):
    v = View()
    acc = 0.0
    dt_real = 1.0 / FPS
    for f in range(n):
        for ev in pygame.event.get():
            pass
        mx, my = pygame.mouse.get_pos()
        v.world.set_pointer(mx, my, False)
        acc += dt_real
        k = 0
        while acc >= DT and k < 4:
            a = v.expert.act(v.world, DT)
            v.world.step(a, DT)
            acc -= DT
            k += 1
        surf = v.bg.copy()
        if v.world.bug_alive > 0:
            pygame.draw.ellipse(surf, (74, 56, 38),
                                pygame.Rect(int(v.world.bug_x - 7), int(v.world.bug_y - 4), 14, 8))
        v._draw_spider(surf, v.world)
        v._draw_hand(surf, v.world)
        if v.show_hud:
            v._draw_hud(surf, v.world, v.expert)
        pygame.display.flip()
        if f % 30 == 0:
            print("  frame %3d ok  beh=%-7s pos=(%.0f,%.0f)" % (
                f, v.expert.behavior, v.world.x, v.world.y))
    pygame.image.save(surf, "viz/_loopcheck.png")
    print("  循环 %d 帧无异常" % n)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
