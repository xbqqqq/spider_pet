# -*- coding: utf-8 -*-
"""离屏截图：不开窗口，直接渲染几帧存成 PNG，用来检查画面。"""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import math
import numpy as np
import pygame

import view_pet
from view_pet import View, W, H
from expert_pet import ExpertPet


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


def main():
    v = View()
    v.world.reset()
    v.expert = ExpertPet(seed=7)
    dt = 1.0 / 30.0
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viz")
    os.makedirs(out, exist_ok=True)

    def advance(n, hand_fn):
        for k in range(n):
            tx, ty, press = hand_fn(k)
            v.world.set_pointer(tx, ty, press)
            a = v.expert.act(v.world, dt)
            v.world.step(a, dt)

    def shot(name):
        pygame.image.save(render(v), os.path.join(out, name))
        e = v.expert
        print("  %-16s -> %-7s  nutrition=%.2f sleep=%.2f pain=%.2f habit=%.2f  pos=(%.0f,%.0f)" % (
            name, e.behavior, e.mental["nutrition"], e.mental["sleep_pressure"],
            e.mental["pain"], e.habit, v.world.x, v.world.y))

    FAR = lambda k: (40.0, 660.0, False)

    # 1) 待机
    advance(150, FAR)
    v.expert.behavior = "IDLE"
    v.expert.walk_t = 0.0
    v.expert.idle_t = 0.0
    advance(3, FAR)
    shot("pet_idle.png")

    # 2) 手指按到身体上：先僵住
    body_hand = lambda k: (v.world.x, v.world.y, True)
    advance(12, body_hand)
    shot("pet_flee.png")
    # 3) 松手之后还在跑
    advance(40, FAR)
    shot("pet_runaway.png")

    # 4) 手拿走，自己走两步
    advance(60, FAR)
    v.expert.behavior = "WALK"
    v.expert.walk_t = 90.0
    advance(24, FAR)
    shot("pet_walk.png")

    # 5) 放一只小虫，饿了就去吃
    v.expert.behavior = "IDLE"
    v.expert.walk_t = 0.0
    v.expert.mental["nutrition"] = 0.30
    v.world.bug_alive = 1
    v.world.bug_x = v.world.x + 80.0
    v.world.bug_y = v.world.y + 8.0
    v.world.bug_vx, v.world.bug_vy = 0.0, 0.0
    advance(25, FAR)
    shot("pet_eat.png")

    print("\n  截图目录:", out)


if __name__ == "__main__":
    main()

