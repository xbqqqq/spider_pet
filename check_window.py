# -*- coding: utf-8 -*-
"""用真实窗口驱动跑几帧，确认窗口里真的有画面"""
import os
os.environ["SDL_VIDEODRIVER"] = "windows"

import sys
import traceback
import pygame

try:
    from view_pet import View, W, H

    print("pygame", pygame.version.ver, "| python", sys.executable)
    v = View()

    _quit = pygame.quit
    pygame.quit = lambda: None          # 先别关窗口，好截屏检查
    v.run(max_frames=6)
    pygame.quit = _quit

    live = pygame.display.get_surface()
    pygame.image.save(live, "viz/_real_window.png")
    pts = [(500, 350), (300, 300), (100, 60), (950, 680)]
    px = [tuple(live.get_at(p)) for p in pts]
    print("窗口像素:", list(zip(pts, px)))
    black = all(p[0] < 8 and p[1] < 8 and p[2] < 8 for p in px)
    white = all(p[0] > 250 and p[1] > 250 and p[2] > 250 for p in px)
    print("  纯黑?", black, " 纯白?", white)
    print("  截图: viz/_real_window.png")
    pygame.quit()
    print("OK" if not (black or white) else "FAIL 窗口没画出内容")
except Exception:
    traceback.print_exc()
    sys.exit(1)
