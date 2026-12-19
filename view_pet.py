import math
# -*- coding: utf-8 -*-
"""
电子蜘蛛 · 桌面宠物 —— 画面（白底几何风）
============================================================
没有毛发、没有渐变。只有圆和线。
"""
import math
import sys
import os
from collections import deque

import numpy as np
import pygame

import io_pet as io
from world_pet import PetWorld, BODY_R, ABDOMEN_R, HIP_R
from expert_pet import ExpertPet

W, H = 1000, 700
FPS = 60
FULLSCREEN = False
USE_SNN = True          # 默认让训练好的脉冲网络驱动
SNN_CKPT = "checkpoints/pet_intent.pth"
TOUCH_ONLY = False
PI_MODE = False

# ---- 配色（白底） ----
C_BG = (246, 246, 243)
C_GRID = (232, 232, 228)
C_SHADOW = (226, 226, 221)
C_LEG = (74, 58, 42)
C_LEG_UP = (166, 146, 118)
C_HEAD = (112, 90, 70)
C_ABD = (96, 76, 60)
C_EYE = (38, 32, 26)
C_BUG = (44, 38, 32)
C_HAND = (60, 110, 150)
C_TXT = (52, 48, 44)
C_DIM = (140, 134, 126)
C_PANEL = (255, 255, 255)
C_EDGE = (216, 214, 208)

BEH_CN = {
    "IDLE": "待机", "WALK": "走两步", "GRAB": "扑过去", "EAT": "进食",
    "FLEE": "逃跑", "STARTLE": "受惊", "SETTLE": "放松", "GROOM": "梳理",
    "SLEEP": "睡觉", "WAKE": "刚醒",
}
BEH_COLOR = {
    "IDLE": (150, 150, 150), "WALK": (80, 160, 110), "GRAB": (200, 140, 60),
    "EAT": (190, 110, 60), "FLEE": (200, 80, 70), "STARTLE": (190, 90, 90),
    "SETTLE": (120, 170, 200), "GROOM": (150, 120, 190), "SLEEP": (110, 120, 170),
    "WAKE": (170, 160, 120),
}


def _font(size, bold=False):
    cands = [r"C:\Windows\Fonts" + "\\" + n for n in
             ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc")]
    cands += [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in cands:
        if os.path.exists(p):
            try:
                return pygame.font.Font(p, size)
            except Exception:
                continue
    try:
        return pygame.font.SysFont("notosanscjk,notosanscjksc,wqyzenhei,wenquanyizenhei,dejavusans", size, bold=bold)
    except Exception:
        pass
    return pygame.font.SysFont(None, size, bold=bold)


class View:
    def __init__(self, w=W, h=H, fullscreen=FULLSCREEN):
        self.W, self.H = w, h
        pygame.init()
        pygame.display.set_caption("电子蜘蛛 · 桌面宠物")
        flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((w, h), flags)
        print("  显示驱动:", pygame.display.get_driver(), " 窗口:", (w, h))
        self.world = PetWorld(w, h, seed=0)
        self.expert = ExpertPet(seed=0)
        self.policy = None
        self.use_snn = USE_SNN
        if USE_SNN:
            try:
                from policy_intent import IntentPolicy
                self.policy = IntentPolicy(SNN_CKPT, plastic=True)
                import atexit
                atexit.register(self.policy.save)
                print("  脉冲网络已载入：%s（在线可塑已开）" % SNN_CKPT)
            except Exception as ex:
                try:
                    from policy_numpy import IntentPolicy as NumpyPolicy
                    self.policy = NumpyPolicy(SNN_CKPT)
                    print("  NumPy 版脉冲网络已载入：%s" % SNN_CKPT)
                except Exception as ex2:
                    print("  网络载入失败（改用专家驱动）：%s / %s" % (ex, ex2))
                    self.use_snn = False
        self.f_big = _font(22)
        self.f_small = _font(15)
        self.f_tiny = _font(13)
        self.show_hud = True
        self.paused = False
        self.show_net = not PI_MODE
        self.speed_idx = 1          # 0=半速 1=正常 2=两倍 3=四倍
        self.place_mode = False
        self.drag_nut = False
        self.nut_rect = None
        self.spark = []
        self.vib_hist = deque(maxlen=24)      # 感官热图：最近 24 帧
        self.touch_hist = deque(maxlen=24)
        self.spike_hist = [deque(maxlen=120) for _ in range(4)]   # 每层脉冲栅格
        self.mem_hist = [deque(maxlen=120) for _ in range(4)]     # 每层膜电位 (均值,最小,最大)
        self._spike_samp = {}
        self.ripples = []
        self.bg = self._make_bg()
        self.spawn_t = 8.0
        self.btns = []
        self.click_mute = 0
        self.flash = ""
        self.flash_t = 0.0
        self._txt_cache = {}
        self._stamp_cache = None

    def _render(self, font, text, antialias, color):
        key = (id(font), text, color, antialias)
        img = self._txt_cache.get(key)
        if img is None:
            if len(self._txt_cache) > 1200:
                self._txt_cache.clear()
            img = font.render(text, antialias, color)
            try:
                img = img.convert_alpha()
            except Exception:
                pass
            self._txt_cache[key] = img
        return img

    # ------------------------------------------------
    def _make_bg(self):
        s = pygame.Surface((self.world.w, self.world.h))
        s.fill(C_BG)
        for gx in range(0, self.world.w, 50):
            pygame.draw.line(s, C_GRID, (gx, 0), (gx, self.world.h), 1)
        for gy in range(0, self.world.h, 50):
            pygame.draw.line(s, C_GRID, (0, gy), (self.world.w, gy), 1)
        return s

    # ------------------------------------------------
    def _draw_bug(self, surf, w):
        if w.bug_alive <= 0:
            return
        r = 7
        pygame.draw.ellipse(surf, C_SHADOW,
                            pygame.Rect(int(w.bug_x - r - 2), int(w.bug_y - r + 2),
                                        int(2 * r + 4), int(r + 4)))
        pygame.draw.circle(surf, C_BUG, (int(w.bug_x), int(w.bug_y)), r)

    # ------------------------------------------------
    def _draw_spider(self, surf, w):
        hx, hy = w.x, w.y - getattr(w, "bob", 0.0)
        c, s = math.cos(w.head), math.sin(w.head)

        # 影子（压在整只蜘蛛正下方）
        sr = int(BODY_R * 2.2)
        cx = hx - c * (BODY_R * 0.55)
        cy = hy - s * (BODY_R * 0.55) + BODY_R * 0.30
        shadow = pygame.Surface((sr * 2, sr), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 22), shadow.get_rect())
        surf.blit(shadow, (int(cx - sr), int(cy - sr * 0.5)))

        # 腹部
        ax = hx - c * (BODY_R * 1.30)
        ay = hy - s * (BODY_R * 1.30)
        pygame.draw.circle(surf, C_ABD, (int(ax), int(ay)), int(ABDOMEN_R * 0.86))

        # 腿
        for i in range(8):
            hip, knee, foot = w.legs[i]
            up = w.lift[i] > 0.16
            col = C_LEG_UP if up else C_LEG
            pygame.draw.line(surf, col, (int(hip[0]), int(hip[1])),
                             (int(knee[0]), int(knee[1])), 3)
            pygame.draw.line(surf, col, (int(knee[0]), int(knee[1])),
                             (int(foot[0]), int(foot[1])), 4)
            pygame.draw.circle(surf, col, (int(knee[0]), int(knee[1])), 3)
            if up:
                pygame.draw.circle(surf, C_BG, (int(foot[0]), int(foot[1])), 4)
                pygame.draw.circle(surf, col, (int(foot[0]), int(foot[1])), 4, 2)
            else:
                pygame.draw.circle(surf, col, (int(foot[0]), int(foot[1])), 3)

        # 头胸部
        pygame.draw.circle(surf, C_HEAD, (int(hx), int(hy)), int(BODY_R * 0.86))

        # 眼睛
        for k in (-1, 1):
            ex = hx + c * (BODY_R * 0.58) - s * (k * 7)
            ey = hy + s * (BODY_R * 0.58) + c * (k * 7)
            pygame.draw.circle(surf, C_EYE, (int(ex), int(ey)), 3)

    # ------------------------------------------------
    def _draw_hand(self, surf, w):
        px, py = int(w.px), int(w.py)
        if not w.pressed:
            if not TOUCH_ONLY:
                pygame.draw.circle(surf, (196, 196, 196), (px, py), 8, 1)
            return
        if not (getattr(w, "hand_on_body", 0.0) > 0):
            c = (198, 120, 108)
            pygame.draw.circle(surf, c, (px, py), 13, 2)
            pygame.draw.line(surf, c, (px - 7, py - 7), (px + 7, py + 7), 2)
            pygame.draw.line(surf, c, (px - 7, py + 7), (px + 7, py - 7), 2)
            return
        pygame.draw.circle(surf, C_HAND, (px, py), 14, 2)
        pygame.draw.circle(surf, C_HAND, (px, py), 3)

    # ------------------------------------------------
    def _draw_hud(self, surf, w, e):
        bx, by, bw, bh = 16, 16, 250, 186
        beh = e.behavior
        hand_flag = getattr(w, "hand_on_body", 0.0) > 0
        items = [("营养", e.mental["nutrition"], (198, 150, 80)),
                 ("睡眠", e.mental["sleep_pressure"], (120, 130, 190)),
                 ("疼痛", e.mental["pain"], (200, 90, 80)),
                 ("习惯", e.habit, (110, 170, 140))]
        key = (beh, hand_flag,
               tuple(round(float(v), 3) for _, v, _ in items),
               tuple(1 if x > 0 else 0 for x in w.leg_vib),
               tuple(1 if x > 0 else 0 for x in w.leg_touch))
        cache = getattr(self, "_hud_cache", None)
        if cache is not None and cache[0] == key:
            surf.blit(cache[1], (bx, by))
            return
        panel = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pygame.draw.rect(panel, (255, 255, 255, 225), panel.get_rect(), border_radius=8)
        pygame.draw.rect(panel, C_EDGE, panel.get_rect(), 1, border_radius=8)
        col = BEH_COLOR.get(beh, (150, 150, 150))
        pygame.draw.circle(panel, col, (18, 22), 6)
        t = BEH_CN.get(beh, beh)
        if hand_flag:
            t += " · 手"
        panel.blit(self._render(self.f_big, t, True, C_TXT), (32, 10))

        y = 46
        for name, v, c in items:
            panel.blit(self._render(self.f_small, name, True, C_DIM), (12, y - 2))
            bar = pygame.Rect(66, y + 4, 120, 6)
            pygame.draw.rect(panel, (232, 232, 228), bar, border_radius=3)
            fw = int(bar.w * max(0.0, min(1.0, v)))
            if fw > 0:
                pygame.draw.rect(panel, c, pygame.Rect(bar.x, bar.y, fw, bar.h), border_radius=3)
            panel.blit(self._render(self.f_tiny, "%.2f" % v, True, C_DIM), (194, y - 2))
            y += 24

        # 震动 / 触碰 指示灯
        y += 6
        panel.blit(self._render(self.f_tiny, "震动", True, C_DIM), (12, y))
        for i in range(8):
            c = (200, 120, 60) if w.leg_vib[i] > 0 else (228, 228, 224)
            pygame.draw.circle(panel, c, (62 + i * 21, y + 6), 5)
        y += 22
        panel.blit(self._render(self.f_tiny, "接触", True, C_DIM), (12, y))
        for i in range(8):
            c = (200, 90, 80) if w.leg_touch[i] > 0 else (228, 228, 224)
            pygame.draw.circle(panel, c, (62 + i * 21, y + 6), 5)
        self._hud_cache = (key, panel)
        surf.blit(panel, (bx, by))

    # ------------------------------------------------
    def _hint(self, surf):
        lines = ["按住身体 = 威胁", "B = 放虫", "空格 = 暂停", "R = 重置", "H = 隐藏", "P = 在线学习"]
        base = getattr(self, "hint_y", 54)
        for i, t in enumerate(lines):
            img = self._render(self.f_tiny, t, True, (176, 172, 166))
            surf.blit(img, (self.W - img.get_width() - 16, base + i * 17))
        # 现在是谁在开车？一眼看清（带代码版本，防止跑了旧代码还以为改了没用）
        on_net = bool(self.use_snn and self.policy is not None)
        if self._stamp_cache is None:
            try:
                import os as _os
                import time as _time
                _d = _os.path.dirname(_os.path.abspath(__file__))
                newest = 0.0
                for _n in ("world_pet.py", "policy_intent.py", "expert_pet.py", "view_pet.py"):
                    try:
                        newest = max(newest, _os.path.getmtime(_os.path.join(_d, _n)))
                    except Exception:
                        pass
                stamp = _time.strftime("%m-%d %H:%M", _time.localtime(newest))
                try:
                    _ck = _os.path.join(_d, SNN_CKPT)
                    mtime = _time.strftime("%H:%M", _time.localtime(_os.path.getmtime(_ck)))
                except Exception:
                    mtime = "?"
            except Exception:
                stamp, mtime = "?", "?"
            self._stamp_cache = (stamp, mtime)
        stamp, mtime = self._stamp_cache
        pl = getattr(self.policy, "plastic", False) if self.policy is not None else False
        tag = ("脑：脉冲网络" + (" · 在线学习" if pl else "") if on_net else "脑：专家（网络没载入！）") \
            + "  · 代码 " + stamp + " · 模型 " + mtime
        col = (58, 128, 78) if on_net else (206, 46, 46)
        surf.blit(self._render(self.f_small, tag, True, col), (20, 206))
        # 实时读数：看得出它到底在输出什么
        try:
            last = getattr(self.policy, "last", None)
            if last is None:
                dbg = "专家驱动"
            else:
                dbg = "走 %.2f   转 %+.2f   咬 %.2f   朝向 %d°" % (
                    float(last[0]), float(last[1]), float(last[2]),
                    int(math.degrees(self.world.head)) % 360)
            surf.blit(self._render(self.f_tiny, dbg, True, (128, 126, 120)), (20, 228))
        except Exception:
            pass

    # ------------------------------------------------
    def _clear_neuro(self):
        self.vib_hist.clear()
        self.touch_hist.clear()
        for i in range(4):
            self.spike_hist[i].clear()
            self.mem_hist[i].clear()
        self._spike_samp = {}
        self.spark = []

    # ------------------------------------------------
    def _step_once(self, dt):
        if self.use_snn and self.policy is not None:
            m = self.expert.mental
            obs = self.world.observe(m)
            a = self.policy(self.world, obs, m)
            self.expert.tick_mental(dt, self.world)
            self.expert.behavior = self.expert._pick(self.world)
            self.spark.append(float(a[0]))
            if len(self.spark) > 130:
                self.spark.pop(0)
        else:
            a = self.expert.act(self.world, dt)
        self.world.step(a, dt)
        # —— 神经可视化采集 ——
        self.vib_hist.append(self.world.leg_vib.copy())
        self.touch_hist.append(self.world.leg_touch.copy())
        if self.use_snn and self.policy is not None:
            sp = getattr(self.policy, "spikes", None)
            mm = getattr(self.policy, "mems", None)
            if sp:
                for i in range(min(4, len(sp))):
                    self.spike_hist[i].append(np.asarray(sp[i]).reshape(-1))
            if mm:
                for i in range(min(4, len(mm))):
                    arr = mm[i]
                    self.mem_hist[i].append((float(arr.mean()),
                                             float(arr.min()),
                                             float(arr.max())))
        self.spawn_t -= dt
        if self.spawn_t <= 0:
            self.spawn_t = 25.0
            if self.world.bug_alive <= 0:
                self.world.spawn_bug()

    def _set_nutrition(self, mx):
        if not self.nut_rect:
            return
        track = pygame.Rect(self.nut_rect.x + 10, self.nut_rect.y + 24,
                            self.nut_rect.w - 20, 8)
        v = (mx - track.x) / max(1, track.w)
        self.expert.mental["nutrition"] = max(0.0, min(1.0, float(v)))

    def _draw_slider(self, surf):
        r = pygame.Rect(20, self.H - 64, 240, 42)
        self.nut_rect = r
        pygame.draw.rect(surf, (255, 255, 255, 225), r, border_radius=9)
        pygame.draw.rect(surf, (222, 216, 206), r, 1, border_radius=9)
        v = float(self.expert.mental.get("nutrition", 0.5))
        img = self._render(self.f_small, "\u8425\u517b %.2f" % v, True, (96, 88, 78))
        surf.blit(img, (r.x + 10, r.y + 4))
        track = pygame.Rect(r.x + 10, r.y + 24, r.w - 20, 8)
        pygame.draw.rect(surf, (232, 228, 220), track, border_radius=4)
        fw = int(track.w * v)
        if fw > 2:
            pygame.draw.rect(surf, (198, 126, 48),
                             pygame.Rect(track.x, track.y, fw, 8), border_radius=4)
        pygame.draw.circle(surf, (255, 255, 255), (track.x + fw, track.y + 4), 8)
        pygame.draw.circle(surf, (198, 126, 48), (track.x + fw, track.y + 4), 8, 2)

    def _draw_net(self, surf):
        if not self.show_net:
            return
        pw, ph = 416, 366
        r = pygame.Rect(self.W - pw - 14, self.H - ph - 14, pw, ph)
        pygame.draw.rect(surf, (255, 255, 255, 238), r, border_radius=10)
        pygame.draw.rect(surf, (222, 216, 206), r, 1, border_radius=10)
        surf.blit(self._render(self.f_small, "神经可视化（实时）", True, (96, 88, 78)),
                  (r.x + 10, r.y + 4))

        pol = self.policy if self.use_snn else None
        WIN = 120
        LAYER_COLS = [(74, 120, 180), (70, 150, 130), (150, 110, 180)]

        # ---------- 输出意图 ----------
        vals = list(getattr(pol, "last", [0, 0, 0, 0])) if pol is not None else [0, 0, 0, 0]
        nm = ["走", "转", "咬", "扒"]
        for i in range(4):
            y = r.y + 26 + i * 15
            surf.blit(self._render(self.f_tiny, nm[i], True, (130, 122, 110)), (r.x + 10, y))
            bar = pygame.Rect(r.x + 32, y + 2, 60, 8)
            pygame.draw.rect(surf, (236, 232, 224), bar, border_radius=4)
            v = max(-1.0, min(1.0, float(vals[i]) if i < len(vals) else 0.0))
            wpx = int(bar.w * abs(v))
            col = (86, 140, 96) if v >= 0 else (188, 96, 84)
            if wpx > 1:
                if v >= 0:
                    pygame.draw.rect(surf, col, pygame.Rect(bar.x, bar.y, wpx, 8), border_radius=4)
                else:
                    pygame.draw.rect(surf, col, pygame.Rect(bar.centerx, bar.y, wpx, 8), border_radius=4)
            surf.blit(self._render(self.f_tiny, "%+.2f" % v, True, (110, 102, 92)), (r.x + 98, y))

        # ---------- 膜电位（均值曲线 + 最小最大范围带） ----------
        mx0, my0 = r.x + 164, r.y + 22
        mw = r.right - 10 - mx0
        surf.blit(self._render(self.f_tiny, "膜电位（均值/范围）", True, (130, 122, 110)), (mx0, my0))
        prect = pygame.Rect(mx0, my0 + 16, mw, 50)
        pygame.draw.rect(surf, (245, 243, 238), prect)
        pygame.draw.rect(surf, (230, 226, 218), prect, 1)
        series = []
        lo, hi = 1e9, -1e9
        for i in range(min(3, len(self.mem_hist))):
            hl = list(self.mem_hist[i])
            if hl:
                means = [h[0] for h in hl]
                mins = [h[1] for h in hl]
                maxs = [h[2] for h in hl]
                lo = min(lo, min(mins))
                hi = max(hi, max(maxs))
                series.append((means, mins, maxs))
            else:
                series.append(None)
        if any(series):
            if hi - lo < 1e-6:
                lo -= 0.1
                hi += 0.1
            pad = (hi - lo) * 0.08
            lo -= pad
            hi += pad
            gx, gy, gw, gh = prect.x + 1, prect.y + 1, prect.w - 2, prect.h - 2

            def yy(val):
                t = (val - lo) / (hi - lo)
                return gy + gh - 1 - int(max(0.0, min(1.0, t)) * (gh - 2))

            band = pygame.Surface((prect.w, prect.h), pygame.SRCALPHA)
            for i, sr in enumerate(series):
                if not sr:
                    continue
                means, mins, maxs = sr
                L = len(means)
                xs = [gx + int((gw - 1) * (WIN - L + j) / (WIN - 1)) for j in range(L)]
                poly = ([(xs[j], yy(maxs[j])) for j in range(L)]
                        + [(xs[j], yy(mins[j])) for j in range(L - 1, -1, -1)])
                if len(poly) >= 3:
                    col = LAYER_COLS[i] + (34,)
                    pygame.draw.polygon(band, col, [(px - prect.x, py - prect.y)
                                                    for px, py in poly])
            surf.blit(band, (prect.x, prect.y))
            for i, sr in enumerate(series):
                if not sr:
                    continue
                means = sr[0]
                L = len(means)
                pts = [(gx + int((gw - 1) * (WIN - L + j) / (WIN - 1)), yy(means[j]))
                       for j in range(L)]
                if len(pts) >= 2:
                    pygame.draw.lines(surf, LAYER_COLS[i], False, pts, 2)
                elif len(pts) == 1:
                    pygame.draw.circle(surf, LAYER_COLS[i], pts[0], 2)
        else:
            msg = "等待神经数据…" if pol is not None else "专家驱动（无脉冲）"
            img = self._render(self.f_tiny, msg, True, (176, 168, 156))
            surf.blit(img, (prect.centerx - img.get_width() // 2,
                            prect.centery - img.get_height() // 2))

        # ---------- 脉冲栅格 ----------
        surf.blit(self._render(self.f_tiny, "脉冲栅格（每层 12 个采样神经元 · 120 帧）",
                                     True, (130, 122, 110)),
                  (r.x + 10, r.y + 100))
        ry0 = r.y + 116
        band_h = 36
        gx = r.x + 58
        gw = r.w - 68
        for layer in range(3):
            by = ry0 + layer * band_h
            rate = float(pol.rates[layer]) if (pol is not None and layer < len(pol.rates)) else 0.0
            lbl = ("L%d %d%%" % (layer + 1, int(round(rate * 100.0)))) if pol is not None else ("L%d" % (layer + 1))
            surf.blit(self._render(self.f_tiny, lbl, True, LAYER_COLS[layer]), (r.x + 8, by + 2))
            prect2 = pygame.Rect(gx, by + 2, gw, band_h - 6)
            pygame.draw.rect(surf, (245, 243, 238), prect2)
            pygame.draw.rect(surf, (232, 228, 220), prect2, 1)
            hl = list(self.spike_hist[layer]) if layer < len(self.spike_hist) else []
            if hl and hl[0] is not None and len(hl[0]) > 0:
                n = len(hl[0])
                key = (layer, n)
                samp = self._spike_samp.get(key)
                if samp is None:
                    samp = np.linspace(0, n - 1, min(12, n)).astype(int)
                    self._spike_samp[key] = samp
                rows = len(samp)
                for j, arr in enumerate(hl):
                    x = gx + int((WIN - len(hl) + j) * (gw - 1) / (WIN - 1))
                    if x < gx or x >= gx + gw - 1:
                        continue
                    for row, ni in enumerate(samp):
                        if arr[ni] > 0:
                            if rows > 1:
                                y = prect2.y + 2 + int(row * (prect2.h - 4) / (rows - 1))
                            else:
                                y = prect2.centery
                            pygame.draw.rect(surf, LAYER_COLS[layer], (x, y, 2, 2))
            else:
                msg = "等待…" if pol is not None else "专家驱动"
                img = self._render(self.f_tiny, msg, True, (196, 188, 176))
                surf.blit(img, (prect2.centerx - img.get_width() // 2,
                                prect2.centery - img.get_height() // 2))

        # ---------- 底部：感官热图 + 走曲线 ----------
        by0 = r.y + 226
        surf.blit(self._render(self.f_tiny, "感官热图（8腿×24帧）", True, (130, 122, 110)), (r.x + 10, by0))
        hx = r.x + 38
        cw = 16
        hw = 8 * cw
        hh = 24
        base = (244, 241, 236)
        for k, (name, hist, col) in enumerate((
                ("震动", self.vib_hist, (226, 142, 60)),
                ("接触", self.touch_hist, (198, 84, 78)))):
            yy0 = by0 + 16 + k * (hh + 6)
            surf.blit(self._render(self.f_tiny, name, True, (130, 122, 110)), (r.x + 8, yy0 + 6))
            tl = list(hist)
            for j, arr in enumerate(tl):
                row = hh - len(tl) + j
                py = yy0 + row
                for leg in range(8):
                    v = max(0.0, min(1.0, float(arr[leg]) if leg < len(arr) else 0.0))
                    cc = (int(base[0] + (col[0] - base[0]) * v),
                          int(base[1] + (col[1] - base[1]) * v),
                          int(base[2] + (col[2] - base[2]) * v))
                    pygame.draw.rect(surf, cc, (hx + leg * cw, py, cw - 1, 1))
            pygame.draw.rect(surf, (230, 226, 218), pygame.Rect(hx, yy0, hw, hh), 1)

        sx0 = r.x + 196
        sw = r.right - 10 - sx0
        surf.blit(self._render(self.f_tiny, "走（0~1 · 120帧）", True, (130, 122, 110)), (sx0, by0))
        srect = pygame.Rect(sx0, by0 + 16, sw, 54)
        pygame.draw.rect(surf, (245, 243, 238), srect)
        pygame.draw.rect(surf, (230, 226, 218), srect, 1)
        sp = self.spark[-120:]
        if len(sp) > 1:
            pts = []
            for i, v in enumerate(sp):
                px = srect.x + 1 + int((srect.w - 2) * (WIN - len(sp) + i) / (WIN - 1))
                py = srect.bottom - 2 - int((srect.h - 4) * max(0.0, min(1.0, v)))
                pts.append((px, py))
            pygame.draw.lines(surf, (86, 140, 96), False, pts, 2)
        if sp:
            img = self._render(self.f_tiny, "%.2f" % sp[-1], True, (86, 140, 96))
            surf.blit(img, (srect.right - img.get_width() - 4, srect.y + 2))

        # ---------- 底部：在线可塑状态 ----------
        iy = r.y + 304
        if pol is not None and getattr(pol, "plastic", False):
            gains = list(getattr(pol, "homeo_gains", []) or [])
            gtxt = " ".join("L%d %.2f" % (i + 1, float(g)) for i, g in enumerate(gains[:3]))
            lines = [
                ("在线学习 奖励%d/%d  三因子%d  RL%d  睡眠回放%d"
                 % (getattr(pol, "head_updates", 0), getattr(pol, "tf_updates", 0),
                    getattr(pol, "tf_updates", 0), getattr(pol, "rl_updates", 0),
                    getattr(pol, "sleep_replays", 0))),
                ("好奇 %.2f  预测误差 %.4f  世界更新 %d  探索σ %.3f"
                 % (float(getattr(pol, "curiosity", 0.0)),
                    float(getattr(pol, "world_loss", 0.0)),
                    int(getattr(pol, "world_updates", 0)),
                    float(getattr(pol, "last_sigma", 0.0)))),
                ("记忆覆盖 %.0f%%  记忆辅助 %s  %s"
                 % (100.0 * float(getattr(pol, "memory_frac", 0.0)),
                    "是" if getattr(pol, "memory_assist", False) else "否",
                    ("稳态 " + gtxt) if gtxt else "稳态未启用")),
            ]
        else:
            lines = ["在线可塑：关闭（按 P 开启）"]
        for li, txt in enumerate(lines):
            surf.blit(self._render(self.f_tiny, txt, True, (130, 122, 110)), (r.x + 10, iy + li * 15))

    def _draw_buttons(self, surf):
        sp_lbl = {0: "半速", 1: "正常", 2: "两倍", 3: "四倍"}[self.speed_idx]
        names = [("放虫", "bug"), ("换脑", "brain"), ("暂停", "pause"),
                 (sp_lbl, "speed"), ("重置", "reset"), ("面板", "hud"), ("神经", "net")]
        bw, bh, gap = 60, 26, 6
        total = len(names) * bw + (len(names) - 1) * gap
        x0, y0 = self.W - total - 14, 14
        self.btns = []
        for k, (label, act) in enumerate(names):
            r = pygame.Rect(x0 + k * (bw + gap), y0, bw, bh)
            self.btns.append((act, r))
            on = ((act == "pause" and self.paused) or
                  (act == "hud" and self.show_hud) or
                  (act == "net" and self.show_net) or
                  (act == "bug" and self.place_mode) or
                  (act == "speed" and self.speed_idx != 1) or
                  (act == "brain" and getattr(self, "use_snn", False)))
            fill = (58, 48, 38) if on else (255, 255, 255)
            pygame.draw.rect(surf, fill, r, border_radius=7)
            pygame.draw.rect(surf, (58, 48, 38), r, 1, border_radius=7)
            img = self._render(self.f_small, label, True, (250, 250, 248) if on else (58, 48, 38))
            surf.blit(img, (r.centerx - img.get_width() // 2,
                            r.centery - img.get_height() // 2))
        if self.flash_t > 0:
            img = self._render(self.f_small, self.flash, True, (190, 120, 60))
            surf.blit(img, (self.W // 2 - img.get_width() // 2, self.H - 38))

    def _on_button(self, act):
        if act == "bug":
            self.place_mode = not self.place_mode
            self.flash = ("点哪放哪" if self.place_mode else "退出放虫")
            self.flash_t = 1.5
        elif act == "speed":
            self.speed_idx = (self.speed_idx + 1) % 4
            self.flash = {0: "半速", 1: "正常", 2: "两倍速", 3: "四倍速"}[self.speed_idx]
            self.flash_t = 1.2
        elif act == "net":
            self.show_net = not self.show_net
        elif act == "brain":
            self._toggle_brain()
        elif act == "pause":
            self.paused = not self.paused
            self.flash, self.flash_t = ("暂停" if self.paused else "继续"), 1.2
        elif act == "reset":
            self.world.reset()
            self.expert = ExpertPet(seed=0)
            if self.policy is not None:
                self.policy.reset()
            self._clear_neuro()
            self.flash, self.flash_t = "重置", 1.2
        elif act == "hud":
            self.show_hud = not self.show_hud

    def _toggle_brain(self):
        if self.policy is None:
            self.flash, self.flash_t = "没有加载网络", 1.5
            return
        self.use_snn = not self.use_snn
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self._clear_neuro()
        self.flash = "网络驱动" if self.use_snn else "专家驱动"
        self.flash_t = 1.5
        print("  切换为：%s 驱动" % ("网络" if self.use_snn else "专家"))

    def run(self, max_frames=None):
        clock = pygame.time.Clock()
        dt = 1.0 / 30.0
        n = 0
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        return
                    if ev.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif ev.key == pygame.K_r:
                        self.world.reset()
                        self.expert = ExpertPet(seed=0)
                        if self.policy is not None:
                            self.policy.reset()
                        self._clear_neuro()
                    elif ev.key == pygame.K_b:
                        self.world.spawn_bug()
                    elif ev.key == pygame.K_h:
                        self.show_hud = not self.show_hud
                    elif ev.key == pygame.K_n:
                        self._toggle_brain()
                    elif ev.key == pygame.K_p and self.policy is not None:
                        self.policy.plastic = not getattr(self.policy, "plastic", False)
                        self.flash, self.flash_t = ("可塑 开" if self.policy.plastic else "可塑 关"), 1.2

                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    hit_btn = False
                    for act, r in self.btns:
                        if r.collidepoint(ev.pos):
                            self._on_button(act)
                            self.click_mute = 3
                            hit_btn = True
                            break
                    if not hit_btn:
                        if self.nut_rect and self.nut_rect.collidepoint(ev.pos):
                            self.drag_nut = True
                            self._set_nutrition(ev.pos[0])
                        elif self.place_mode:
                            self.world.bug_alive = 1
                            self.world.bug_x = float(ev.pos[0])
                            self.world.bug_y = float(ev.pos[1])
                            ang = float(self.world.rng.uniform(0, 6.283))
                            sp = float(self.world.rng.uniform(3.0, 7.0))
                            self.world.bug_vx = math.cos(ang) * sp
                            self.world.bug_vy = math.sin(ang) * sp
                            self.world.spawn_t = 1e9
                            self.flash, self.flash_t = "虫放这儿了", 1.2
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                    self.drag_nut = False

            mx, my = pygame.mouse.get_pos()
            pressed = pygame.mouse.get_pressed()[0]
            if self.click_mute > 0:
                self.click_mute -= 1
                pressed = False
            if self.flash_t > 0:
                self.flash_t -= dt
            self.world.set_pointer(mx, my, pressed)

            if self.drag_nut and pressed:
                self._set_nutrition(mx)

            if not self.paused:
                if self.speed_idx == 0:
                    reps = 1 if (n % 2 == 0) else 0
                else:
                    reps = {1: 1, 2: 2, 3: 4}[self.speed_idx]
                for _ in range(reps):
                    self._step_once(dt)

            surf = self.bg.copy()
            self._draw_bug(surf, self.world)
            self._draw_spider(surf, self.world)
            self._draw_hand(surf, self.world)
            if self.show_hud:
                self._draw_hud(surf, self.world, self.expert)
            self._draw_buttons(surf)
            self._draw_slider(surf)
            self._draw_net(surf)
            self._hint(surf)
            self.screen.blit(surf, (0, 0))
            pygame.display.flip()

            n += 1
            if max_frames is not None and n >= max_frames:
                return
            clock.tick(FPS)


if __name__ == "__main__":
    if "--pi" in sys.argv:
        FULLSCREEN = True
        TOUCH_ONLY = True
        PI_MODE = True
        W, H, FPS = 800, 480, 30
    print("=" * 56)
    print("  电子蜘蛛 · 桌面宠物")
    print("  按住身体 = 威胁    B = 放虫    空格暂停   R重置   H隐藏")
    print("=" * 56)
    try:
        View(W, H, FULLSCREEN).run()
    except Exception:
        import traceback
        traceback.print_exc()
        input("出错了，按回车退出")
