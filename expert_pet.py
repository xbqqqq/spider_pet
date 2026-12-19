# -*- coding: utf-8 -*-
"""
电子蜘蛛宠物 —— 规则大脑（老师）
============================================================
只用 36 维输入做决定：
  · 哪条腿在震（方向从这来）
  · 哪条腿被碰 / 身体被碰
  · 自己每条腿的角度和抬起
  · 营养 / 睡眠压力 / 疼痛

动作全部由脚完成：输出 8 个腿角 + 8 个抬起 + 1 个咬。
"""
import math
import numpy as np

import io_pet as io
from world_pet import BASE_DEG, BASE_RAD, SIDE

# 交替四足：这两组轮流支撑
GROUP_A = (0, 2, 5, 7)
GROUP_B = (1, 3, 4, 6)
PHASE_OFF = [0.0] * 8
for _i in GROUP_B:
    PHASE_OFF[_i] = 0.5

# 步态参数
WALK_HZ = 0.85
RUN_HZ = 1.70
GROOM_HZ = 1.2


class ExpertPet:
    def __init__(self, seed=0, hunger_rate=900.0):
        self.rng = np.random.default_rng(seed)
        self.hunger_rate = float(hunger_rate)   # 营养从满到空要多少秒
        self.mental = {"nutrition": 0.78, "sleep_pressure": 0.10, "pain": 0.0}
        self.behavior = "IDLE"
        self.behavior_t = 0.0
        self.phase = 0.0
        self.habit = 0.0          # 习惯化 0..1
        self.sens = 0.0           # 敏化（痛过之后更敏感）
        self.startle_t = 0.0
        self.bolt_t = 0.0        # 逃窜剩余时间
        self.last_turn = 0.0
        self.last_walk = 0.0
        self.last_amp = 0.0
        self.groom_t = 0.0
        self.bite_cd = 0.0
        self.idle_t = 0.0
        self.walk_t = 0.0
        self.t = 0.0
        self.speed_frac = 0.0
        self.last_dir_err = 0.0

    # ------------------------------------------------
    def _dir_err(self, world):
        """震动来自哪边（身体坐标系的角度，+ 表示在右前方）"""
        v = world.vib_dir()
        if v is None:
            return None
        err = math.atan2(v[1], v[0])
        # 正后方 ±20° 内，atan2 会在 +π/-π 之间来回翻，导致同一批对称震动
        # 既有 turn=+1 又有 turn=-1 的标签，网络只能学成 0。
        # 统一按正方向绕过去，消除这个歧义。
        if abs(abs(err) - math.pi) < 0.35:
            err = math.pi - 0.35
        return err

    # ------------------------------------------------
    def _wall_turn(self, world):
        """哪边腿感到墙 → 想朝远离墙的那边转（身体坐标系方向）"""
        ws = getattr(world, "wall_sense", None)
        if ws is None or float(np.max(ws)) < 0.18:
            return 0.0
        vx = vy = 0.0
        for i in range(8):
            w = float(ws[i])
            if w > 0.05:
                vx += math.cos(BASE_RAD[i]) * w
                vy += math.sin(BASE_RAD[i]) * w
        if abs(vx) + abs(vy) < 1e-6:
            return 0.0
        away = math.atan2(-vy, -vx)
        return max(-1.0, min(1.0, away * 1.4))

    # ------------------------------------------------
    def _pick(self, world):
        m = self.mental
        vib = world.vibrating
        hand = getattr(world, "hand_on_body", 0.0)
        bug_on = getattr(world, "bug_on_body", 0.0)
        mdist = getattr(world, "mouse_dist", 1.0)

        # 1) 手碰到身体 → 立刻全速逃
        if hand > 0:
            return "FLEE"
        # 1b) 刚逃过，还在惊魂未定 → 继续跑
        if getattr(self, "bolt_t", 0.0) > 0:
            return "FLEE"
        # 饱了就不理猎物（这是真蜘蛛的行为：吃饱后拒绝捕食）
        full = m["nutrition"] > io.FULL_TH
        # 2) 小虫爬到自己身上 → 拍它
        if bug_on > 0 and not full:
            return "GRAB"
        # 3) 疼 → 僵住
        if m["pain"] > 0.35:
            return "STARTLE"
        # 4) 腿感到震动 → 过去抓（优先于轻触）
        if vib and not full:
            return "GRAB"
        # 5) 腿被小虫碰到 → 抓
        if world.leg_touch.sum() > 0 and not full:
            return "GRAB"
        ws = getattr(world, "wall_sense", None)
        # 5b) 饱了并且附近有虫：不理它，也别被它带着走（贴墙时仍然先避墙）
        if full and (vib or bug_on > 0 or world.leg_touch.sum() > 0):
            if ws is not None and float(np.max(ws)) > 0.55:
                return "WALK"
            return "IDLE"
        # 6) 正在走路 / 梳毛，等它做完
        if self.behavior == "WALK" and self.walk_t > 0:
            return "WALK"
        if self.behavior == "GROOM" and self.groom_t < 2.2:
            return "GROOM"
        # 6b) 腿感到墙 → 走开（这是网络要学的，专家先示范）
        if ws is not None and float(np.max(ws)) > 0.55:
            return "WALK"
        # 7) 困
        if m["sleep_pressure"] > 0.80:
            return "SLEEP"
        # 8) 吃
        bd = world.bug_dir()
        hungry = m["nutrition"] < 0.50 or (self.behavior == "EAT" and m["nutrition"] < io.FULL_TH)
        if bd is not None and hungry and bd[2] < 110:
            return "EAT"
        # 9) 待着 —— 手凑得很近就先不动（全图感知，提前警觉）
        if mdist < 0.22:
            return "IDLE"
        if self.idle_t > 3.5 and self.rng.random() < 0.012:
            return "WALK"
        if self.idle_t > 6.0 and self.rng.random() < 0.004:
            return "GROOM"
        return "IDLE"

    # ------------------------------------------------
    def _gait(self, hz, amp=1.0, turn=0.0, plant_all=False):
        self.last_turn = float(turn)     # 记录真正的转向意图，给训练当标签
        self.last_amp = float(amp)
        """交替四足。返回 (8 个腿角, 8 个抬起)"""
        self.phase = getattr(self, "_phase", self.phase)   # 相位由世界时钟提供
        ang = np.zeros(8, dtype="float32")
        lif = np.zeros(8, dtype="float32")
        for i in range(8):
            s = (self.phase + PHASE_OFF[i]) % 1.0
            if s < 0.5:                       # 支撑相：脚踩地，往后扫
                sw = 1.0 - 4.0 * s
                lf = 0.0
            else:                             # 摆动相：抬起来，往前送
                u = (s - 0.5) * 2.0
                sw = -1.0 + 2.0 * u
                lf = math.sin(math.pi * u)
            a = sw * amp
            if SIDE[i] == 1:
                a *= (1.0 + 0.55 * turn)
            else:
                a *= (1.0 - 0.55 * turn)
            ang[i] = max(-1.0, min(1.0, a))
            lif[i] = lf
        if plant_all:
            lif[:] = 0.0
        return ang, lif

    # ------------------------------------------------
    def tick_mental(self, dt, world):
        """内部状态随时间变化（网络自己驱动时也要调用）"""
        m = self.mental
        m["nutrition"] = max(0.0, m["nutrition"] - dt / max(1.0, self.hunger_rate))
        # 叼在嘴里慢慢消化：9 秒把营养补满
        if getattr(world, "held_t", 0.0) > 0.0:
            m["nutrition"] = min(1.0, m["nutrition"] + dt / 9.0)
        if self.behavior == "SLEEP":
            m["sleep_pressure"] = max(0.0, m["sleep_pressure"] - dt / 60.0)
        else:
            m["sleep_pressure"] = min(1.0, m["sleep_pressure"] + dt / 600.0)
        if getattr(world, "hand_on_body", 0.0) > 0:
            m["pain"] = min(1.0, m["pain"] + dt * (0.30 + 0.60 * self.sens))
            self.sens = 1.0
        else:
            m["pain"] = max(0.0, m["pain"] - dt / 3.0)
        self.sens = max(0.0, self.sens - dt / 120.0)

    def act(self, world, dt):
        self.t += dt
        self._phase = getattr(world, "phase", 0.0)
        self.bolt_t = max(0.0, getattr(self, "bolt_t", 0.0) - dt)
        m = self.mental

        self.tick_mental(dt, world)

        # ---- 习惯化：一直被碰就慢慢习惯 ----
        if world.touching:
            self.habit = min(1.0, self.habit + dt * 0.30)
            self.idle_t = 0.0
        else:
            self.habit = max(0.0, self.habit - dt * 0.20)
            self.idle_t += dt

        # ---- 选行为 ----
        beh = self._pick(world)
        if beh != self.behavior:
            self.behavior = beh
            self.behavior_t = 0.0
            if beh == "STARTLE":
                self.startle_t = 0.0
            if beh == "FLEE":
                self.bolt_t = 2.6
            if beh == "GROOM":
                self.groom_t = 0.0
            if beh == "WALK":
                self.walk_t = float(self.rng.uniform(0.8, 2.2))
                self.idle_t = 0.0
        self.behavior_t += dt
        if self.behavior == "WALK":
            self.walk_t = max(0.0, self.walk_t - dt)

        err = self._dir_err(world)
        turn = 0.0
        self.last_turn = 0.0
        self.last_walk = 0.0
        hz = 0.0
        amp = 1.0
        ang, lif = np.zeros(8, dtype="float32"), np.zeros(8, dtype="float32")

        if beh == "IDLE":
            ang, lif = self._gait(0.10, amp=0.10, plant_all=True)
            ang += 0.02 * np.sin(np.arange(8) * 1.7 + self.t * 0.9)

        elif beh == "WALK":
            wturn = self._wall_turn(world)
            ang, lif = self._gait(WALK_HZ, amp=0.85, turn=wturn)
            self.last_walk = 1.0

        elif beh == "GRAB":
            turn = 0.0 if err is None else max(-1.0, min(1.0, err * 1.1))
            turn = max(-1.0, min(1.0, turn + 0.6 * self._wall_turn(world)))
            big = err is not None and abs(err) > 0.9
            if big:
                # 目标在侧后方/正后方：先原地踏步转向，不往前走
                ang, lif = self._gait(WALK_HZ * 0.75, amp=0.30, turn=turn)
                self.last_walk = 0.0
            else:
                ang, lif = self._gait(WALK_HZ * 1.15, amp=0.9, turn=turn)
                self.last_walk = 1.0

        elif beh == "FLEE":
            # 从手心方向的反方向跑；刚被碰时用更快的步频
            hz = RUN_HZ * 1.35 if self.bolt_t > 0 else RUN_HZ
            turn = 0.0
            ml = getattr(world, "mouse_local", None)
            if ml is not None and getattr(world, "mouse_dist", 1.0) < 0.75:
                away = math.atan2(-ml[1], -ml[0])
                turn = max(-1.0, min(1.0, away * 1.6))
            elif world.leg_touch.sum() > 0:
                lft = world.leg_touch[4:].sum()
                rgt = world.leg_touch[:4].sum()
                turn = max(-1.0, min(1.0, (rgt - lft) * 0.5))
            turn = max(-1.0, min(1.0, turn + 0.8 * self._wall_turn(world)))
            ang, lif = self._gait(hz, amp=1.0, turn=turn)
            self.last_walk = 1.0

        elif beh == "STARTLE":
            self.startle_t += dt
            k = min(1.0, self.startle_t / 0.18)
            ang = np.full(8, -0.95 * k, dtype="float32")
            lif = np.zeros(8, dtype="float32")
            if self.startle_t > 0.9:
                self.habit = max(self.habit, 0.4)

        elif beh == "SETTLE":
            # 慢慢摊开：腿角往 +0.35 爬，全部落地
            ang = np.full(8, 0.35, dtype="float32")
            lif = np.zeros(8, dtype="float32")
            # 用相位做极慢的舒展
            self.phase = (self.phase + 0.05 * dt) % 1.0
            ang += 0.06 * np.sin(np.arange(8) * 0.9 + self.phase * 6.28)

        elif beh == "SLEEP":
            ang = np.full(8, -0.55, dtype="float32")
            lif = np.zeros(8, dtype="float32")
            ang += 0.015 * np.sin(self.t * 0.7 + np.arange(8))

        elif beh == "GROOM":
            self.groom_t += dt
            self.phase = (self.phase + GROOM_HZ * dt) % 1.0
            ang = np.zeros(8, dtype="float32")
            lif = np.zeros(8, dtype="float32")
            for i in (4, 5):
                ang[i] = 0.75 + 0.25 * math.sin(self.phase * 6.28 + i)
                lif[i] = 0.55 + 0.45 * max(0.0, math.sin(self.phase * 6.28 + i))
            for i in (0, 1, 2, 3, 6, 7):
                ang[i] = -0.15

        elif beh == "EAT":
            bd = world.bug_dir()
            if bd is not None:
                rel = math.atan2(bd[1], bd[0]) - world.head
                rel = (rel + math.pi) % (2 * math.pi) - math.pi
                turn = max(-1.0, min(1.0, rel * 1.2))
                if bd[2] > 70:
                    turn = max(-1.0, min(1.0, turn + 0.5 * self._wall_turn(world)))
                if bd[2] > 48:
                    # 还远 → 朝虫走过去；方向差太多就先慢慢转身
                    big = abs(rel) > 0.7
                    ang, lif = self._gait(0.32 if big else 0.55,
                                          amp=0.25 if big else 0.55, turn=turn)
                    self.last_walk = 0.0 if big else 1.0
                else:
                    # 到嘴边 → 蹲住，用前腿往里送
                    ang, lif = self._gait(0.10, amp=0.06, plant_all=True)
                    ang[:] = 0.30
                    ang[0] = ang[4] = 0.55
                    lif[:] = 0.0
                    lif[0] = lif[4] = 0.30 * (0.5 + 0.5 * math.sin(self.t * 6.0))
                    self.last_walk = 0.0
            else:
                ang, lif = self._gait(0.10, amp=0.06, plant_all=True)

        # ---- 咬 ----
        bite = 0.0
        self.bite_cd = max(0.0, self.bite_cd - dt)
        bd = world.bug_dir()
        if (beh in ("EAT", "GRAB") and bd is not None and bd[2] < 54
                and m["nutrition"] < io.FULL_TH and self.bite_cd <= 0):
            bite = 1.0
            self.bite_cd = 0.5
            m["nutrition"] = min(1.0, m["nutrition"] + 0.55)

        a = io.zero_action()
        a[io.LEG_ANGLE] = np.clip(ang, -1, 1)
        a[io.LEG_LIFT] = np.clip(lif, 0, 1)
        a[io.BITE] = bite
        return a
