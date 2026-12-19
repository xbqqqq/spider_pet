# -*- coding: utf-8 -*-
"""
电子蜘蛛宠物 —— 世界
============================================================
腿 = 一个角度关节 + 一个抬起。
所有移动都是"脚推出来的"：没有 MOVE/TURN，身体被动。
"""
import math
import random
import numpy as np
from cpg_pet import HalfCenterCPG

import io_pet as io

W, H = 1000, 700
MARGIN = 115          # 让整只蜘蛛（含腿）都留在屏幕内
STEER_RATE = 1.6    # 转向：每秒最大 1.6 弧度（要配得上腿部步频）
# 兴奋池：网络说「走」就往里加，没刺激就漏掉。
# 兴奋高 → 步频快、步幅大；兴奋到顶 = 扑出去（不是脚本里的动作，是自然结果）。
EXC_RISE = 1.2      # 每秒加多少
EXC_FALL = 1.0      # 每秒漏多少
EXC_IDLE = 0.15     # 低于这个就算停住
EXC_MAX = 1.5
# --- A 类：让系统有点"活东西"的不精确 ---
HAB_DECAY = 0.35        # 持续受刺激时，感受器每秒适应多少
HAB_RECOVER = 0.55      # 刺激消失后每秒恢复多少
HAB_FLOOR = 0.35        # 适应到最低只剩 35% 的敏感度
SENS_SEC = 30.0         # 被吓一次之后「神经过敏」持续多久
CIRCADIAN_SEC = 720.0   # 昼夜周期（真实是一天，桌面宠物 12 分钟才看得出来）
IDLE_DRIVE = 0.72       # 待机时 CPG 的空转底噪（低于 0.65 就完全不放电）
IDLE_BURST_GAP = (7.0, 16.0)   # 每隔这么久自发走一两步
# 平滑转身（真实身体有惯性，不是一步到位）
YAW_TAU = 0.28      # 角速度追随目标的时间常数（秒）：约 8 帧才跟上
YAW_MAX = 1.15      # 最大角速度（弧度/秒）
WALL_RANGE = 95.0   # 腿离屏幕边多近算「感到墙」（像素）

# ---------------- 几何 ----------------
BODY_R = 24.0
ABDOMEN_R = 34.0
LEG_LEN = 84.0
SENSE_REF = 10.0 * LEG_LEN   # 感觉距离的归一化基准：与窗口尺寸无关
HIP_R = BODY_R * 0.60
LANE_HALF = math.radians(16.0)   # 每条腿的角度车道半宽
SWING_MAX = 0.88                    # 摆动目标上限（防止与邻腿交叉）
SWING_DEG = 18.0                 # 单关节能摆多少度
STROKE = math.radians(SWING_DEG)
LIFT_PX = 22.0                   # 抬起时脚点往上提多少（只影响画法）

# 0-3 右侧（前→后），4-7 左侧（前→后）。屏幕 y 向下。
BASE_DEG = (38.0, 72.0, 106.0, 140.0, -38.0, -72.0, -106.0, -140.0)
BASE_RAD = [math.radians(d) for d in BASE_DEG]
# +1 = 脚往前，右侧要减角度、左侧要加角度
DIR_SIGN = [-1.0] * 4 + [1.0] * 4
SIDE = [0, 0, 0, 0, 1, 1, 1, 1]   # 0=右 1=左
AIM_GAIN = 1.8
USE_NET_TURN = True     # 是否采用网络自己的转向输出                # 趋振反射强度
AIM_SIGN = 1.0                 # 若转向反了改成 -1.0

# ---------------- 物理 ----------------
TURN_RATE = 2.6         # 左腿比右腿多摆多少 → 每秒偏航多少弧度
SCOOP_RANGE = 34.0     # 前腿能够到的范围
SCOOP_SPEED = 170.0     # 最多每秒把猎物往回拉多少像素
DIGEST_SEC = 9.0        # 咬中以后叼在嘴里多久（这段算"吃"）
CPG_RATE = 14.0
CPG_HZ = 1.45                    # 振荡器满发放率时的步频(Hz)                 # CPG 摆动速率上限（每秒）
PHASE_HZ = 0.8          # 步态时钟频率（每秒一圈）
MAX_SPEED = 160.0
YAW_GAIN = 1.4
TURN_ASYM = 0.5     # 左右腿摆幅不对称强度（turn=±1 时相差 ±0.5）
SWING_RATE = 4.2                 # 每秒能改变多少 angle 单位
LIFT_RATE = 5.0
BITE_R = 42.0                     # 口器够得着的半径（相对体型）
PLANT_TH = 0.16
REACH = LEG_LEN                 # 脚到髋的实际半径（腿伸直）
GAIT_CPG = True                 # True = 步态波形由 CPG 生成，网络只管油门/转向
GROUP_A = (0, 2, 5, 7)          # 交替四足：A 组先抬
GROUP_B = (1, 3, 4, 6)
MAX_LIFTED = 8                 # 8 = 关闭强制分组（先单独测相位归零）                  # lift 低于这个算踩在地上

# ---------------- 传感 ----------------
TOUCH_R = 18.0
VIB_RANGE = 170.0
VIB_MOVE_TH = 45.0
BUG_VIB_RANGE = 170.0
EAT_DIST = 70.0           # 前腿伸直比身体长得多，70 px 够得着

C_LEG = (150, 112, 78)
C_LEG_LIFT = (196, 160, 116)


class SpatialMemory:
    """空间记忆：走过哪里、最后一次在哪看见/吃到猎物。"""

    def __init__(self, w, h, cell=40.0):
        self.w, self.h = float(w), float(h)
        self.cell = float(cell)
        self.cols = max(1, int(math.ceil(self.w / self.cell)))
        self.rows = max(1, int(math.ceil(self.h / self.cell)))
        self.visits = np.zeros((self.rows, self.cols), dtype="int32")
        self.last_bug = None
        self.last_bug_t = -999.0
        self.home = (self.w * 0.5, self.h * 0.5)
        self.food = []
        self.t = 0.0

    def mark(self, x, y):
        c = min(self.cols - 1, max(0, int(x / self.cell)))
        r = min(self.rows - 1, max(0, int(y / self.cell)))
        self.visits[r, c] += 1

    def see_bug(self, x, y, t):
        self.last_bug = (float(x), float(y))
        self.last_bug_t = float(t)

    def eat_bug(self, x, y, t):
        self.food.append((float(x), float(y), float(t)))
        if len(self.food) > 8:
            self.food = self.food[-8:]

    def target(self):
        if self.last_bug is not None:
            return self.last_bug
        if self.food:
            return self.food[-1][:2]
        return None          # 没记忆过猎物就不乱走

    def explored_frac(self):
        return float((self.visits > 0).mean())

    def current_cell(self, x, y):
        c = min(self.cols - 1, max(0, int(x / self.cell)))
        r = min(self.rows - 1, max(0, int(y / self.cell)))
        return r, c


class PetWorld:
    def __init__(self, w=W, h=H, seed=0):
        self.w, self.h = w, h
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------
    def reset(self):
        self.x, self.y = self.w * 0.5, self.h * 0.5
        self.head = 0.0
        self.t = 0.0
        self.phase = 0.0
        self.cpg = HalfCenterCPG(seed=0, dt=1 / 30.0)
        self._walk_on = False          # 走得开的迟滞锁存
        self.excite = 0.0             # 兴奋池
        self.hab_vib = 1.0            # 震动感受器适应
        self.hab_touch = 1.0          # 触觉感受器适应
        self.hab_body = 1.0           # 身体触觉适应
        self.sensitize = 0.0          # 惊跳余波（0~1）
        self.sleep_now = 0.0          # 最近一次读到的睡眠压力
        self.idle_burst = 0.0         # 自发性走两步的包络
        self.idle_next = 9.0          # 还有多久自发走两步
        self.rand = random.Random(12345)
        self.bob = 0.0                # 身体上下起伏（画法用）
        self.nutrition_now = 0.8      # 最近一次读到的营养
        self.gpos = np.zeros(2)      # 两组腿各自的前后位置 -1..1
          # 步态时钟相位 0..1
        self._peak = np.zeros(8, dtype="float32")
        self._wall_touch = np.zeros(8, dtype=np.float32)
        self.swing = np.zeros(8, dtype="float32")
        self.lift = np.zeros(8, dtype="float32")
        self.hist_angle = np.zeros(8, dtype="float32")  # 平滑后的感受值

        self.px, self.py = -999.0, -999.0
        self.pvx = self.pvy = 0.0
        self.pspeed = 0.0
        self.pressed = False

        self.leg_touch = np.zeros(8, dtype="float32")
        self.leg_vib = np.zeros(8, dtype="float32")
        self.body_touch = 0.0
        self.hand_on_body = 0.0
        self.bug_on_body = 0.0
        self.contact_src = 0.0
        self.mouse_local = (1.0, 0.0)
        self.mouse_dist = 1.0
        self.touching = False
        self.vibrating = False
        self.since_touch = 999.0

        self.last_action = io.zero_action()
        self.bite_timer = 0.0
        self.bites = 0

        self.bug_alive = 0
        self.held_t = 0.0
        self.bug_x = self.w * 0.72
        self.bug_y = self.h * 0.68
        self.bug_vx = 12.0
        self.bug_vy = 8.0

        self._last_local = [self._foot_local(i) for i in range(8)]
        self.feet = [None] * 8
        self.joints = [None] * 8
        self.legs = [None] * 8
        self._feet_w = [None] * 8      # 踩住不动时脚在世界里的位置
        self.yaw_vel = 0.0
        self.wall_sense = np.zeros(8, dtype="float32")
        self.spatial = SpatialMemory(self.w, self.h)
        self.spatial.home = (self.x, self.y)
        self.update_legs()

    # ------------------------------------------------
    def spawn_bug(self):
        """扔一只小虫进来（按 B 键）"""
        self.bug_alive = 1
        self.bug_x = float(self.rng.uniform(90, self.w - 90))
        self.bug_y = float(self.rng.uniform(90, self.h - 90))
        ang = float(self.rng.uniform(0.0, 6.283))
        sp = float(self.rng.uniform(3.0, 7.0))   # 虫子要慢，蜘蛛才追得上（原来 10~18 跟蜘蛛一样快）
        self.bug_vx = math.cos(ang) * sp
        self.bug_vy = math.sin(ang) * sp

    # ------------------------------------------------
    def set_pointer(self, x, y, pressed=False):
        dt = 1.0 / 30.0
        dx, dy = x - self.px, y - self.py
        if self.px > -900:
            self.pvx, self.pvy = dx / dt, dy / dt
        self.px, self.py = float(x), float(y)
        self.pressed = bool(pressed)
        inst = math.hypot(self.pvx, self.pvy)
        self.pspeed += (inst - self.pspeed) * 0.35

    # ------------------------------------------------
    def _leg_angle(self, i):
        return BASE_RAD[i] + DIR_SIGN[i] * self.swing[i] * STROKE

    def update_legs(self):
        c, s = math.cos(self.head), math.sin(self.head)
        for i in range(8):
            a = self._leg_angle(i)
            hx = c * (math.cos(BASE_RAD[i]) * HIP_R) - s * (math.sin(BASE_RAD[i]) * HIP_R)
            hy = s * (math.cos(BASE_RAD[i]) * HIP_R) + c * (math.sin(BASE_RAD[i]) * HIP_R)
            lx, ly = math.cos(a) * LEG_LEN, math.sin(a) * LEG_LEN
            wx = self.x + hx + c * lx - s * ly
            wy = self.y + hy + s * lx + c * ly
            hip = (self.x + hx, self.y + hy)

            # 踩住的腿：脚钉在原来的世界位置，身体走/转都拖不动它
            if self.lift[i] < PLANT_TH and self._feet_w[i] is not None:
                fx, fy = self._feet_w[i]
                dx, dy = fx - hip[0], fy - hip[1]
                d = math.hypot(dx, dy)
                if d > REACH:                       # 够不着了才把它滑过去
                    k = REACH / max(d, 1e-6)
                    fx, fy = hip[0] + dx * k, hip[1] + dy * k
                self._feet_w[i] = (fx, fy)
            else:
                fx, fy = wx, wy
                self._feet_w[i] = (fx, fy)

            knee = ((hip[0] + fx) * 0.5, (hip[1] + fy) * 0.5)
            self.joints[i] = (hip, knee)
            self.feet[i] = (fx, fy)
            self.legs[i] = (hip, knee, (fx, fy))

        # 踩地的脚不许交叉：同一侧的腿按角度必须保持前后顺序
        self._fix_crossing(c, s)

        # 每条腿离屏幕边缘多近（0=远，1=贴墙）→ 给网络看，让它自己决定怎么办
        ws = np.zeros(8, dtype="float32")
        for i in range(8):
            fx, fy = self.feet[i]
            d = min(fx, self.w - fx, fy, self.h - fy)
            ws[i] = max(0.0, min(1.0, 1.0 - d / WALL_RANGE))
        self.wall_sense = ws

    def _fix_crossing(self, c, s):
        """只有抬起来的腿受车道约束；踩地的脚必须钉在原地，不能被身体转动拖走"""
        HALF = LANE_HALF
        for i in range(8):
            if self.lift[i] < PLANT_TH:
                continue
            fx, fy = self._feet_w[i]
            a = math.atan2(fy - self.y, fx - self.x) - self.head
            while a > math.pi:
                a -= 2 * math.pi
            while a < -math.pi:
                a += 2 * math.pi
            lo = BASE_RAD[i] - HALF
            hi = BASE_RAD[i] + HALF
            if lo <= a <= hi:
                continue
            na = min(hi, max(lo, a)) + self.head
            r = math.hypot(fx - self.x, fy - self.y)
            nx = self.x + math.cos(na) * r
            ny = self.y + math.sin(na) * r
            self._feet_w[i] = (nx, ny)
            hip = self.legs[i][0]
            knee = ((hip[0] + nx) * 0.5, (hip[1] + ny) * 0.5)
            self.joints[i] = (hip, knee)
            self.feet[i] = (nx, ny)
            self.legs[i] = (hip, knee, (nx, ny))

        # 踩地的腿：正常转动时不拖它，只有相邻两条真交叉了才最小幅度摆开
        GAP = math.radians(3.0)
        for side in (False, True):
            idx = sorted(i for i in range(8) if SIDE[i] == side)
            prev_a = None
            for i in idx:
                if self.lift[i] >= PLANT_TH:
                    prev_a = None
                    continue
                fx, fy = self._feet_w[i]
                a = math.atan2(fy - self.y, fx - self.x) - self.head
                ok = True
                if prev_a is not None:
                    d = ((a - prev_a + math.pi) % (2.0 * math.pi)) - math.pi
                    if (not side and d < GAP) or (side and d > -GAP):
                        ok = False
                        want = (prev_a + GAP) if not side else (prev_a - GAP)
                        na = want + self.head
                        r = math.hypot(fx - self.x, fy - self.y)
                        nx = self.x + math.cos(na) * r
                        ny = self.y + math.sin(na) * r
                        self._feet_w[i] = (nx, ny)
                        hip = self.legs[i][0]
                        knee = ((hip[0] + nx) * 0.5, (hip[1] + ny) * 0.5)
                        self.joints[i] = (hip, knee)
                        self.feet[i] = (nx, ny)
                        self.legs[i] = (hip, knee, (nx, ny))
                        a = want
                prev_a = a

    def _foot_local(self, i, swing=None):
        sw = self.swing[i] if swing is None else swing
        a = BASE_RAD[i] + DIR_SIGN[i] * sw * STROKE
        return (math.cos(BASE_RAD[i]) * HIP_R + math.cos(a) * REACH,
                math.sin(BASE_RAD[i]) * HIP_R + math.sin(a) * REACH)

    # ------------------------------------------------
    def step(self, action, dt):
        # 步态时钟只在「真的在迈腿」时才走：
        # 腿几乎不动 → 时钟停 → 网络看到的节律信号也停 → 稳定在静止。
        # （真实生物也是这样：CPG 只在运动时被开启）
        raw = np.asarray(action, dtype="float32")
        is_intent = raw.shape[0] in (3, 4)

        # 3 维 = 网络意图（走 / 转 / 咬）；17 维 = 专家动作
        if is_intent:
            walk = float(np.clip(raw[0], 0.0, 1.0))
            turn = float(np.clip(raw[1], -1.0, 1.0))
            bite_in = float(np.clip(raw[2], 0.0, 1.0))
            scoop = float(np.clip(raw[3], 0.0, 1.0)) if raw.shape[0] >= 4 else 0.0
            a = np.zeros(17, dtype="float32")
            a[io.LEG_ANGLE] = walk
            a[io.BITE] = bite_in
        else:
            a = raw
            walk = min(1.0, float(np.mean(np.abs(a[io.LEG_ANGLE]))) / 0.25)
            # 专家动作本身左右腿摆幅差 = 0.55*turn 左右；用左右均值差还原转向意图
            # （不能用 GROUP_A/GROUP_B 的均值差——那是反相交替的相位差，符号每半周期翻一次）
            lft = float(np.mean(np.abs(a[io.LEG_ANGLE][4:])))
            rgt = float(np.mean(np.abs(a[io.LEG_ANGLE][:4])))
            turn = max(-1.0, min(1.0, (lft - rgt) / (lft + rgt + 1e-6) * 1.8))
            bite_in = float(np.clip(a[io.BITE], 0.0, 1.0))
            scoop = 0.0
        self.last_action = a.copy()

        # 1) 目标角度 / 抬起，带速率限制（只在 17 维专家动作时用）
        if not is_intent:
            #    支撑相约束：任何时刻最多 4 条腿离地（8 条腿必须有一半踩在地上）。
            #    网络如果想让所有腿都抬，就把「相对最低的那 4 条」按回地面。
            tl_all = np.clip(np.asarray(a[io.LEG_LIFT], dtype="float64"), 0.0, 1.0)
            if int(np.count_nonzero(tl_all > PLANT_TH)) > MAX_LIFTED:
                order = np.argsort(tl_all)              # 从小到大
                for rank, idx in enumerate(order):
                    if rank < 8 - MAX_LIFTED:
                        tl_all[idx] = 0.0               # 最低的那几条按回地面

            for i in range(8):
                tgt = float(np.clip(a[io.LEG_ANGLE][i], -1.0, 1.0))
                dv = tgt - self.swing[i]
                mx = SWING_RATE * dt
                self.swing[i] += max(-mx, min(mx, dv))
                tl = float(tl_all[i])
                dl = tl - self.lift[i]
                ml = LIFT_RATE * dt
                self.lift[i] += max(-ml, min(ml, dl))

        # 1b) 脉冲半中心振荡器：A/B 两池互相抑制，自己产生交替节律。
        #     它给出的发放率决定「步态时钟走多快」和「步幅多大」；
        #     池停 → 时钟停 → 腿真的不动。
        # 迟滞：>0.20 才起步、<0.08 才停下，避免在阈值附近抖
        if is_intent:                       # 只有 4 维意图走路时
            # 有转向意图也要让腿真的迈起来（原地踏步转身），否则会「身体转、脚不动」
            activity = max(walk, 0.75 * abs(turn))
            self.excite += (activity * EXC_RISE - self.excite * EXC_FALL) * dt
            self.excite = max(0.0, min(EXC_MAX, self.excite))
        else:                               # 专家直驱：直接给满
            self.excite = 1.0
        self._walk_on = self.excite > EXC_IDLE

        # 自发走两步：长时间没动静时，节律回路会自己蹦一下
        self.idle_next -= dt
        if self.idle_next <= 0.0:
            self.idle_next = self.rand.uniform(*IDLE_BURST_GAP)
            self.idle_burst = 1.4
        self.idle_burst = max(0.0, self.idle_burst - dt)

        if self._walk_on:
            drive = 0.15 + 1.15 * self.excite + 0.45 * (self.idle_burst / 1.4)
        else:
            drive = IDLE_DRIVE + 0.45 * (self.idle_burst / 1.4)   # 待机底噪 + 偶尔蹦一下

        rate, _ = self.cpg.step(drive, dt)
        ra, rb_ = float(rate[0]), float(rate[1])
        raw = min(1.0, (ra + rb_) / 0.55)

        # 昼夜 + 睡眠 + 惊跳余波，一起调制"动作有多利索"
        circ = 0.5 + 0.5 * math.cos(2.0 * math.pi * (self.t / CIRCADIAN_SEC))
        act = (0.82 + 0.30 * circ) * (1.0 - 0.55 * self.sleep_now) * (1.0 + 0.40 * self.sensitize)
        act = max(0.25, min(1.6, act))

        burst = 1.0 + 2.55 * max(0.0, self.excite - 0.80)   # 兴奋攒到顶 → 又急又大步
        if self._walk_on:
            strength = min(1.3, raw * min(1.35, burst) * act)
        else:
            strength = raw * 0.40 * act                     # 待机：小幅度，不推动身体

        self.phase = (self.phase + CPG_HZ * strength * min(1.5, burst) * dt) % 1.0
        self.bob = math.sin(self.phase * math.pi * 4.0) * 1.6 * strength
        for i in range(8):
            u = (self.phase + (0.0 if i in GROUP_A else 0.5)) % 1.0
            if u < 0.5:                      # 支撑相：脚踩地，身体被往前推
                sw_t = 1.0 - 4.0 * u
                li_t = 0.0
            else:                            # 摆动相：抬腿，往前送
                ss = (u - 0.5) * 2.0
                sw_t = -1.0 + 2.0 * ss
                li_t = math.sin(math.pi * ss)
            _side = 1.0 if SIDE[i] else -1.0      # 1=左侧，-1=右侧
            sw_t = max(-SWING_MAX, min(SWING_MAX, (sw_t - turn * TURN_ASYM * _side) * strength))
            ds = sw_t - self.swing[i]
            mx = CPG_RATE * dt
            self.swing[i] += max(-mx, min(mx, ds))
            dl = li_t * strength - self.lift[i]
            ml = LIFT_RATE * dt
            self.lift[i] += max(-ml, min(ml, dl))

        # 2) 咬
        # 咬是口器反射：猎物碰到口器就咬（真实蜘蛛也是局部反射，不需要大脑判断）
        mx = self.x + math.cos(self.head) * BODY_R * 0.95
        my = self.y + math.sin(self.head) * BODY_R * 0.95

        # 扒拉：前腿把够得着的猎物往嘴边拖
        if scoop > 0.05 and self.bug_alive > 0:
            ddx, ddy = mx - self.bug_x, my - self.bug_y
            dd = math.hypot(ddx, ddy)
            if 1e-6 < dd < SCOOP_RANGE:
                stp = SCOOP_SPEED * scoop * dt
                self.bug_x += ddx / dd * stp
                self.bug_y += ddy / dd * stp

        # 饱了就不再张嘴（真蜘蛛吃饱会拒绝猎物；已在嘴里消化时不重复咬）
        if (self.bug_alive > 0 and self.nutrition_now < io.FULL_TH
                and self.held_t <= 0.0
                and math.hypot(self.bug_x - mx, self.bug_y - my) < BITE_R):
            if self.bite_timer <= 0.0:
                self.bite_timer = 0.30
                self.bites += 1
                self.held_t = DIGEST_SEC
        bite = float(bite_in)
        if (bite > 0.5 and self.bite_timer <= 0.0
                and self.nutrition_now < io.FULL_TH and self.held_t <= 0.0):
            self.bite_timer = 0.25
            self.bites += 1
            if self.bug_alive > 0 and math.hypot(self.bug_x - self.x, self.bug_y - self.y) < EAT_DIST:
                self.held_t = DIGEST_SEC
        self.bite_timer = max(0.0, self.bite_timer - dt)

        # 3) 腿动完之后的位置 vs 上一帧的位置，差值决定身体被推多少
        old_local = self._last_local if getattr(self, "_last_local", None) is not None \
            else [self._foot_local(i) for i in range(8)]
        new_local = [self._foot_local(i) for i in range(8)]

        push_x = push_y = 0.0
        n = 0
        for i in range(8):
            if self.lift[i] >= PLANT_TH:
                continue                      # 抬起来的腿不产生推力
            push_x += old_local[i][0] - new_local[i][0]
            push_y += old_local[i][1] - new_local[i][1]
            n += 1
        self._last_local = new_local

        if n > 0:
            tmx = push_x / n
            tmy = push_y / n
            if is_intent:
                # walk=0 时不给前进分量：纯 turn 才是真正的原地转身
                ps = min(1.0, walk * 1.5)
                tmx *= ps
                tmy *= ps
            c, s = math.cos(self.head), math.sin(self.head)
            wdx = c * tmx - s * tmy
            wdy = s * tmx + c * tmy
            sp = math.hypot(wdx, wdy) / max(dt, 1e-6)
            if sp > MAX_SPEED:
                k = MAX_SPEED / sp
                wdx *= k
                wdy *= k
            self.x = min(self.w - MARGIN, max(MARGIN, self.x + wdx))
            self.y = min(self.h - MARGIN, max(MARGIN, self.y + wdy))

            # 转向：网络给出转向意图（神经输出）→ 腿按 CPG 步态真的在迈（gate）
            # → 角速度带惯性平滑逼近目标，需要好几步才转到位，而不是一帧弹过去。
            yaw_gate = min(1.0, strength / 0.20)
            yaw_des = max(-YAW_MAX, min(YAW_MAX, STEER_RATE * turn * yaw_gate))
            self.yaw_vel += (yaw_des - self.yaw_vel) * min(1.0, dt / YAW_TAU)
            self.yaw_vel = max(-YAW_MAX, min(YAW_MAX, self.yaw_vel))
            self.head = (self.head + self.yaw_vel * dt) % (2.0 * math.pi)
        else:
            # 没有腿踩地 → 没法转身，角速度自然衰减
            self.yaw_vel += (0.0 - self.yaw_vel) * min(1.0, dt / YAW_TAU)
            self.head = (self.head + self.yaw_vel * dt) % (2.0 * math.pi)

        # 6) 小虫
        if self.bug_alive > 0 and self.held_t > 0.0:
            # 叼在嘴里：钉在嘴边，不动也不震，碰不到身体；消化完才消失
            self.held_t = max(0.0, self.held_t - dt)
            self.bug_x = mx
            self.bug_y = my
            if self.held_t <= 0.0:
                self.bug_alive = 0
                self.spatial.eat_bug(self.x, self.y, self.t)
        elif self.bug_alive > 0:
            self.bug_x += self.bug_vx * dt
            self.bug_y += self.bug_vy * dt
            if self.bug_x < MARGIN or self.bug_x > self.w - MARGIN:
                self.bug_vx *= -1
            if self.bug_y < MARGIN or self.bug_y > self.h - MARGIN:
                self.bug_vy *= -1

        # 7) 传感
        self.update_legs()
        touch = np.zeros(8, dtype="float32")
        vib = np.zeros(8, dtype="float32")

        # 只有小虫能碰到腿 / 引起震动
        bug_d = 9e9
        if self.bug_alive > 0:
            bug_d = math.hypot(self.bug_x - self.x, self.bug_y - self.y)
            if bug_d < VIB_RANGE:
                self.spatial.see_bug(self.bug_x, self.bug_y, self.t)
            bug_moving = math.hypot(self.bug_vx, self.bug_vy) > 1.0   # 阈值要低于虫子速度（3~7）
            ds = []
            for i in range(8):
                hx, hy = self.joints[i][0]
                kx, ky = self.joints[i][1]
                fx, fy = self.feet[i]
                d = min(_pt_seg(self.bug_x, self.bug_y, hx, hy, kx, ky),
                        _pt_seg(self.bug_x, self.bug_y, kx, ky, fx, fy))
                ds.append(d)
                if d < TOUCH_R:
                    touch[i] = 1.0
            # 震动：不管多远，只报离声源最近的那几条腿——这样离得远也能判断方位
            if bug_moving:
                near = min(ds)
                lim = max(near * 1.15 + 5.0, VIB_RANGE * 0.16)
                order = np.argsort(ds)
                for j, i in enumerate(order):
                    if ds[i] <= lim and j < 3:   # 最多 3 条腿报震动，方位才说得清
                        vib[i] = 1.0
        self.leg_touch = touch
        self.leg_vib = vib

        # 手：位置全屏感知，但只有按在身体上才算"碰到"
        md = math.hypot(self.px - self.x, self.py - self.y)
        # 身体不是一个点：头胸部一个圆 + 腹部一个圆，按哪块都算被按住
        abd_x = self.x - math.cos(self.head) * ABDOMEN_R * 0.95
        abd_y = self.y - math.sin(self.head) * ABDOMEN_R * 0.95
        md_abd = math.hypot(self.px - abd_x, self.py - abd_y)
        hit = (md < BODY_R + 14.0) or (md_abd < ABDOMEN_R + 14.0)
        self.hand_on_body = 1.0 if (self.pressed and hit) else 0.0
        self.bug_on_body = 1.0 if (self.bug_alive > 0 and self.held_t <= 0.0
                                   and bug_d < BODY_R + 8.0) else 0.0
        self.body_touch = max(self.hand_on_body, self.bug_on_body)
        self.contact_src = 1.0 if self.hand_on_body > 0 else 0.0

        # 手在身体坐标系里的方向 + 距离
        c, s = math.cos(self.head), math.sin(self.head)
        dx, dy = self.px - self.x, self.py - self.y
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        dl = math.hypot(lx, ly) + 1e-6
        self.mouse_local = (lx / dl, ly / dl)
        # 归一化用固定基准（= 10 条腿长），不用窗口对角线 ——
        # 否则换个窗口尺寸，同样的手部位置算出来的数值就变了，网络会直接外推发疯。
        self.mouse_dist = min(1.0, dl / SENSE_REF)

        self.touching = bool(touch.max() > 0 or self.body_touch > 0)
        self.vibrating = bool(vib.max() > 0)
        self.since_touch = 0.0 if self.touching else self.since_touch + dt

        # 感受值：角度和抬起也做点平滑，像真的本体感受
        tgt_ang = self.swing.copy()
        self.hist_angle += (tgt_ang - self.hist_angle) * min(1.0, 18.0 * dt)

        self.t += dt
        self.spatial.t = self.t
        self.spatial.mark(self.x, self.y)

    # ------------------------------------------------
    def observe(self, mental):
        # --- 感受器适应（习惯化）：刺激持续就变钝，停了就恢复 ---
        def _hab(h, on, dt=1.0 / 30.0):
            if on:
                return max(HAB_FLOOR, h - HAB_DECAY * dt)
            return min(1.0, h + HAB_RECOVER * dt)

        self.hab_vib = _hab(self.hab_vib, self.leg_vib.max() > 0.5)
        self.hab_touch = _hab(self.hab_touch, self.leg_touch.max() > 0.5)
        self.hab_body = _hab(self.hab_body, self.body_touch > 0.5)
        # 被按住 / 疼 → 神经过敏一阵子
        if self.body_touch > 0.5 or mental["pain"] > 0.30:
            self.sensitize = 1.0
        self.sensitize = max(0.0, self.sensitize - 1.0 / SENS_SEC / 30.0)
        self.sleep_now = mental["sleep_pressure"]

        o = np.zeros(io.N_IN, dtype="float32")
        # 震动不做适应性衰减：专家示范和网络看到的必须是同一个信号，
        # 否则追得久一点输入就衰减到 0.35，网络会以为「没刺激了」而停下。
        o[io.LEG_VIB] = self.leg_vib
        o[io.LEG_TOUCH] = self.leg_touch * self.hab_touch
        o[io.BODY_TOUCH] = self.body_touch * self.hab_body
        o[io.CONTACT_SRC] = self.contact_src
        o[io.MOUSE_DIR] = self.mouse_local
        o[io.MOUSE_DIST] = self.mouse_dist
        o[io.LEG_ANGLE_SENSE] = self.hist_angle
        o[io.LEG_LIFT_SENSE] = self.lift
        o[io.NUTRITION] = mental["nutrition"]
        self.nutrition_now = mental["nutrition"]
        o[io.HOLDING] = 1.0 if self.held_t > 0 else 0.0
        o[io.SLEEP_PRESSURE] = mental["sleep_pressure"]
        o[io.PAIN] = mental["pain"]
        o[io.RHYTHM_SIN] = math.sin(2.0 * math.pi * self.phase)
        o[io.RHYTHM_COS] = math.cos(2.0 * math.pi * self.phase)
        o[io.WALL_SENSE] = self.wall_sense
        return np.clip(o, -1.0, 1.0)

    # ------------------------------------------------
    def bug_dir(self):
        if self.bug_alive <= 0:
            return None
        dx, dy = self.bug_x - self.x, self.bug_y - self.y
        d = math.hypot(dx, dy) + 1e-6
        return dx / d, dy / d, d

    def vib_dir(self):
        """哪边在震 → 身体坐标系里的方向"""
        if not self.vibrating:
            return None
        vx = vy = 0.0
        for i in range(8):
            if self.leg_vib[i] > 0:
                a = BASE_RAD[i]
                vx += math.cos(a)
                vy += math.sin(a)
        n = math.hypot(vx, vy)
        if n < 1e-6:
            return None
        return vx / n, vy / n


def _pt_seg(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    L2 = abx * abx + aby * aby
    if L2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / L2
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + abx * t), py - (ay + aby * t))
