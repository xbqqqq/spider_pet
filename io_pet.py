# -*- coding: utf-8 -*-
"""
电子蜘蛛宠物 —— 输入/输出规格（51 维输入 / 17 维输出）
============================================================

输入 51 维
----------
  0..7    该腿感到震动        0/1      ← 只有小虫能引起
  8..15   该腿被小虫碰到      0/1
  16      身体被碰到          0/1
  17      接触来源            0=小虫  1=手      ★ 判断是虫还是手
  18..19  手在哪（身体坐标系） 单位向量
  20      手多远              0..1（全屏归一化）
  21..28  该腿当前角度        -1..1   本体感受
  29..36  该腿当前抬起        0..1    本体感受
  37      营养                0..1
  38      睡眠压力            0..1
  39      疼痛                0..1
  40      步态节律 sin
  41      步态节律 cos
  42      嘴里叼着猎物        0/1
  43..50  该腿附近墙壁距离     0=远 ~ 1=贴墙（8 维）

输出 17 维
----------
  0..7    8 条腿的角度        -1..1
  8..15   8 条腿的抬起        0..1
  16      咬合               0..1

设计原则
--------
* 手只能按在身体上才起作用 —— 按腿、按地面一律无效。
* 但手的位置**全屏都能被感知**（像眼睛看见），所以有 MOUSE_DIR / MOUSE_DIST。
* 震动只来自小虫；手只会造成"身体被碰"。
"""
import numpy as np

N_LEG = 8
# 吃饱线：营养高于这个值就拒绝捕食/张嘴（专家、物理口器反射、数据生成共用）
FULL_TH = 0.80

# ---------------- 输入 ----------------
LEG_VIB = slice(0, 8)
LEG_TOUCH = slice(8, 16)
BODY_TOUCH = 16
CONTACT_SRC = 17
MOUSE_DIR = slice(18, 20)
MOUSE_DIST = 20
LEG_ANGLE_SENSE = slice(21, 29)
LEG_LIFT_SENSE = slice(29, 37)
NUTRITION = 37
SLEEP_PRESSURE = 38
PAIN = 39
N_IN = 51

# 周围墙壁感知（8 条腿各自离屏幕边缘多近，0=远 1=贴墙）
WALL_SENSE = slice(43, 51)

# 步态节律时钟（反射层的 CPG 提供，网络拿它当输入）
RHYTHM_SIN = 40
RHYTHM_COS = 41
HOLDING    = 42     # 嘴里叼着东西（正在吃）

# ---------------- 输出 ----------------
LEG_ANGLE = slice(0, 8)
LEG_LIFT = slice(8, 16)
BITE = 16
N_OUT = 17

# 想看到的行为标签（只用于打分，不参与训练）
BEHAVIORS = [
    "IDLE",     # 待机
    "WALK",     # 走两步
    "GRAB",     # 扑向震动源
    "EAT",      # 进食
    "FLEE",     # 逃跑
    "STARTLE",  # 受惊缩起
    "SETTLE",   # 放松摊开
    "GROOM",    # 梳理
    "SLEEP",    # 睡觉
    "WAKE",     # 刚醒
]
BIDX = {b: i for i, b in enumerate(BEHAVIORS)}

INPUT_NAMES = (
    ["腿%d震动" % i for i in range(8)]
    + ["腿%d被碰" % i for i in range(8)]
    + ["身体被碰", "来源(0虫/1手)", "手方向x", "手方向y", "手距离"]
    + ["腿%d角度" % i for i in range(8)]
    + ["腿%d抬起" % i for i in range(8)]
    + ["营养", "睡眠压力", "疼痛", "节律sin", "节律cos", "叼着"]
    + ["腿%d墙壁" % i for i in range(8)]
)

OUTPUT_NAMES = (
    ["腿%d角度" % i for i in range(8)]
    + ["腿%d抬起" % i for i in range(8)]
    + ["咬合"]
)


def zero_action():
    return np.zeros(N_OUT, dtype="float32")


def leg_angle(a):
    return a[LEG_ANGLE]


def leg_lift(a):
    return a[LEG_LIFT]
