# -*- coding: utf-8 -*-
"""纯 NumPy 版脉冲网络推理（给没装 PyTorch 的树莓派用）

接口和 policy_intent.IntentPolicy 保持一致，够 view_pet.py 用。
只做前向推理 + 校准 + 饱腹/威胁闸门 + 简单记忆辅助；
在线可塑（STDP/RL/世界模型/睡眠）在这一版里关闭。
"""
import math
import os

import numpy as np
import io_pet as io

NOISE = 0.03
WALK_LO, WALK_SPAN = 0.05, 0.55
TURN_GAIN = 2.5
SCOOP_LO, SCOOP_SPAN = 0.35, 0.35
WALK_DEAD = 0.10
TURN_DEAD = 0.05
SCOOP_DEAD = 0.12
MEM_HUNGRY = 0.55
MEM_WALK = 0.35
MEM_TURN = 1.2
SMOOTH = 0.7


class IntentPolicy:
    def __init__(self, path="checkpoints/pet_intent.pth", smooth=SMOOTH,
                 plastic=False, save_path=None):
        if path.endswith(".pth"):
            npz_path = path[:-4] + ".npz"
        else:
            npz_path = path
        if not os.path.exists(npz_path):
            alt = path.replace(".pth", "_numpy.npz")
            if os.path.exists(alt):
                npz_path = alt
        d = np.load(npz_path)
        self.W = []
        self.b = []
        self.beta = []
        self.thr = []
        i = 0
        while ("W%d" % i) in d.files:
            self.W.append(d["W%d" % i].astype("float32"))
            self.b.append(d["b%d" % i].astype("float32"))
            self.beta.append(float(d["beta%d" % i]))
            self.thr.append(float(d["thr%d" % i]))
            i += 1
        self.WH = d["WH"].astype("float32")
        self.bH = d["bH"].astype("float32")
        self.mu = d["mu"].astype("float32")
        self.sd = d["std"].astype("float32")
        self.adapt_k = float(d["adapt_k"]) if "adapt_k" in d.files else 1.2
        self.adapt_decay = float(d["adapt_decay"]) if "adapt_decay" in d.files else 0.96
        self.sm_alpha = float(d["sm_alpha"]) if "sm_alpha" in d.files else 0.6
        self.n_layers = len(self.W)
        self.n_out = int(self.WH.shape[0])
        self.smooth = smooth
        self.noise = NOISE
        self.plastic = False          # NumPy 兜底版不支持在线学习
        self.save_path = save_path
        self.base_path = path
        self.last = np.zeros(self.n_out, dtype="float32")
        self.raw = self.last.copy()
        self.spikes = [np.zeros(w.shape[0], dtype="uint8") for w in self.W]
        self.mems = [np.zeros(w.shape[0], dtype="float32") for w in self.W]
        self.rates = [0.0] * self.n_layers
        # 面板需要的占位属性
        self.homeo_gains = []
        self.head_updates = 0
        self.tf_updates = 0
        self.rl_updates = 0
        self.sleep_replays = 0
        self.curiosity = 0.0
        self.world_loss = 0.0
        self.world_updates = 0
        self.memory_frac = 0.0
        self.memory_assist = False
        self.escape_events = 0
        self.reward_sum = 0.0
        self.reset()
        print("  NumPy 版脉冲网络已载入：%s" % npz_path)

    def reset(self):
        self.mem = [np.zeros(w.shape[0], dtype="float32") for w in self.W]
        self.a = [np.zeros(w.shape[0], dtype="float32") for w in self.W]
        self.prev_spk = [np.zeros(w.shape[0], dtype="float32") for w in self.W]
        self.sm = np.zeros(self.n_out, dtype="float32")
        self._head_sm = None
        self._first_head = True
        self.last = self.sm
        self.spikes = [np.zeros(w.shape[0], dtype="uint8") for w in self.W]
        self.mems = [np.zeros(w.shape[0], dtype="float32") for w in self.W]
        self.rates = [0.0] * self.n_layers

    def save(self):
        pass

    def __call__(self, world, obs, mental):
        _o = np.asarray(obs, dtype="float32").copy()
        _o[21:37] = 0.0
        x = ((_o - self.mu) / self.sd).astype("float32")
        s = x
        sp_list = []
        mem_list = []
        rates = []
        for i in range(self.n_layers):
            cur = self.W[i] @ s + self.b[i]
            if self.noise > 0.0:
                cur = cur + np.random.randn(cur.shape[0]).astype("float32") * self.noise
            cur = cur - self.adapt_k * self.a[i]
            # snntorch 的 Leaky(reset_delay=True)：上一帧的脉冲在本帧才做减法复位
            m = self.beta[i] * self.mem[i] + cur - self.thr[i] * self.prev_spk[i]
            spk = (m >= self.thr[i]).astype("float32")
            self.prev_spk[i] = spk
            self.mem[i] = m
            self.a[i] = self.adapt_decay * self.a[i] + (1.0 - self.adapt_decay) * spk
            s = spk
            sp_list.append(spk.astype("uint8"))
            mem_list.append(m.copy())
            rates.append(float(spk.mean()))
        # 突触后低通（和训练一致：第一帧就是 s，之后 0.6*prev + 0.4*s）
        if self._first_head:
            head_sm = s.copy()
            self._first_head = False
        else:
            head_sm = self.sm_alpha * self._head_sm + (1.0 - self.sm_alpha) * s
        self._head_sm = head_sm
        raw = np.tanh(self.WH @ head_sm + self.bH).astype("float32")
        self.raw = raw.copy()
        self.spikes = sp_list
        self.mems = mem_list
        self.rates = rates

        out = raw.copy()
        out[0] = float(np.clip((out[0] - WALK_LO) / WALK_SPAN, 0.0, 1.0))
        out[1] = float(np.clip(out[1] * TURN_GAIN, -1.0, 1.0))
        out[2] = float(np.clip((out[2] - 0.16) / 0.22, 0.0, 1.0))
        if self.n_out >= 4:
            out[3] = float(np.clip((out[3] - SCOOP_LO) / SCOOP_SPAN, 0.0, 1.0))

        # 饱腹闸门：吃饱不动；但被手按/身体碰/疼 → 跳过闸门继续逃
        try:
            nut = float(mental.get("nutrition", 0.0)) if mental is not None else 0.0
            pain = float(mental.get("pain", 0.0)) if mental is not None else 0.0
        except Exception:
            nut, pain = 0.0, 0.0
        hand = float(getattr(world, "hand_on_body", 0.0))
        body = float(getattr(world, "body_touch", 0.0))
        full = nut >= io.FULL_TH
        threat = (hand > 0.5) or (body > 0.5) or (pain > 0.30)
        if full and not threat:
            out[:] = 0.0
        elif full and threat:
            # 吃饱被威胁：允许逃跑/转向，但不用摄食输出
            out[2] = 0.0
            if self.n_out >= 4:
                out[3] = 0.0

        # 记忆辅助（如果世界有空间记忆）
        self.memory_assist = False
        try:
            if mental is not None and nut <= MEM_HUNGRY and getattr(world, "bug_alive", 0) <= 0 \
                    and not getattr(world, "touching", False):
                sp = getattr(world, "spatial", None)
                if sp is not None:
                    self.memory_frac = float(sp.explored_frac())
                    tx, ty = sp.target()
                    dx, dy = tx - world.x, ty - world.y
                    d = math.hypot(dx, dy)
                    if d >= 30.0:
                        ang = math.atan2(dy, dx) - world.head
                        ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
                        out[0] = max(float(out[0]), MEM_WALK)
                        out[1] = float(np.clip(out[1] + ang * MEM_TURN, -1.0, 1.0))
                        self.memory_assist = True
        except Exception:
            pass

        self.sm = (1.0 - self.smooth) * self.sm + self.smooth * out
        if self.sm[0] < WALK_DEAD:
            self.sm[0] = 0.0
        if abs(self.sm[1]) < TURN_DEAD:
            self.sm[1] = 0.0
        if self.sm[2] < 0.12:
            self.sm[2] = 0.0
        self.last = self.sm
        return self.sm
