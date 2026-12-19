# -*- coding: utf-8 -*-
"""4 维意图策略：走 / 转 / 咬 / 扒拉，腿的动作由反射层振荡器负责

在线可塑（全部在推理时发生，默认关闭，View 里启用）：
  1. 三因子 STDP：脉冲前后资格迹 + 奖励（吃 +1 / 被按 -1）调制隐藏层
  2. 世界模型 + 好奇心：预测下一帧感觉，预测误差大 → 好奇心高 → 探索噪声大
  3. 睡眠回放：困的时候回放最近的经验，巩固世界模型和输出层
  4. 空间记忆：记住看见/吃过猎物的位置，饿了且眼前没虫时朝记忆方向找
  5. 策略梯度（REINFORCE + 基线）：输出层按奖励调制，探索噪声采样
  6. 稳态可塑：每层放电率偏高/偏低时自动调输入增益（神经元的“兴奋性”）
"""
import math
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_pet_seq import PetSNNSeq
import io_pet as io


NOISE = 0.03     # 推理时给膜电位加噪声：同样情形不会每次都一模一样
WALK_LO, WALK_SPAN = 0.05, 0.55
TURN_GAIN = 2.5
SCOOP_LO, SCOOP_SPAN = 0.35, 0.35
WALK_DEAD = 0.10
TURN_DEAD = 0.05

# ---------- 1. 三因子 STDP（奖励调制资格迹） ----------
TF_LR = 5.0e-4          # 奖励调制后隐藏层权重更新率
TF_DECAY = 0.92         # 资格迹/前后迹衰减
TF_APLUS = 1.0          # 前→后 加固
TF_AMINUS = 0.5         # 后→前 削弱
TF_MAX = 0.02           # 权重最多偏离预训练值多少
TF_PULL = 2.0e-5        # 每帧往预训练权重回拉
TF_ELIG_MAX = 2.0       # 资格迹上限（防止数值爆炸）
TF_AFTER_REWARD = 0.5   # 奖励后用掉的资格迹衰减

# ---------- 2. 世界模型 + 好奇心 ----------
WORLD_LR = 0.05
CURIO_BONUS = 0.03      # 好奇心奖励权重
SURPRISE_EMA = 0.01     # 预测误差跑动平均的更新率

# ---------- 3. 睡眠回放 ----------
SLEEP_TH = 0.75
SLEEP_BATCH = 8
SLEEP_LR = 5.0e-4
SLEEP_EVERY = 2

# ---------- 4. 空间记忆搜索 ----------
MEM_HUNGRY = 0.55
MEM_WALK = 0.35
MEM_TURN = 1.2

# ---------- 5. 策略梯度（REINFORCE + 基线） ----------
HEAD_LR = 1.0e-2        # 最后一层策略梯度学习率
HEAD_MAX = 0.08         # head 权重最大漂移
HEAD_PULL = 2.0e-4      # head 往预训练值回拉
RL_SIGMA = 0.035        # 输出探索噪声标准差
REWARD_EMA = 0.15       # 奖励基线跑动平均

# ---------- 6. 稳态可塑 ----------
HOMEO_TARGETS = (0.20, 0.15, 0.08)   # L1/L2/L3 目标平均放电率
HOMEO_LR = 2.0e-3

SAVE_EVERY = 300        # 每 300 帧保存一次（10 秒@30fps）


class WorldModel(nn.Module):
    """预测世界模型：输入 (上一帧归一化感觉 + 上一帧动作)，输出预测的下一帧感觉。"""

    def __init__(self, n_in, n_act, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(n_in + n_act, hidden)
        self.fc2 = nn.Linear(hidden, n_in)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


class IntentPolicy:
    def __init__(self, path="checkpoints/pet_intent.pth", smooth=0.7,
                 plastic=False, save_path="checkpoints/pet_intent_online.pth"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        n_out = int(ck["state"]["head.weight"].shape[0])
        self.net = PetSNNSeq(io.N_IN, ck["hidden"], n_out)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        try:
            self.net.noise = NOISE
        except Exception:
            pass
        self.mu = ck["mu"].astype("float32").reshape(-1)
        self.sd = ck["std"].astype("float32").reshape(-1)
        self.mem = [None] * (len(self.net.fcs) + 1)
        self.smooth = smooth
        self.n_out = n_out
        self.sm = np.zeros(n_out, dtype="float32")
        self.last = self.sm
        self.plastic = bool(plastic)
        self.base_path = path
        self.save_path = save_path
        self._step_count = 0
        self._dirty = False
        self.head_updates = 0
        self.stdp_updates = 0
        self.tf_updates = 0
        self.rl_updates = 0
        self.reward_sum = 0.0
        self.pos_events = 0
        self.neg_events = 0
        self._prev_bites = 0
        self._prev_hand = 0.0
        self._press_start_pos = None
        self._press_escaped = False
        self.escape_events = 0
        self._last_elig_w = None
        self._last_elig_b = None

        # ---- 预训练基线（锚定用）----
        self._base_fc = {k: self.net.fcs[k].weight.data.clone()
                         for k in range(len(self.net.fcs))}
        self._base_head_w = self.net.head.weight.data.clone()
        self._base_head_b = self.net.head.bias.data.clone()

        # ---- 三因子 STDP 迹 ----
        self._pre_traces = {}
        self._post_traces = {}
        self._elig = {}
        for k, fc in enumerate(self.net.fcs):
            self._pre_traces[k] = torch.zeros(fc.in_features)
            self._post_traces[k] = torch.zeros(fc.out_features)
            self._elig[k] = torch.zeros_like(fc.weight.data)

        # ---- 2. 世界模型 / 好奇心 ----
        self.world_model = WorldModel(io.N_IN, n_out)
        self.world_opt = torch.optim.SGD(self.world_model.parameters(), lr=WORLD_LR)
        self._prev_x = None         # 上一帧归一化观察
        self._prev_action = None    # 上一帧实际执行的动作
        self.surprise = 0.0
        self.surprise_baseline = 0.1
        self.curiosity = 0.0
        self.world_loss = 0.0
        self.world_updates = 0

        # ---- 3. 睡眠回放 ----
        self.replay = deque(maxlen=2000)       # (head_in, raw_output)
        self.transitions = deque(maxlen=2000)  # (prev_x, act, cur_x)
        self.sleep_replays = 0
        self.sleep_frames = 0

        # ---- 4. 空间记忆 ----
        self.memory_assist = False
        self.memory_frac = 0.0

        # ---- 5. 策略梯度 ----
        self.reward_baseline = 0.0
        self.last_sigma = 0.0
        self.last_eps = np.zeros(n_out, dtype="float32")

        # ---- 6. 稳态可塑 ----
        if self.plastic:
            try:
                self.net.enable_homeostasis(list(HOMEO_TARGETS), lr=HOMEO_LR)
            except Exception:
                pass
        if self.plastic:
            self._load_online()

    def reset(self):
        self.mem = [None] * (len(self.net.fcs) + 1)
        self.sm = np.zeros(self.n_out, dtype="float32")
        self._prev_bites = 0
        self._prev_hand = 0.0
        self._press_start_pos = None
        self._press_escaped = False
        self._last_elig_w = None
        self._last_elig_b = None
        self._prev_x = None
        self._prev_action = None
        self.replay.clear()
        self.transitions.clear()
        for k in self._pre_traces:
            self._pre_traces[k].zero_()
            self._post_traces[k].zero_()
            self._elig[k].zero_()

    # ---------------- 在线学习：读/存增量 ----------------
    def _load_online(self):
        if not self.plastic or not self.save_path or not os.path.exists(self.save_path):
            return
        try:
            d = torch.load(self.save_path, map_location="cpu", weights_only=False)
            if abs(float(d.get("base_mtime", -1)) - os.path.getmtime(self.base_path)) > 1e-3:
                print("  在线学习文件对应的基础模型已更新，忽略旧增量：%s" % self.save_path)
                return
            for k, key in ((0, "d_fc0"), (1, "d_fc1"), (2, "d_fc2")):
                if key in d and d[key].shape == self.net.fcs[k].weight.shape:
                    self.net.fcs[k].weight.data.add_(d[key])
            if "d_head_w" in d and d["d_head_w"].shape == self.net.head.weight.shape:
                self.net.head.weight.data.add_(d["d_head_w"])
            if "d_head_b" in d and d["d_head_b"].shape == self.net.head.bias.shape:
                self.net.head.bias.data.add_(d["d_head_b"])
            if "world_state" in d:
                try:
                    self.world_model.load_state_dict(d["world_state"])
                except Exception:
                    pass
            if "homeo_gain" in d and getattr(self.net, "homeo_gain", None) is not None:
                g = d["homeo_gain"]
                if len(g) == len(self.net.homeo_gain):
                    self.net.homeo_gain = [float(x) for x in g]
            self._step_count = int(d.get("steps", 0))
            self.head_updates = int(d.get("head_updates", 0))
            self.stdp_updates = int(d.get("stdp_updates", 0))
            self.tf_updates = int(d.get("tf_updates", 0))
            self.rl_updates = int(d.get("rl_updates", 0))
            self.reward_sum = float(d.get("reward_sum", 0.0))
            self.reward_baseline = float(d.get("reward_baseline", 0.0))
            self.surprise_baseline = float(d.get("surprise_baseline", 0.1))
            self.world_updates = int(d.get("world_updates", 0))
            self.sleep_replays = int(d.get("sleep_replays", 0))
            print("  在线学习增量已载入：%s（%d 奖励调制，%d 三因子STDP，%d RL）"
                  % (self.save_path, self.head_updates, self.tf_updates, self.rl_updates))
        except Exception as ex:
            print("  在线学习文件载入失败（忽略）：%s" % ex)

    def _save_online(self):
        if not self.plastic or not self.save_path:
            return
        try:
            os.makedirs(os.path.dirname(self.save_path) or ".", exist_ok=True)
            d = {
                "base_mtime": os.path.getmtime(self.base_path),
                "d_fc0": (self.net.fcs[0].weight.data - self._base_fc[0]).cpu().clone(),
                "d_fc1": (self.net.fcs[1].weight.data - self._base_fc[1]).cpu().clone(),
                "d_fc2": (self.net.fcs[2].weight.data - self._base_fc[2]).cpu().clone(),
                "d_head_w": (self.net.head.weight.data - self._base_head_w).cpu().clone(),
                "d_head_b": (self.net.head.bias.data - self._base_head_b).cpu().clone(),
                "world_state": self.world_model.state_dict(),
                "homeo_gain": list(getattr(self.net, "homeo_gain", []) or []),
                "steps": self._step_count,
                "head_updates": self.head_updates,
                "stdp_updates": self.stdp_updates,
                "tf_updates": self.tf_updates,
                "rl_updates": self.rl_updates,
                "reward_sum": self.reward_sum,
                "reward_baseline": self.reward_baseline,
                "surprise_baseline": self.surprise_baseline,
                "world_updates": self.world_updates,
                "sleep_replays": self.sleep_replays,
            }
            tmp = self.save_path + ".tmp"
            torch.save(d, tmp)
            os.replace(tmp, self.save_path)
            self._dirty = False
        except Exception as ex:
            print("  在线学习保存失败：%s" % ex)

    def save(self):
        if self._dirty:
            self._save_online()

    # ---------------- 1. 三因子 STDP ----------------
    def _update_eligibility(self, xt):
        """每帧累积资格迹：外层积（前后协同）- 反时序削弱；不马上改权重。"""
        if not self.plastic or len(getattr(self, "spikes", [])) < 3:
            return
        try:
            sp = [torch.from_numpy(np.asarray(x).reshape(-1).astype("float32"))
                  for x in self.spikes]
            pre0 = torch.clamp(torch.from_numpy(np.asarray(xt, dtype="float32").reshape(-1)), min=0.0)
            for k in range(len(self.net.fcs)):
                pre = pre0 if k == 0 else sp[k - 1]
                post = sp[k]
                if pre.numel() != self._pre_traces[k].numel() or post.numel() != self._post_traces[k].numel():
                    continue
                tp = self._pre_traces[k]
                tq = self._post_traces[k]
                tp.mul_(TF_DECAY)
                tq.mul_(TF_DECAY)
                tp.add_(pre)
                dw = TF_APLUS * torch.outer(post, tp) - TF_AMINUS * torch.outer(tq, pre)
                self._elig[k].mul_(TF_DECAY).add_(dw)
                self._elig[k].clamp_(-TF_ELIG_MAX, TF_ELIG_MAX)
                tq.add_(post)
            self.stdp_updates += 1
            self._dirty = True
        except Exception:
            pass

    def _apply_three_factor(self, r):
        """奖励事件到来时，用累积的资格迹调整隐藏层权重（三因子 STDP）。"""
        if not self.plastic or r == 0.0:
            return
        for k in range(len(self.net.fcs)):
            w = self.net.fcs[k].weight
            base = self._base_fc[k]
            delta = self._elig[k].clone()
            w.data.add_(delta, alpha=TF_LR * float(r))
            # 奖励用掉一部分资格迹
            self._elig[k].mul_(TF_AFTER_REWARD)
            self._pull_clamp_fc(k)
        self.tf_updates += 1
        self._dirty = True

    def _pull_clamp_fc(self, k):
        w = self.net.fcs[k].weight
        base = self._base_fc[k]
        w.data.add_(base - w.data, alpha=TF_PULL)
        w.data.copy_(torch.maximum(torch.minimum(w.data, base + TF_MAX), base - TF_MAX))

    def _pull_clamp_head(self):
        w = self.net.head.weight
        b = self.net.head.bias
        w.data.add_(self._base_head_w - w.data, alpha=HEAD_PULL)
        b.data.add_(self._base_head_b - b.data, alpha=HEAD_PULL)
        w.data.copy_(torch.maximum(torch.minimum(w.data, self._base_head_w + HEAD_MAX),
                                   self._base_head_w - HEAD_MAX))
        b.data.copy_(torch.maximum(torch.minimum(b.data, self._base_head_b + HEAD_MAX),
                                   self._base_head_b - HEAD_MAX))

    # ---------------- 5. 奖励事件 + 策略梯度 ----------------
    def _consume_reward(self, world, mental):
        if not self.plastic:
            return
        r = 0.0
        bites = int(getattr(world, "bites", 0))
        if bites > self._prev_bites:
            r += 1.0 * (bites - self._prev_bites)
            self.pos_events += 1
        self._prev_bites = bites
        hand = float(getattr(world, "hand_on_body", 0.0))
        if hand > 0.5 and self._prev_hand <= 0.5:
            self._press_start_pos = (float(getattr(world, "x", 0.0)),
                                     float(getattr(world, "y", 0.0)))
            self._press_escaped = False
        # 被按住时不是“惩罚”，而是：只要挣开了（离按下位置超过 25px）就给奖励
        if hand > 0.5 and self._press_start_pos is not None and not self._press_escaped:
            dx = float(getattr(world, "x", 0.0)) - self._press_start_pos[0]
            dy = float(getattr(world, "y", 0.0)) - self._press_start_pos[1]
            if math.hypot(dx, dy) > 25.0:
                r += 1.0
                self._press_escaped = True
                self.escape_events += 1
        if hand <= 0.5:
            self._press_start_pos = None
            self._press_escaped = False
        self._prev_hand = hand
        if r != 0.0:
            # 基线：让奖励变成有正有负的优势（优势 = 奖励 - 基线）
            adv = r - self.reward_baseline
            self.reward_baseline += REWARD_EMA * (r - self.reward_baseline)
            # 好奇心奖励：预测误差大的动作也会被轻微鼓励（内在动机）
            intrinsic = CURIO_BONUS * float(self.curiosity)
            eff = adv + intrinsic
            if self._last_elig_w is not None:
                self.net.head.weight.data.add_(self._last_elig_w, alpha=HEAD_LR * eff)
                self.net.head.bias.data.add_(self._last_elig_b, alpha=HEAD_LR * eff)
                self.rl_updates += 1
            # 隐藏层同步做三因子 STDP（用真实奖励 + 小的内在奖励）
            self._apply_three_factor(r + intrinsic)
            self.reward_sum += r
            self.head_updates += 1
            self._dirty = True
            self._save_online()

    # ---------------- 3. 睡眠回放 ----------------
    def _sleep_replay(self):
        if len(self.replay) < SLEEP_BATCH:
            return
        try:
            idx = np.random.randint(0, len(self.replay), size=SLEEP_BATCH)
            sms, tgts = [], []
            for i in idx:
                s, t = self.replay[int(i)]
                sms.append(s)
                tgts.append(t)
            sm_t = torch.from_numpy(np.stack(sms).astype("float32"))
            tg_t = torch.from_numpy(np.stack(tgts).astype("float32"))
            pred = torch.tanh(F.linear(sm_t, self.net.head.weight, self.net.head.bias))
            # 输出层巩固：把近期执行过的动作再练一遍（MSE + tanh 导数）
            diff = (pred - tg_t) * (1.0 - pred * pred)
            gw = diff.t().matmul(sm_t) / float(SLEEP_BATCH)
            gb = diff.mean(dim=0)
            self.net.head.weight.data.add_(gw, alpha=-SLEEP_LR)
            self.net.head.bias.data.add_(gb, alpha=-SLEEP_LR)
            # 世界模型：回放过去的转移再练一遍
            if len(self.transitions) >= SLEEP_BATCH:
                t_idx = np.random.randint(0, len(self.transitions), size=min(32, len(self.transitions)))
                xs, ys = [], []
                for i in t_idx:
                    px, pa, cx = self.transitions[int(i)]
                    xs.append(np.concatenate([px, pa]))
                    ys.append(cx)
                inp = torch.from_numpy(np.stack(xs).astype("float32"))
                tgt = torch.from_numpy(np.stack(ys).astype("float32"))
                self.world_model.train()
                pred2 = self.world_model(inp)
                loss = F.mse_loss(pred2, tgt)
                self.world_opt.zero_grad()
                loss.backward()
                self.world_opt.step()
                self.world_loss = float(loss.detach())
            self.sleep_replays += 1
            self._dirty = True
        except Exception:
            pass

    # ---------------- 2. 世界模型训练/好奇心 ----------------
    def _update_world_model(self, world, mental, x):
        if not self.plastic or self._prev_x is None or self._prev_action is None:
            return
        try:
            inp = torch.from_numpy(np.concatenate([self._prev_x, self._prev_action]).astype("float32")).unsqueeze(0)
            tgt = torch.from_numpy(x.astype("float32")).unsqueeze(0)
            self.world_model.train()
            pred = self.world_model(inp)
            loss = F.mse_loss(pred, tgt)
            mse = float(loss.detach())
            self.surprise = mse
            self.surprise_baseline += SURPRISE_EMA * (mse - self.surprise_baseline)
            self.curiosity = float(np.clip(
                (mse - self.surprise_baseline) / (self.surprise_baseline + 1e-4), 0.0, 1.0))
            self.world_opt.zero_grad()
            loss.backward()
            self.world_opt.step()
            self.world_loss = mse
            self.world_updates += 1
            self.transitions.append((self._prev_x.copy(), self._prev_action.copy(), x.copy()))
        except Exception:
            pass

    # ---------------- 4. 空间记忆辅助 ----------------
    def _memory_assist(self, world, mental, out):
        self.memory_assist = False
        if not self.plastic or mental is None:
            return
        if float(mental.get("nutrition", 1.0)) > MEM_HUNGRY:
            return
        if float(mental.get("sleep_pressure", 0.0)) >= SLEEP_TH:
            return
        if getattr(world, "bug_alive", 0) > 0:
            return
        if getattr(world, "touching", False):
            return
        sp = getattr(world, "spatial", None)
        if sp is None:
            return
        try:
            self.memory_frac = float(sp.explored_frac())
            tgt = sp.target()
            if tgt is None:
                return
            tx, ty = tgt
            dx, dy = tx - world.x, ty - world.y
            d = math.hypot(dx, dy)
            if d < 30.0:
                return
            ang = math.atan2(dy, dx) - world.head
            ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
            out[0] = max(float(out[0]), MEM_WALK)
            out[1] = float(np.clip(out[1] + ang * MEM_TURN, -1.0, 1.0))
            self.memory_assist = True
        except Exception:
            pass

    # ---------------- 每帧前向 ----------------
    def __call__(self, world, obs, mental):
        if self.plastic:
            self._consume_reward(world, mental)
        _o = np.asarray(obs, dtype="float32").copy()
        _o[21:37] = 0.0      # 与训练一致：只屏蔽腿自身的角度/抬起
        x = ((_o - self.mu) / self.sd).astype("float32")

        # 2) 世界模型预测/好奇心
        if self.plastic:
            self._update_world_model(world, mental, x)

        xt = torch.from_numpy(x).unsqueeze(0)
        with torch.no_grad():
            y, self.mem = self.net.step(xt, self.mem)
        self.rates = list(getattr(self.net, "last_rates", []))
        self.spikes = list(getattr(self.net, "last_spikes", []))
        self.mems = list(getattr(self.net, "last_mems", []))
        raw_mean = y.detach().numpy().reshape(-1)[:self.n_out].astype("float32").copy()
        self.raw = raw_mean.copy()

        # 5) 策略梯度：探索噪声采样
        active_now = bool(getattr(world, "vibrating", False)
                          or getattr(world, "touching", False)
                          or getattr(world, "bug_alive", 0) > 0
                          or getattr(world, "hand_on_body", 0.0) > 0
                          or bool(np.any(np.asarray(getattr(world, "wall_sense", [])) > 0.05)))
        if self.plastic:
            sigma = RL_SIGMA * (1.0 + 0.5 * self.curiosity) if active_now else 0.0
            eps = (np.random.randn(self.n_out).astype("float32") * sigma)
            out = np.clip(raw_mean + eps, -1.0, 1.0)
            self.last_sigma = float(sigma)
            self.last_eps = eps.copy()
        else:
            sigma = 0.0
            eps = np.zeros(self.n_out, dtype="float32")
            out = raw_mean.copy()

        # 回归输出会往均值缩，这里做一次「去均值 + 拉满」的校准
        out[0] = float(np.clip((out[0] - WALK_LO) / WALK_SPAN, 0.0, 1.0))    # 走
        out[1] = float(np.clip(out[1] * TURN_GAIN, -1.0, 1.0))             # 转
        out[2] = float(np.clip((out[2] - 0.16) / 0.22, 0.0, 1.0))         # 咬
        if self.n_out >= 4:
            out[3] = float(np.clip((out[3] - SCOOP_LO) / SCOOP_SPAN, 0.0, 1.0))  # 扒拉

        # 饱腹抑制：营养达到满食阈值后，胃壁牵张感受器直接压住摄食回路
        # 但被抓住/身体被碰/疼痛时是威胁反应，不能被饱腹压住——否则吃饱后按它也不动
        full = bool(mental is not None and mental.get("nutrition", 0.0) >= io.FULL_TH)
        threat = bool(
            getattr(world, "hand_on_body", 0.0) > 0.5
            or getattr(world, "body_touch", 0.0) > 0.5
            or (mental is not None and mental.get("pain", 0.0) > 0.30)
        )
        if full and not threat:
            out[:] = 0.0

        # 4) 空间记忆：饿了、没虫时朝记忆中的位置找
        self._memory_assist(world, mental, out)

        # 头部输入（最后一层的突触后低通）——用于资格迹/回放
        head_in = getattr(self.net, "last_head_in", None)
        if head_in is None:
            try:
                head_in = self.mem[len(self.net.fcs)].reshape(-1)
            except Exception:
                head_in = None
        if head_in is not None:
            if torch.is_tensor(head_in):
                head_np = head_in.detach().cpu().numpy().reshape(-1)
            else:
                head_np = np.asarray(head_in, dtype="float32").reshape(-1)
            sm_t = torch.from_numpy(head_np.astype("float32"))
            if sm_t.numel() == self.net.head.in_features:
                if self.plastic:
                    # 策略梯度资格迹：
                    # d log π(a|s) / d head = (eps/σ) * (1 - tanh²) ⊗ head_in
                    dtanh = (1.0 - raw_mean * raw_mean).astype("float32")
                    pg_vec = (eps / max(sigma, 1e-6) * dtanh).astype("float32")
                    self._last_elig_w = torch.outer(torch.from_numpy(pg_vec), sm_t).cpu().clone()
                    self._last_elig_b = torch.from_numpy(pg_vec).cpu().clone()
                    # 回放缓冲：记录 (头部输入, 平均意图)
                    self.replay.append((head_np.astype("float32").copy(), raw_mean.copy()))
                else:
                    self._last_elig_w = None
                    self._last_elig_b = None

        if self.plastic:
            # 隐藏层三因子资格迹（只在有刺激/有行动时累积；安静待机不塑形）
            active = bool(getattr(world, "vibrating", False)
                          or getattr(world, "touching", False)
                          or getattr(world, "bug_alive", 0) > 0
                          or getattr(world, "hand_on_body", 0.0) > 0)
            if active:
                self._update_eligibility(xt)
            # 权重稳态回拉 + 夹紧（不会无限漂移）
            for k in range(len(self.net.fcs)):
                self._pull_clamp_fc(k)
            self._pull_clamp_head()
            self._step_count += 1

            # 3) 睡眠回放：困的时候回放最近经验巩固
            try:
                sp_val = float(mental.get("sleep_pressure", 0.0)) if mental is not None else 0.0
            except Exception:
                sp_val = 0.0
            if sp_val >= SLEEP_TH:
                self.sleep_frames += 1
                if self.sleep_frames % SLEEP_EVERY == 0:
                    self._sleep_replay()

            if self._step_count % SAVE_EVERY == 0:
                self._save_online()

        self.sm = (1.0 - self.smooth) * self.sm + self.smooth * out
        # 神经元要攒够驱动力才动作：太小就当作 0，清掉回归带来的慢漂移
        if self.sm[0] < WALK_DEAD:
            self.sm[0] = 0.0
        if abs(self.sm[1]) < TURN_DEAD:
            self.sm[1] = 0.0
        if self.sm[2] < 0.12:
            self.sm[2] = 0.0
        self.last = self.sm

        # 记录本帧状态供下一帧世界模型预测
        if self.plastic:
            self._prev_x = x.copy()
            self._prev_action = self.sm.copy()

        # 面板用的稳态/记忆状态
        try:
            self.homeo_gains = list(getattr(self.net, "homeo_gain", []) or [])
            sp = getattr(world, "spatial", None)
            if sp is not None:
                self.memory_frac = float(sp.explored_frac())
        except Exception:
            self.homeo_gains = []
        return self.sm
