# -*- coding: utf-8 -*-
"""
把 17 维网络输出压成 3 维「意图」：走 / 转 / 咬。
腿的具体动作交给反射层的脉冲振荡器。
"""
import numpy as np

GA = (0, 2, 5, 7)
GB = (1, 3, 4, 6)


class Intent3:
    def __init__(self, ckpt):
        from test_closed_seq import SeqSNNPolicy
        self.net = SeqSNNPolicy(ckpt)
        self.last = np.zeros(3, dtype="float32")

    def __call__(self, world, obs, mental):
        a = np.asarray(self.net(world, obs, mental), dtype="float32")
        if a.shape[0] == 3:
            self.last = a
            return a
        ang = a[:8]
        walk = min(1.0, float(np.mean(np.abs(ang))) / 0.25)
        la = float(np.mean(ang[list(GA)]))
        rb = float(np.mean(ang[list(GB)]))
        turn = max(-1.0, min(1.0, (la - rb) * 2.0))
        bite = float(np.clip(a[16], 0.0, 1.0))
        self.last = np.array([walk, turn, bite], dtype="float32")
        return self.last


class ExpertIntent3:
    """专家按同样的口径压成 3 维，用来对照"""

    def __init__(self):
        self.last = np.zeros(3, dtype="float32")

    def __call__(self, world, obs, mental):
        pass
