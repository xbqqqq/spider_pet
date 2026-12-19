# -*- coding: utf-8 -*-
"""
反射层：脉冲半中心振荡器（Half-Center Oscillator）
============================================================
真实蜘蛛的步态节律来自胸部神经节的中间神经元，不是数学公式。
这里用 2 池 × 8 个漏积分点火（LIF）神经元复现：

    池 A ──抑制──→ 池 B
      ↑ 自兴奋+适应      ↑ 自兴奋+适应
      └───────────────┘

A 爆发 → 疲劳（适应电流）→ 被 B 压住 → B 爆发 → 疲劳 → A 再来
交替频率由“多快疲劳”决定，不需要外部时钟。

对外只用两个数：
    rate_A / rate_B      两池当前的发放率（0~1）
步态层据此决定哪组腿抬、抬多高。
"""
import numpy as np


class HalfCenterCPG:
    def __init__(self, n_per_pool=8, seed=0, dt=1 / 30.0,
                 tau_m=0.020, thr=1.0, v_reset=0.0,
                 k_self=1.00, k_inh=1.35, k_adapt=2.40, tau_a=0.16,
                 noise=0.05):
        self.rng = np.random.default_rng(seed)
        self.n = n_per_pool
        self.dt = dt
        self.tau_m, self.thr, self.v_reset = tau_m, thr, v_reset
        self.k_self, self.k_inh, self.k_adapt, self.tau_a = k_self, k_inh, k_adapt, tau_a
        self.noise = noise

        self.v = self.rng.random((2, self.n)) * 0.2
        self.adapt = np.zeros(2)
        self.rate = np.zeros(2)            # 平滑后的池发放率
        self.spike_rate = np.zeros(2)      # 本帧瞬时发放率

    def step(self, drive=0.0, dt=None):
        """drive>0 让振荡器起振；drive<=0 让它停下来"""
        dt = self.dt if dt is None else dt
        spk = np.zeros((2, self.n))

        for p in range(2):
            other = 1 - p
            inp = (drive
                   + self.k_self * self.rate[p]
                   - self.k_inh * self.rate[other]
                   - self.k_adapt * self.adapt[p]
                   + self.rng.normal(0.0, self.noise, self.n))
            self.v[p] += (dt / self.tau_m) * (inp - self.v[p])
            fired = self.v[p] > self.thr
            if fired.any():
                spk[p, fired] = 1.0
                self.v[p, fired] = self.v_reset

        self.spike_rate = spk.mean(axis=1)
        a = min(1.0, 6.0 * dt)
        self.rate = self.rate * (1 - a) + self.spike_rate * a
        self.adapt += dt * (self.rate - self.adapt) / self.tau_a
        return self.rate, self.spike_rate

    def reset(self):
        self.v[:] = self.rng.random((2, self.n)) * 0.2
        self.adapt[:] = 0.0
        self.rate[:] = 0.0
        self.spike_rate[:] = 0.0


def _self_test():
    cpg = HalfCenterCPG(seed=0)
    dt = 1 / 30.0
    ts, ra, rb = [], [], []
    for k in range(int(20 / dt)):
        drive = 1.0 if k > 30 else 0.15
        r, _ = cpg.step(drive, dt)
        ts.append(k * dt)
        ra.append(r[0])
        rb.append(r[1])

    ra = np.array(ra)
    rb = np.array(rb)
    tail = slice(int(3 / dt), None)
    print("  20 秒模拟")
    print("    A 池平均发放率 %.3f   峰值 %.3f" % (ra[tail].mean(), ra[tail].max()))
    print("    B 池平均发放率 %.3f   峰值 %.3f" % (rb[tail].mean(), rb[tail].max()))

    a_on = ra[tail] > 0.25
    edges = np.where(np.diff(a_on.astype(int)) == 1)[0]
    if len(edges) >= 2:
        period = np.diff(edges).mean() * dt
        print("    振荡周期 %.2f 秒   → 步频 %.2f Hz" % (period, 1.0 / period))
    else:
        print("    !! 没有检测到振荡")

    both = ((ra[tail] > 0.15) & (rb[tail] > 0.15)).mean()
    print("    两池同时活跃占比 %.1f%%  （越小越像交替四足）" % (both * 100))

    cpg2 = HalfCenterCPG(seed=1)
    for k in range(int(4 / dt)):
        cpg2.step(0.15, dt)
    print("    drive=0.15 时最大发放率 %.3f  （应接近 0，说明能停）"
          % max(cpg2.rate.max(), 0.0))


if __name__ == "__main__":
    _self_test()
