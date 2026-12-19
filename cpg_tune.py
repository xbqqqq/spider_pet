# -*- coding: utf-8 -*-
"""扫适应时间常数，找 0.8 Hz 的振荡"""
import numpy as np
from cpg_pet import HalfCenterCPG

dt = 1 / 30.0


def measure(tau_a, k_adapt=1.30, k_inh=1.35, secs=20):
    c = HalfCenterCPG(seed=0, tau_a=tau_a, k_adapt=k_adapt, k_inh=k_inh)
    ra, rb = [], []
    for k in range(int(secs / dt)):
        r, _ = c.step(1.0, dt)
        ra.append(r[0])
        rb.append(r[1])
    ra, rb = np.array(ra), np.array(rb)
    tail = slice(int(4 / dt), None)
    on = ra[tail] > 0.25
    edges = np.where(np.diff(on.astype(int)) == 1)[0]
    period = np.diff(edges).mean() * dt if len(edges) >= 2 else 0.0
    both = ((ra[tail] > 0.15) & (rb[tail] > 0.15)).mean()
    return (1.0 / period if period > 0 else 0.0), both, ra[tail].mean(), rb[tail].mean()


print("  tau_a   k_adapt   步频Hz   同时活跃    A均值  B均值")
print("  " + "-" * 52)
best = None
for tau_a in (0.30, 0.22, 0.16, 0.12, 0.09, 0.07):
    for k_adapt in (1.3, 1.8, 2.4):
        f, both, ma, mb = measure(tau_a, k_adapt)
        flag = ""
        if 0.6 <= f <= 1.0 and both < 0.05:
            flag = "  <- 合适"
            if best is None or abs(f - 0.8) < abs(best[0] - 0.8):
                best = (f, tau_a, k_adapt)
        print("  %.2f    %.1f      %.2f     %5.1f%%    %.2f  %.2f%s"
              % (tau_a, k_adapt, f, both * 100, ma, mb, flag))

print()
if best:
    print("  最接近 0.8 Hz：tau_a=%.2f  k_adapt=%.1f  →  %.2f Hz"
          % (best[1], best[2], best[0]))
else:
    print("  !! 没有落在 0.6~1.0 Hz 的参数")
