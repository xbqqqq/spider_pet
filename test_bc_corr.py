# -*- coding: utf-8 -*-
"""BC 任务可学性探针：输入里的"当前角度"和输出里的"下一步角度"有多像？
如果几乎一样，网络只要照抄输入就能蒙混过关，学不到步态。"""
import numpy as np
import io_pet as io
import world_pet as W
import expert_pet as E

N = 5000
world = W.PetWorld(1000, 700, seed=7)
pol = E.ExpertPet()

obs_list, act_list = [], []
for k in range(N):
    a = pol.act(world, 1.0 / 30)
    obs_list.append(world.observe(pol.mental))
    act_list.append(np.asarray(a, dtype="float32"))
    world.step(a, 1.0 / 30)

OBS = np.array(obs_list)
ACT = np.array(act_list)
print("  采样 %d 步   输入 %s   输出 %s" % (N, OBS.shape, ACT.shape))
print()

# 当前角度 vs 下一步角度
cur = OBS[:, 21:29]      # 输入：该腿当前角度 LEG_ANGLE_SENSE
nxt = ACT[:, 0:8]        # 输出：该腿下一步角度

print("=== 角度：现在的角度(输入17..24) vs 下一步的角度(输出0..7) ===")
print("   腿   相关系数  差值均值  差值标准差   R²(线性可解释比例)")
for i in range(8):
    c = np.corrcoef(cur[:, i], nxt[:, i])[0, 1]
    d = nxt[:, i] - cur[:, i]
    r2 = c ** 2
    print("   %d     %+.3f    %+.3f     %.3f       %.3f"
          % (i, c, d.mean(), d.std(), r2))

print()
print("  整体：相关系数均值 %+.3f   R²均值 %.3f"
      % (np.mean([np.corrcoef(cur[:, i], nxt[:, i])[0, 1] for i in range(8)]),
         np.mean([np.corrcoef(cur[:, i], nxt[:, i])[0, 1] ** 2 for i in range(8)])))

# 抬起同理
curl = OBS[:, 29:37]
nxtl = ACT[:, 8:16]
print()
print("=== 抬起：现在(输入25..32) vs 下一步(输出8..15) ===")
print("   腿   相关系数  差值均值  差值标准差")
for i in range(8):
    c = np.corrcoef(curl[:, i], nxtl[:, i])[0, 1]
    d = nxtl[:, i] - curl[:, i]
    print("   %d     %+.3f    %+.3f     %.3f" % (i, c, d.mean(), d.std()))

# 输出本身的分布（网络会不会学成常数）
print()
print("=== 17 维输出各自的波动（标准差太小 = 网络学成常数也能过）===")
sd = ACT.std(axis=0)
names = ["角度%d" % i for i in range(8)] + ["抬起%d" % i for i in range(8)] + ["咬"]
for i in range(17):
    flag = "  <-- 几乎不动" if sd[i] < 0.02 else ""
    print("   %-6s 均值 %+.3f  标准差 %.3f%s" % (names[i], ACT[:, i].mean(), sd[i], flag))

print()
print("=== 只看「当前角度」这一个数，能预测下一步角度到多准 ===")
for i in range(8):
    x = cur[:, i]
    y = nxt[:, i]
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    mae = np.abs(pred - y).mean()
    print("   腿%d  拟合 y=%+.3f*x%+.3f   MAE %.4f  (输出标准差 %.3f)"
          % (i, coef[0], coef[1], mae, y.std()))
