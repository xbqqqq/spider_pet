# -*- coding: utf-8 -*-
"""生成 4 维意图数据集：专家在场景里跑，记录 (obs51, [walk, turn, bite, scoop])"""
import numpy as np
import math
import world_pet as W
import expert_pet as E
import io_pet as io

GA_IDX = [0, 2, 5, 7]
GB_IDX = [1, 3, 4, 6]
NO_WALK = ("REST", "GROOM", "HIDE", "SLEEP")   # EAT 靠近猎物时本来就在走，不能算「不走」


def main(n=20000, out="data/intent_20k.npz", seed=0):
    rng = np.random.default_rng(seed)
    w = W.PetWorld(1000, 700, seed=seed)
    # 训练时把饿的速度调快（120 秒饿空），这样数据里捕食样本才够多；
    # 实际运行时用默认的 900 秒，慢慢饿。
    e = E.ExpertPet(seed=seed, hunger_rate=120.0)
    dt = 1.0 / 30.0

    obss, acts = [], []
    hold_until = -1
    full_ep = False
    for k in range(n):
        if k % 420 == 0 and k > 0:
            w.reset()
            # 多数开局是饿的（0.25~0.60）；另外约四分之一直接给饱食（0.85~1.0），
            # 让专家示范「饱了 + 虫子就在眼前 → 不追、不吃」
            full_ep = rng.random() < 0.30
            if full_ep:
                e.mental["nutrition"] = float(rng.uniform(0.82, 1.0))
            else:
                e.mental["nutrition"] = float(rng.uniform(0.25, 0.60))
            # 四成开局直接放在靠墙的位置，给网络看「感到墙 → 自己转开」的示范
            # 饱食局只留一成靠墙，避免「贴墙走路」把「饱了不理虫」的信号淹掉
            if rng.random() < (0.10 if full_ep else 0.40):
                side = int(rng.integers(0, 4))
                if side == 0:
                    w.x = W.MARGIN + float(rng.uniform(-10, 30))
                    w.y = float(rng.uniform(W.MARGIN, w.h - W.MARGIN))
                elif side == 1:
                    w.x = w.w - W.MARGIN - float(rng.uniform(-10, 30))
                    w.y = float(rng.uniform(W.MARGIN, w.h - W.MARGIN))
                elif side == 2:
                    w.x = float(rng.uniform(W.MARGIN, w.w - W.MARGIN))
                    w.y = W.MARGIN + float(rng.uniform(-10, 30))
                else:
                    w.x = float(rng.uniform(W.MARGIN, w.w - W.MARGIN))
                    w.y = w.h - W.MARGIN - float(rng.uniform(-10, 30))
                w.head = float(rng.uniform(0.0, 6.283))
                w._feet_w = [None] * 8
                w._last_local = [w._foot_local(i) for i in range(8)]
                w.update_legs()
        if k % 260 == 130 and w.bug_alive <= 0:
            w.spawn_bug()
            if full_ep:
                # 饱食局：虫放在四周（重点覆盖正前方、正后方、侧面），
                # 让网络学会「不管虫在哪、饱了都不追」
                off = float(rng.choice([0.0, 0.0, -0.12, 0.12,
                                        math.pi, math.pi, math.pi - 0.12, math.pi + 0.12,
                                        1.3, -1.3]))
                a = w.head + off
                dist = float(rng.uniform(80.0, 140.0))
                w.bug_x = float(np.clip(w.x + math.cos(a) * dist, W.MARGIN, w.w - W.MARGIN))
                w.bug_y = float(np.clip(w.y + math.sin(a) * dist, W.MARGIN, w.h - W.MARGIN))
            elif rng.random() < 0.55:
                # 专门补「虫在正后方」的开局（含少量偏后侧），
                # 否则对称后腿震动的样本太少，网络学不会先转身
                off = float(rng.choice([0.0, 0.0, -0.12, 0.12, -0.25, 0.25]))
                a = w.head + math.pi + off
                dist = float(rng.uniform(110.0, 150.0))
                w.bug_x = float(np.clip(w.x + math.cos(a) * dist, W.MARGIN, w.w - W.MARGIN))
                w.bug_y = float(np.clip(w.y + math.sin(a) * dist, W.MARGIN, w.h - W.MARGIN))

        # 手：每 200 帧换个位置，偶尔按在身体上。
        # 不这么做的话，训练时手几乎总在同一个地方，网络会对这个输入产生一个
        # 巨大的赌注权重——真实运行中鼠标一动，它就发疯。
        if k % 200 == 0:
            if rng.random() < 0.20:
                hold_until = k + 70
            else:
                w.px = float(rng.uniform(40.0, 960.0))
                w.py = float(rng.uniform(40.0, 660.0))
                w.pressed = False
        if k < hold_until:
            # 手指钉在身体上：每帧跟着身体走，保证一直是"被按住"
            w.px, w.py = float(w.x), float(w.y)
            w.pressed = True

        obs = w.observe(e.mental)
        a = e.act(w, dt)
        beh = e.behavior

        ang = np.asarray(a[io.LEG_ANGLE], dtype="float32")
        lw = getattr(e, "last_walk", None)
        if lw is not None:
            walk = float(np.clip(lw, 0.0, 1.0))
        elif beh in NO_WALK:
            walk = 0.0
        else:
            walk = min(1.0, float(np.mean(np.abs(ang))) / 0.20)
        if beh in NO_WALK:
            walk = 0.0
        turn = float(np.clip(getattr(e, "last_turn", 0.0), -1.0, 1.0))
        bite = float(np.clip(a[io.BITE], 0.0, 1.0))

        # 「没有任何刺激」的帧：腿上没震动、没被碰、身体没被碰、手离得远
        # 这种时候答案就是「别动、别转」——不然网络学不到"安静"这个状态，
        # 因为它看到的输入和闲逛时一模一样，只能学成平均值（一直在走）。
        stim = float(np.sum(obs[io.LEG_VIB]) + np.sum(obs[io.LEG_TOUCH])
                     + obs[io.BODY_TOUCH]
                     + 1.5 * float(np.max(obs[io.WALL_SENSE])))
        held_now = getattr(w, "held_t", 0.0) > 0.0
        # 扒拉：猎物已经进了前腿能够到的范围，就往嘴边拖
        # （叼在嘴里时不算「扒拉」——那时该站着消化）
        if (getattr(w, "bug_alive", 0) > 0 and not held_now
                and e.mental["nutrition"] < io.FULL_TH):
            _bd = math.hypot(w.bug_x - w.x, w.bug_y - w.y)
            scoop = 1.0 if _bd < 30.0 else 0.0
        else:
            scoop = 0.0

        # 嘴里叼着东西：站着吃，别走也别转也别扒拉
        if held_now:
            walk = 0.0
            turn = 0.0
            scoop = 0.0
        if stim < 0.5:
            walk = 0.0
            turn = 0.0

        rec = np.asarray(obs, dtype="float32")
        rec[21:37] = 0.0      # 只屏蔽腿自身的角度/抬起（21..36）
        lab = [walk, turn, bite, scoop]
        obss.append(rec)
        acts.append(lab)
        # 虫子就在嘴边时多记几遍，不然「咬」这一维样本太少学不到
        if w.bug_alive > 0 and not held_now and np.hypot(w.bug_x - w.x, w.bug_y - w.y) < 95:
            for _ in range(8):
                obss.append(rec)
                acts.append(lab)
        elif (w.bug_alive > 0 and not held_now and e.mental["nutrition"] < 0.85
              and np.hypot(w.bug_x - w.x, w.bug_y - w.y) < 175):
            # 饿着、猎物还在感知范围内：这是「该动起来」的关键状态，多记 3 遍
            for _ in range(3):
                obss.append(rec)
                acts.append(lab)
        elif (w.bug_alive > 0 and not held_now
              and e.mental["nutrition"] > io.FULL_TH):
            # 吃饱了、虫还在眼前：这类「忍住不吃」的样本要多记几遍，
            # 否则会被外面大量饥饿样本平均掉
            for _ in range(8):
                obss.append(rec)
                acts.append(lab)
        # 正后方对称震动 [3,7] 原本只有一百来帧，过采样让网络看清它
        _vib_on = set(np.nonzero(rec[io.LEG_VIB])[0].tolist())
        if _vib_on == {3, 7}:
            for _ in range(10):
                obss.append(rec)
                acts.append(lab)

        e.tick_mental(dt, w)
        w.step(a, dt)

    obs = np.stack(obss)
    act = np.asarray(acts, dtype="float32")

    # 被按住 / 嘴里叼着 这两种"要紧"的状态，样本天然极少，
    # 不多复制几遍网络就会把它们平均掉 —— 表现为"对疼痛不敏感"。
    body = obs[:, io.BODY_TOUCH] > 0.5
    hold = obs[:, io.HOLDING] > 0.5
    wall = obs[:, io.WALL_SENSE].max(axis=1) > 0.35
    extra = body | hold | wall
    if extra.sum() > 0:
        obs = np.concatenate([obs, obs[extra]])
        act = np.concatenate([act, act[extra]])
        print("  被按住/叼着/贴墙 的帧多复制 1 遍：%d -> %d 帧" % (int(extra.sum()), len(obs)))
    np.savez_compressed(out, obs=obs, act=act)
    print("  已保存 %s   输入 %s   输出 %s" % (out, obs.shape, act.shape))
    print("  walk  均值 %.3f  走>0.5 占 %.0f%%"
          % (act[:, 0].mean(), 100.0 * (act[:, 0] > 0.5).mean()))
    print("  turn  均值 %.3f  分布 %s"
          % (act[:, 1].mean(), np.round(np.percentile(act[:, 1], [10, 50, 90]), 2)))
    print("  bite  咬的帧 %d (%.1f%%)" % (int((act[:, 2] > 0.5).sum()),
                                         100.0 * (act[:, 2] > 0.5).mean()))


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    main(n)
