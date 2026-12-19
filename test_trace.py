# -*- coding: utf-8 -*-
"""看清楚：专家给的目标角度、世界里的 swing、本体感受 hist_angle 三者关系"""
import numpy as np
import io_pet as io
import world_pet as W
import expert_pet as E

world = W.PetWorld(1000, 700, seed=7)
pol = E.ExpertPet()

print(" 帧   act0    sw0   hist0  |  act4    sw4   hist4  | lift0 lift4")
for k in range(40):
    a = pol.act(world, 1.0 / 30)
    if k % 4 == 0:
        print("%3d  %+.2f  %+.2f  %+.2f  |  %+.2f  %+.2f  %+.2f  |  %.2f  %.2f"
              % (k, a[0], world.swing[0], world.hist_angle[0],
                 a[4], world.swing[4], world.hist_angle[4],
                 world.lift[0], world.lift[4]))
    world.step(a, 1.0 / 30)
    world.observe(pol.mental)
