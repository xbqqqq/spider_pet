# 电子蜘蛛 · 桌面宠物

**一只跑在白色网格地上的脉冲神经网络（SNN）捕鸟蛛桌面宠物：8 条单关节腿、摸它会逃、饿了会自己抓虫、能在树莓派 3B 上运行。**

<p align="center">
  <img src="viz/pet_demo.gif" width="720" alt="电子蜘蛛演示 GIF">
</p>

<p align="center">
  <img src="viz/pet_zoom.gif" width="360" alt="捕猎特写">
  <img src="viz/netviz_check.png" width="360" alt="神经可视化">
</p>

> An SNN-powered tarantula desktop pet: 8 single-joint legs, built with behavior cloning + online plasticity, and a pure-NumPy runtime that runs on Raspberry Pi 3B.

![待机](viz/pet_idle.png)

动态演示文件：[`viz/pet_demo.gif`](viz/pet_demo.gif) · [`viz/pet_zoom.gif`](viz/pet_zoom.gif)

---

## 特性

- **8 条腿只有单关节**（一个角度 + 抬起高度），所有位移都由“踩地的脚被身体拖动 / 摆动腿重新落点”反推出来，没有 `MOVE` / `TURN` 这种抽象速度指令
- **半中心振荡器步态**：反射层用一对互相抑制的神经元池产生 A/B 交替四足步态，网络只输出意图（走 / 转 / 咬 / 扒）
- **脉冲神经网络**
  - 输入 51 维：8 腿震动、8 腿触碰、身体触碰、接触来源、手的方向/距离、8 腿当前角度、8 腿当前抬起、营养、睡眠压力、疼痛、步态节律 sin/cos、嘴里是否叼着猎物、8 腿贴墙程度
  - 隐藏层 `256 → 128 → 64` 的 LIF 脉冲神经元（snnTorch，`beta=0.9`，阈值 `0.5`，带适应电流 / 神经元疲劳）
  - 输出 4 维线性读出：走、转、咬、扒
- **行为克隆 + 数据增强**：规则老师（`expert_pet.py`）生成 5 万+ 帧示教数据，再用沿时间展开（48 帧）的 BPTT 训练；针对“正后方不转弯”“吃饱还追虫”等问题补充了正后方、原地转向、饱食场景样本
- **PC 版在线可塑**（`policy_intent.py`）：
  - 三因子 STDP（奖励调制资格迹，隐藏层）
  - 策略梯度 / REINFORCE（最后一层 + 探索噪声 + 奖励基线）
  - 世界模型 + 好奇心（预测误差作为内在动机）
  - 睡眠回放（睡眠压力高时巩固世界模型与输出层）
  - 空间记忆（饿了且眼前无虫时，朝上次发现/进食猎物的位置搜索）
  - 稳态可塑（每层放电率偏高/偏低时自动调输入增益）
- **树莓派部署**：无 PyTorch 环境用纯 NumPy 推理（`policy_numpy.py`），已验证与 PyTorch 输出一致；树莓派 3B 无屏实测逻辑约 6.6 ms/帧，800×480 关神经面板约 30 fps

---

## 运行

### PC（Windows / Linux，需要 PyTorch）

依赖：Python 3.10+、`numpy`、`pygame`、`torch`、`snntorch`、`Pillow`（录制用）。

```bash
pip install -r requirements.txt
python view_pet.py
```

Windows 可直接双击 `run_pet.bat`。

### 树莓派触摸屏

```bash
# 首次部署（在没有 torch 的树莓派上）
sudo apt install python3-pygame fonts-wqy-zenhei
python3 view_pet.py --pi
```

`run_pet.sh` 提供一键启动（需要在树莓派桌面环境 / 已设置 `DISPLAY` 或 `WAYLAND_DISPLAY` 时运行）。
`--pi` 模式为 800×480 全屏、30 fps，并默认关闭神经面板（点击「神经」按钮可打开，打开时约 14 fps）。

---

## 操作

| 操作 | 效果 |
|---|---|
| **按住蜘蛛身体** | 威胁：它会逃跑；吃饱时也会绕过饱腹抑制逃跑 |
| 按住其他位置 | 无效（红色 ×） |
| 鼠标移到哪儿 | 全图可感知“手”的位置和距离，但不算接触 |
| `B` / 点「放虫」再点地面 | 放一只虫子 |
| 右下角营养条 | 拖动调节营养（0~1），观察饿/饱行为 |
| 右上按钮：放虫 / 换脑 / 暂停 / 倍速 / 重置 / 面板 / 神经 | 放虫与点击定位、在 SNN 与专家之间切换、暂停、1/2/4 倍速、重置、隐藏 HUD、显示神经可视化 |
| `空格` / `R` / `H` / `P` / `N` | 暂停 / 重置 / 隐藏面板 / 在线可塑开/关 / 切换网络/专家 |
| 手动喂饱状态 | 营养 ≥ 0.80 时不再追虫；被按住时仍会逃跑 |

> 蜘蛛不吃不饿时也会偶尔待机、轻微换脚；吃饱后停止捕食。

---

## 神经可视化（点「神经」开关）

面板显示：

- **输出意图条**：走 / 转 / 咬 / 扒
- **膜电位**：每层群体均值曲线 + 最小~最大范围带
- **脉冲栅格**：每层 12 个采样神经元、最近 120 帧，以及各层平均发放率
- **感官热图**：8 条腿最近 24 帧的震动（橙）/ 接触（红）强度
- **走意图曲线**：最近 120 帧
- **在线学习状态**（PC 版）：奖励事件、三因子 STDP 次数、RL 次数、睡眠回放次数、好奇心、世界模型预测误差与更新次数、空间记忆覆盖率、稳态可塑 L1/L2/L3 增益

![神经可视化](viz/netviz_check.png)

---

## 文件结构

| 文件 | 作用 |
|---|---|
| `io_pet.py` | 输入/输出规格（51 维输入 / 4 维意图输出），`FULL_TH` 等常量 |
| `world_pet.py` | 物理世界：单关节腿运动学、CPG 步态、脚推身体（含旋转转动惯量 / 位移平滑）、传感、SpatialMemory、墙回避 |
| `cpg_pet.py` | 半中心振荡器（两群互抑神经元） |
| `expert_pet.py` | 规则脑（老师）：行为状态机、正后方原地转向、饱食抑制、习惯化/过敏等 |
| `policy_intent.py` | PyTorch 版 4 维意图 SNN 策略 + 在线可塑（STDP / RL / 世界模型 / 睡眠 / 空间记忆 / 稳态） |
| `policy_numpy.py` | 树莓派用纯 NumPy 推理版（网络 + 触觉威胁规则 + 空间记忆辅助） |
| `policy3.py` | 旧的 3 维策略封装（历史遗留） |
| `train_pet_seq.py` | SNN 定义（`PetSNNSeq`，支持噪声、适应电流、稳态增益、head 输入缓存） |
| `train_intent.py` | 训练 4 维意图策略（带权重、可选从已有检查点继续训练） |
| `intent_data.py` | 生成意图数据集：规则老师跑场景 → `(obs51, [walk, turn, bite, scoop])` |
| `train_long.py` | 长时间自动训练脚本（带验证误差门槛，只有更好才覆盖主模型） |
| `export_pet_numpy.py` | 把 `.pth` 检查点导出为 `.npz` |
| `view_pet.py` | Pygame 画面 + 交互 + HUD + 神经可视化 + 在线可塑开关 |
| `record_pet.py` / `record_zoom.py` | 录制成 GIF 演示 |
| `shot_pet.py` / `check_window.py` | 离屏截图 / 真实窗口像素检查 |
| `test_*.py`、`idle_check.py`、`eat_test.py`、`diag_pet.py` 等 | 各项验证脚本（步态、闭环、捕食、待机、贴墙…） |
| `checkpoints/pet_intent.pth` / `.npz` | 当前主模型（PC / 树莓派） |
| `data/intent_20k.npz` | 当前主数据集 |
| `run_pet.bat` / `run_pet.sh` | Windows / 树莓派启动脚本 |
| `SPEC.md` / `README_pet.md` | 早期设计笔记（`README.md` 为准） |
| `viz/` | 演示图片与 GIF |

---

## 已知限制

- 树莓派上的 NumPy 版为**固定模型推理**，不含 PC 版的在线可塑（三因子 STDP / RL / 世界模型 / 睡眠回放 / 稳态可塑）；空间记忆辅助与饱食/威胁规则已保留
- 神经可视化面板在树莓派 3B 上是性能瓶颈（打开约 14 fps，关闭约 30 fps）
- 树莓派需要带触摸屏的桌面环境；无显示时会提示并退出
- 行为克隆+在线可塑不能自动产出全新技能；大幅改进仍依赖重新生成示教数据并训练

---

## 许可证

[MIT License](LICENSE)
