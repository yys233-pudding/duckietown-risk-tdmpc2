# Risk-Aware TD-MPC2 for Duckietown (`daffy`): 真机部署指南与论文实验结果

本报告汇总了 **Risk-Aware TD-MPC2** 在真实 `gym-duckietown (daffy)` 四阶段课程学习中的全部论文级实验图表（300 DPI PNG + 矢量 PDF），以及已打包验证完毕的 **Duckietown `daffy` ROS1 Noetic Docker 推理节点**的完整真机部署流程。

---

## 一、论文实验曲线与定量结果（Paper-Ready Figures & Tables）

> 所有曲线与表格均直接解析自真实四阶段训练日志（[stage1.log](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/stage1_a100/stage1.log)、[v61_train.log](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v61_m4/v61_train.log)、[s34_v3.log](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v3_a100/s34_v3.log)、[s4_v62_train.log](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v62_m4/s4_v62_train.log)）与**整圈（`laps >= 1.00`）闭环评估视频**，矢量 `.pdf` 与 300 DPI `.png` 均已保存于 [figures/](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/figures/) 目录（绘图脚本见 [plot_paper_figures.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/scripts/plot_paper_figures.py)）。

### 1. 四阶段课程学习动态曲线（Fig. 1）

![Four-Stage Curriculum Learning Dynamics](../figures/fig1_training_curves.png)

- **图 1(a) 世界模型联合损失 ($\mathcal{L}_{\mathrm{WM}}$)**：各阶段经离线预训练快速收敛后，在线 Risk-Aware MPPI + Online DAgger 阶段保持稳定（Stage 1 降至 `0.18`，Stage 2 v6.1 稳定在 `0.40–0.44`，Stage 4 v6.2 在 45 组域随机化 + 光度抖动下稳定收敛至 `0.45–0.58`）。
- **图 1(b) 辅助几何与同车道阻挡感知损失 ($\mathcal{L}_{\mathrm{aux}}$)**：对数坐标下潜空间对横向偏移 $d$、航向角 $\phi$、同车道阻挡障碍物距/标及红线可见性的预测 MSE 收敛至 `0.001–0.005`，并配合未截断编码器动作对齐梯度直接服务于精准避障转向。
- **图 1(c) 闭环评估回报**：Stage 2 v6.1 在严格整圈标准下安全先验 $\pi_\theta(z)$ 评估均分高达 **`432.0`**（`83.3%` 整圈通关率、`0.0%` 碰撞），Stage 4 v6.2 紧信赖域 MPPI 达到 **`169.6`** 并跑出 **`1.15–1.26` 整圈**。
- **图 1(d) 拉格朗日对偶乘子稳定性消融**：未限幅对偶变量在离线阶段呈指数爆炸至 $\lambda = 3346$；引入量纲归一化 $(1-\gamma_c)Q_c$ 与安全上界 $\lambda_{\max}=3.0$ 后，Stage 2 v6.1 与 Stage 4 v6.2 全周期稳定收敛于 $\lambda \in [0.05, 0.29]$。

### 2. 整圈定量基准、关键消融与真机实时性剖析（Fig. 2）

![Quantitative Benchmark, Ablation & Real-Time Latency](../figures/fig2_benchmark_and_ablation.png)

> **严格整圈成败判定标准（v6.1 / v6.2）**：仅当单局同时满足 **`laps >= 1.00`（绕环道完整跑完至少 360° 一整圈）**、**零碰撞（`coll=0`）**、**零左右白线压线/上草地（`off=0`）**、**零违规** 且 Stage 2/4 完成 **`>= 2` 次真实同车道左侧借道超车并平滑回并** 时，才计为一次实验成功（`SUCCESS`）。

#### 论文主结果汇总表（Table 1：四阶段整圈验收成绩）

| 课程阶段 | 场景与难度 | 最优权重 (`best.pt`) | 已验收展示视频（整圈） | 整圈完成度 / 违规率 | 同车道真实超车 / 红线停车 | 最优评估回报 ↑ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Stage 1** | 车道保持 (`loop_empty`) | [latest.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/stage1_a100/latest.pt) | [eval_step_10000.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/stage1_a100/eval_step_10000.mp4) | **`400/400` 步，`0.0%` 压线** (`3.6 cm` RMSE) | 无障碍纯车道保持 | **375.94** |
| **Stage 2 (v6.1)** | 四边内外车道交错静态绕障 + CBF 路沿护墙 | [best.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v61_m4/stage2/best.pt) | [stage2_full_lap_best.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v62_m4/showcase/stage2_full_lap_best.mp4) | **`lap=1.19` 整圈**，`succ=66.7%` MPPI / **`83.3%`** $\pi(z)$，**`0.0%` 压线** | **3–6.17 次/局** 合法左切超车 + 丝滑回并 | **432.02** |
| **Stage 3 (v3)** | Stop 标志 / 红线 2.0s 停稳 (`4way`) | [best.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v3_a100/stage3/best.pt) | [stage3_stop_2s_best.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v3_a100/showcase/stage3_stop_2s_best.mp4) | **连续 3 路口零违规**，`0.0%` 碰撞 | **100.0%** 红线 2.0s `v=0.00` 停稳起步 | **243.73** |
| **Stage 4 (v6.2)** | 动态巡逻/突入障碍 + 45 场景域随机化 + 光度增强 | [best.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v62_m4/stage4/best.pt) | [stage4_full_lap_v62.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v62_m4/showcase/stage4_full_lap_v62.mp4) | **`lap=1.15–1.26` 整圈**，`succ=33.3%` (6 局种子 1)，**`0.0%–16.7%` 压线** | **5–6 次** 动态超车（暗夜紫色 DR 下零碰零压线） | **169.56** |

#### 关键算法消融对照表（Table 2：消融基线 vs. 本文完整方法 v6.1 / v6.2）

| 评估指标 | 消融基线 | 本文完整方法（v3 / v6.1 / v6.2） | 核心贡献机制 |
| :--- | :---: | :---: | :--- |
| Stage 3 红线 2.0s 停车合规率 | `0.0%`（v1 未加死区吸附） | **`100.0%`**（v3 `0.0%` 违规） | 规则向量状态机 + 红线刹停死区吸附 |
| Stage 2 严格整圈成功率（`>=1.0` 圈且 `>=2` 超车） | `0.0%`（v5.3/v6 未做 Q 尺度归一化） | **`83.3%`** $\pi(z)$ / **`66.7%`** MPPI（v6.1） | TD3+BC 尺度归一化 + 编码器动作对齐 + CBF 前瞻路沿护墙 |
| Stage 4 左右白线压线率（`off_road` ↓） | `66.7%`（`max_std=0.22` 宽采样） / `50.0%`（无 MPPI） | **`0.0%–16.7%`**（v6.2 `max_std=0.12`） | 紧信赖域 Risk-Aware MPPI（`max_std=0.12`） |
| Stage 4 动态 + 域随机化整圈成功率（`>=1.0` 圈 ↑） | `0.0%`（纯先验 `pi_only` 无 MPPI） | **`33.3%`**（单局达 **`1.26` 整圈、6 次超车**） | 世界模型风险前瞻规划 + 45 组 DR 预采集 + 跨帧光度抖动增强 |

### 3. 四阶段整圈真实闭环视频关键帧定性展示（Fig. 3）

![Qualitative Closed-Loop Rollout Montage](../figures/fig3_qualitative_filmstrip.png)

> - **第 2 行（Stage 2 v6.1，完整 1.19 圈）**：依次展示接近同车道大黄鸭（`t=3.0s`）→ 严格在左白线内侧左侧借道超车（`t=7.0s, d=-0.18m`）→ 超越同车道橙色雪糕筒（`t=33.0s, d=-0.15m`）→ 完整跑完第一圈后在第二圈再次合法超车（`t=55.0s, lap=1.10`），全程 0 碰撞、0 左右压线。
> - **第 3 行（Stage 3 v3）**：单局连续在 3 个十字路口红线前精准刹停至 `v=0.00` 满 2.0s 后平稳起步通过（100% 合规）。
> - **第 4 行（Stage 4 v6.2，暗夜紫色域随机化下完整 1.15 圈）**：近景合法左切超越动态巡逻雪糕筒（`t=21.1s, d=-0.16m`）→ 平滑并回右车道中心（`t=27.7s, d=-0.02m`）→ 合法左切超越动态突入大黄鸭（`t=45.5s, d=-0.19m`）→ 跑完一整圈进入第二圈并稳健会车动态红车（`t=61.1s, lap=1.07, OT=5`）。

### 4. v6.3 平顺高流优化与三维度零样本泛化性评估（Fig. 4）

> **备份说明**：v6.1 / v6.2 已验收通关的全部四阶段权重、配置、视频与 SHA256 校验清单均已完整备份至 [backups/v62_verified_20261201/](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/backups/v62_verified_20261201/)（[SHA256SUMS.txt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/backups/v62_verified_20261201/SHA256SUMS.txt)）。

![Smooth-Flow Optimization & Three-Axis Zero-Shot Generalization](../figures/fig4_smoothness_and_generalization.png)

#### 平顺高流优化前后对比（Table 3：v6.1/v6.2 备份 vs. v6.3 升余弦 S 型变道 + 时序低通 MPPI）

| 对比组 | 绕障均速 `v_ot` ↑ | 绕障低分位速度 `p10` ↑ | 油门抖动 `\|Δv\|` ↓ | 转向抖动 `\|Δω\|` ↓ | 越线率 `off` ↓ | 展示整圈长度 ↑ | 对应视频 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 2 v6.1（优化前备份）** | `0.46` | `0.39` | `0.0099` | `0.0434` | `25.0%` | `1.19` 圈 | [stage2_full_lap_best.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/backups/v62_verified_20261201/stage2_full_lap_best.mp4) |
| **Stage 2 v6.3（平滑高流版）** | **`0.74`** (`+61%`) | **`0.67`** (`+72%`) | `0.0246` | `0.0478` | **`0.0%`** | **`1.75` 圈** (`+47%`) | [eval_step_2000.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v63_m4/stage2/eval_step_2000.mp4) |
| **Stage 4 v6.2（优化前备份）** | `0.58` | `0.44` | `0.0522` | `0.0888` | `25.0%` | `1.15` 圈 | [stage4_full_lap_v62.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/backups/v62_verified_20261201/stage4_full_lap_v62.mp4) |
| **Stage 4 v6.3（平滑高流版）** | **`0.76`** (`+31%`) | **`0.66`** (`+50%`) | **`0.0268`** (**`-49%`**) | **`0.0442`** (**`-50%`**) | **`0.0%`** | **`1.71` 圈** (`+49%`) | [eval_step_2000.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v63_m4/stage4/eval_step_2000.mp4) |

#### 三维度零样本泛化性压力测试：单图过拟合（v6.3）vs. 多图 + 动力学随机化（v7.0，Table 4）

> 完整 JSON 见 [v7_generalization_report.json](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_generalization_report.json)；v7.0 权重位于 [runs/v7_m4/generalist/best.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalist/best.pt)（仅在 `loop_empty / udem1_empty / ETHZ_loop / zigzag_dists` 训练，`small_loop / Montreal_loop / Caltech_loop01` 为 **100% 严格留出未见测试图**）。

| 泛化维度 | 测试场景 | v6.3 单图模型（均距 / 通关率） | **v7.0 多图 + DynRand（均距 / 圈数 / 通关率）** | 提升与双视角实录 |
| :--- | :--- | :---: | :---: | :--- |
| **严格未见留出图** | **`small_loop`（未见急弯环道）** | `0.7m` / `0.0%` (`off=100%`) | **`13.6m / 3.28 圈 / 100.0%`**（`off=0.0%`） | **19.4×** [v7_unseen_small_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_unseen_small_loop.mp4) |
| **严格未见留出图** | **`Montreal_loop`（未见蒙特利尔）** | — | **`14.4m / 1.38 圈 / 100.0%`**（`off=0.0%, \|dw\|=0.031`） | **4/4 全通关** [v7_unseen_Montreal_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_unseen_Montreal_loop.mp4) |
| **严格未见留出图** | **`Caltech_loop01`（未见加州理工）** | — | **`14.0m / 3.04 圈 / 100.0%`**（`off=0.0%, \|dw\|=0.036`） | **4/4 全通关** [v7_unseen_Caltech_loop01.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_unseen_Caltech_loop01.mp4) |
| **多图困难弯道** | `ETHZ_loop`（Autolab 急弯） | `1.4m` / `0.0%` (`off=100%`) | **`13.2m / 1.46 圈 / 75.0%`**（最高 `1.58` 圈） | **9.4×** [v7_map_ETHZ_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_map_ETHZ_loop.mp4) |
| **多图困难弯道** | `zigzag_dists`（连续 S 弯） | `4.1m` / `0.0%` (`off=100%`) | **`13.2m / 0.89 圈 / 100.0%`**（`off=0.0%, ot=5.0`） | **3.2×** [v7_map_zigzag_dists.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_map_zigzag_dists.mp4) |
| **多图困难弯道** | `udem1_empty`（多弯城镇） | `4.2m` / `0.0%` | **`7.4m / max 1.44 圈 / 50.0%`** | **+76%** [v7_map_udem1_empty.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_map_udem1_empty.mp4) |
| **未见随机布障** | 移位布障（全新瓦片坐标） | `4.8m` (`off=0.0%`) | **`7.2m / 0.67 圈`**（`off=0.0%, ot=1.25, \|dw\|=0.033`） | **+50%** [v7_ood_shifted_layout.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_ood_shifted_layout.mp4) |
| **高密随机布障** | 6 障碍高密度（`+50%` 交通量） | `2.8m` (`ot=0.50, off=25%`) | **`3.4m / ot=2.00`**（**`off=0.0%`**，超车数 **4×**） | [v7_ood_dense6.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_ood_dense6.mp4) |
| **Sim-to-Real 扰动** | 电机 `gain×1.15, trim+0.08` 失配 | `1.6m` (`max 0.28` 圈) | **`4.3m / max 0.73 圈`**（`off 100%→75%`） | **2.7×** [v7_ood_motor_trim.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_ood_motor_trim.mp4) |
| **Sim-to-Real 扰动** | 暗光 `0.68×` + 高斯噪声 `σ=10` | `2.0m` (`max 0.42` 圈) | **`4.3m / max 0.91 圈`**（`off=25%`） | **2.2×** [v7_ood_dark_noise.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v7_m4/generalization/v7_ood_dark_noise.mp4) |

#### v7.1 / v7.2 全能整合版（单权重兼顾多图巡航 + `udem1`/`4way` 红线 2.0s 停稳 + 危险优先采样，Table 5）

- 升级水平宽度红线检测（`col_span >= 40%`，同时避免前方红车误触发红线）并引入 **危险优先序列采样（Hazard-Prioritized Replay：`hazard_frac=0.50`）**：
  - **`udem1_empty` 红线 2.0s 停稳**：从 v7.0 `0%` → v7.1 `25%`（`0%` 压线）→ **v7.2 `75.0%`（3/4 局每局连续 3 次满 2.0s 停稳、`sv=0`）** → [v72_map_udem1_stop2s.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v72_m4/verify/v72_map_udem1_stop2s.mp4)
  - **`4way` 红线 2.0s 停稳**：**v7.1 达成 `100.0%`（3/3 局均连停 `3.67` 次满 2.0s、`0%` 碰撞、`0%` 压线、`0%` 违规）** → [v71_map_4way_stop2s.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v71_m4/verify/v71_map_4way_stop2s.mp4)
  - **严格未见留出图零样本保持满分**：v7.2 在 `small_loop`（**`100%`, `2.59` 圈**）与 `Montreal_loop`（**`100%`, `1.15` 圈**）均保持 **0 碰撞、0 压线** → [v72_unseen_small_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v72_m4/verify/v72_unseen_small_loop.mp4)、[v72_unseen_Montreal_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v72_m4/verify/v72_unseen_Montreal_loop.mp4)
  - **移位含车尾红车布障**：碰撞率从 v7.0 `100%` → v7.1 `75%` → **v7.2 `50.0%`**（[v72_ood_shifted_mppi.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v72_m4/verify/v72_ood_shifted_mppi.mp4)）；剩余碰撞集中于 90° 盲弯出口紧贴瓦片 `(2,5)` 处低对比度车尾标定板（在 `84×84` 单目分辨率下可视距离 `< 0.55m`）。

#### v8.0 高清视觉版（`128×128` 2.32× 像素分辨率 + 出弯自适应控速 + 早回并曲线，Table 6）

> 针对 `84×84` 单目视角下盲弯出口远端障碍物像素过少的问题，`v8.0`（配置 [v8_hires.yaml](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/configs/v8_hires.yaml)，单权重 [runs/v8_m4/hires/latest.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/hires/latest.pt)，`3.39M` 参数）直接将观测分辨率提升至 **`128×128`**（通过形状安全迁移复用 `158/159` 个 v7.2 张量，仅重训视觉首层 `encoder.head.0.weight`），并加入**急弯出弯控速**与**早回并 S 型曲线**，在 **ROS1 `daffy` CPU 离线实测**下 `policy` 模式仅 **`4.76 ms`（`210.1 Hz`）**、`mppi` 模式 **`64.63 ms`（`15.5 Hz`）**，仍满足 15 Hz 实车闭环。

| 测试场景（单权重 `v8_m4/hires/latest.pt`） | 推理模式 | 通关率 `succ` ↑ | 最高/均圈数 | 碰撞率 `coll` ↓ | 压线率 `off` ↓ | 真实超车 `ot` / 2s 停车 `S2` | 已目视抽检的双视角实录 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **移位全新布障（盲弯雪糕筒+红车）** | `policy` (4.8ms) | `25.0%` (4局) / `16.7%` (6局) | **`max 1.31` 圈** (`0.57–0.75`) | **`33.3%`** (较 v7.0 `100%` **↓67%**) | `25%–50%` | **`ot = 1.67–2.25`** (单局 **`3` 次**) | [v8_ood_shifted_pi.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_ood_shifted_pi.mp4) / [v8_pi_ood_shifted_6ep.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_pi_ood_shifted_6ep.mp4) |
| **标准 Stage 2 四边静态绕障** | `policy` (4.8ms) | **`33.3%`** (6局) | **`max 1.21` 圈** (`0.70`) | **`16.7%`** | `50.0%` | **`ot = 1.67`** (单局 **`3+` 次**) | [v8_pi_stage2_std.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_pi_stage2_std.mp4) |
| **`udem1_empty` 多弯城镇红线 2.0s 停稳** | `policy` (4.8ms) | **`75.0%`** (3/4局) | **`max 1.06` 圈** (`8.7m`) | **`0.0%`** | **`0.0%`** | **`S2 = 2.25` 次/局** (`sv=25%`) | [v8_pi_udem1_stop2s.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_pi_udem1_stop2s.mp4) |
| **`udem1_empty` 多弯城镇红线 2.0s 停稳** | `Light-MPPI` | `50.0%` (2/4局) | **`max 1.40` 圈** (`9.34m`) | **`0.0%`** | **`0.0%`** | **`S2 = 2.25` 次/局** (单局 3 连停) | [v8_udem1_light_mppi.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_udem1_light_mppi.mp4) |
| **严格未见留出图 `small_loop`** | `policy` / `mppi` | **`100.0%`** | **`2.20–2.54` 圈** (`max 2.73`) | **`0.0%`** | **`0.0%`** | 零样本满分巡航 | [v8_unseen_small_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_unseen_small_loop.mp4) |
| **严格未见留出图 `Montreal_loop`** | `policy` / `mppi` | **`100.0%`** | **`1.10` 圈** (`11.54m`) | **`0.0%`** | **`0.0%`** | 零样本满分巡航 | [v8_unseen_Montreal_loop.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v8_m4/verify/v8_unseen_Montreal_loop.mp4) |
| **严格未见留出图 `Caltech_loop01`** | `policy` (4.8ms) | **`100.0%`** | **`2.18` 圈** (`max 2.47`) | **`0.0%`** | **`0.0%`** | 零样本满分巡航 | — (`3/3` 全零压线) |

> [!NOTE]
> **实测关键发现（`v8.0` `policy` 先验 vs. `MPPI` 规划权衡）**：由于 `v8.0` 仅重训 `128×128` 视觉首层并经过 3000 步在线微调，直接受在线 DAgger + TD3+BC 监督的世界模型潜空间策略先验 $\pi_\theta(z)$ 已率先完成高清障碍避让收敛（**移位布障跑通 `1.31` 整圈、`coll=33.3%`，且 3 张严格未见留出图 `9/9 = 100%` 零压线、`udem1_empty` 达 `75%` 零碰撞零压线**）；而同权重的 8 步 `MPPI` 在空路多图均值奖励牵引下仍偏向右道直行（导致 `MPPI` 模式在 `udem1_empty` 与未见图上 `0%` 压线极稳，但绕障时会把 $\pi_\theta(z)$ 的左切转向拉回右道）。因此在部署 `v8.0 (128×128)` 时推荐通过 `./build_and_run.sh offload <BOT> v8 policy` 启用极速 **`policy` 模式（4.76 ms / 210 Hz）**，若需在 `128×128` 下让 `MPPI` 同样支持移位绕障，可继续补训 2000–3000 步价值/风险头更新。

#### v8.1 `128×128` Q/Cost 反事实补训 + `loop_empty` 7 组静态/动态障碍物泛化基准（Table 7）

> **补训方法（[train_v81_qcost.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/scripts/train_v81_qcost.py)）**：冻结 `v8.0 (128×128)` 视觉编码器与 $\pi_\theta(z)$ 保证未见图/红线零漂移，在环境奖励中补齐碰撞惩罚 `-10.0`，采集 10,000 步「随机 4–6 障碍静态/动态 + 30% 反事实直撞样本 + 多图红线/急弯」潜空间序列，对 `(dynamics_ensemble, reward_head, qs, cost_head, cost_qs)` 进行 **2,200 步离线 + 800 步在线实跑 MPPI = 3,000 步 Q/cost 联合补训**，产出单权重 [runs/v81_m4/hires_mppi/best.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/hires_mppi/best.pt)（ROS1 离线实测：`mppi 63.15 ms / 15.8 Hz`，`policy 3.82 ms / 262.0 Hz`）。
>
> **世界模型风险方向翻转实测**（障碍前 `0.44m`）：`v8.0` 右偏误判 `RET=52.0, RSK=0.12` → **`v8.1` 右偏风险升至 `RSK=0.60`、回报跌至 `RET=36.8`，MPPI 主动跟随左切 `+0.41`！**
> 完整 11 场景 JSON 报告见 [v81_mppi_obstacle_generalization.json](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/eval/v81_mppi_obstacle_generalization.json) 与 [v81_policy_obstacle_generalization.json](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/eval/v81_policy_obstacle_generalization.json)（评测脚本 [eval_v81_obstacles.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/scripts/eval_v81_obstacles.py)）。

| 场景类别 | `loop_empty` 障碍物 / 回归测试配置 | `v8.1 Policy` (`pi(z)`, 3.8ms) | **`v8.1 MPPI` (`128×128`, 63.2ms)** | 核心结论与已逐帧抽检的双视角视频 |
| :--- | :--- | :---: | :---: | :--- |
| **静态 S0** | 标准 Stage 2（4 静态障碍基线） | `succ=50%`, `max 1.17` 圈, `off=25%` | **`succ=25%–75%`**, **`max 1.39` 圈**, **`off=0.0%`** (`ot=1.25–2.00`) | 从 `v8.0 MPPI` `0% (ot=0)` 跃升至 `1.39` 整圈零压线（预检 4 局达 `75%`） |
| **静态 S1** | 移位盲弯布局 A（`duckie + 盲弯cone + 车尾红车 + duckie`） | `succ=0%`, `max 1.18` 圈, `off=25%` | **`succ=25%`**, **`max 1.39` 圈** (`13.5m`), **`off=0.0%`** | **MPPI 首次整圈通关移位盲弯** → [v81_mppi_S1_shiftedA.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/eval/v81_mppi_S1_shiftedA.mp4) |
| **静态 S2** | 移位新瓦片布局 B（双车尾红车 + 双雪糕筒） | **`succ=75%`** (3/4), **`max 1.29` 圈**, **`off=0%`**, `ot=2.50` | **`succ=25%`**, **`max 1.24` 圈**, **`off=0.0%`** | 双模式均整圈零压线通关双红车新布障 |
| **静态 S3** | 高密度 6 障碍静态（`+50%` 交通量） | `max 0.61` 圈 (`5.0m`), `ot=1.75`, `off=0%` | `max 0.27` 圈, `ot=1.00`, **`off=0.0%`** | 极限连续阻挡密度下仍保持 `0%` 压线 |
| **动态 D1** | 标准 4 动态障碍（巡逻 + 突入 `0.16 m/s`） | `succ=0%`, `0.20` 圈 (`2.1m`), `off=25%` | **`succ=25%`**, **`0.65` 圈 (`max 1.31`, `6.7m`, 3.2×!)**, **`off=0.0%`** | **动态场景 MPPI 全面碾压纯策略先验** |
| **动态 D2** | 移位高速动态（新坐标 + `1.5×` 速 `0.24 m/s`） | `succ=0%`, `0.26` 圈 (`2.8m`), `coll=100%` | **`succ=25%`**, **`0.99` 圈 (`max 1.36`, `9.8m`, 3.5×!)**, **`coll=50%`**, `ot=1.75` | **高速移动红车 + 突入黄鸭完整绕超** → [v81_mppi_D2_shiftedA_dyn024.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/eval/v81_mppi_D2_shiftedA_dyn024.mp4) |
| **动态 D3** | 高密度 6 动态混合（`0.20 m/s`） | `max 0.28` 圈 (`1.9m`), `off=50%` | **`max 0.59` 圈 (`2.8m`, 2.1×)**, **`off=0.0%`** | 压线率从 `50%` 降至 **`0.0%`** |
| **零回归 R1** | `udem1_empty` 多弯城镇红线 2.0s 停稳 | **`succ=100%` (4/4)**, **`S2=3.00`**, `coll=0%, off=0%, sv=0%` | **`succ=75%` (3/4)**, **`S2=2.50`**, `coll=0%, sv=0%` | 零闯红线零碰撞 → [v81_mppi_R1_udem1_stop2s.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/eval/v81_mppi_R1_udem1_stop2s.mp4) |
| **零回归 R2–R4** | 严格未见留出图（`small` / `Montreal` / `Caltech`） | **`100.0%` (9/9)**, `0%` 碰撞, `0%` 压线 | **`100.0%` (9/9)**（`2.55 / 1.08 / 2.41` 圈）, **`0%` 碰撞, `0%` 压线** | 三张严格留出未见图双模式 **18/18 满分零压线** |

---

## 二、Duckietown `daffy` ROS1 Docker 推理节点架构（含 `tag36h11` AprilTag 路标识别与决策联动）

已完整打包位于 [deploy_ros1_daffy/](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/)，并已完成 **`tag36h11` AprilTag 路标检测 + 3D PnP 测距 + 官方 552 条 `apriltagsDB.yaml` 查表 + Duckiebot LED 颜色反馈 + 驾驶规则联动**全链路集成（核心模块见 [apriltag_signs.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/perception/apriltag_signs.py) 与 [apriltagsDB.yaml](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/configs/apriltagsDB.yaml)）：

- **双分辨率流水线**：原始 `640×480` 高清灰度图直接送入 `AprilTagSignDetector`（`dt-apriltags` 优先，自动回退 OpenCV `DICT_APRILTAG_36h11`，单帧仅 **`1.3–3.0 ms`**）；同期缩放至 `128×128` 送入 `v8.1` 世界模型 + Risk-Aware MPPI。
- **支持全部官方 `daffy` 路标类别与联动动作**：
  - `stop`（`ID=1, 20..`）→ **RED LED** + 2.0s 完全刹停（`v=0.0`）后起步；
  - `duck-crossing` / `pedestrian` / `yield`（`ID=95.., 12.., 2`）→ **YELLOW LED** + 限速 `v <= 0.45` 谨慎通过；
  - `4-way-intersect` / `T-intersection` / `t-light-ahead`（`ID=8.., 11.., 74..`）→ **BLUE LED** + 路口降速防碰撞；
  - `oneway-right / left`、`no-left / right-turn`（`ID=6, 7, 3, 4..`）→ **GREEN_RIGHT / GREEN_LEFT 转向灯** + 禁止驶入禁行方向；
  - `do-not-enter` / `parking` → **MAGENTA LED** + 禁行急停/停车区减速；`Localization (300–399)` / `StreetName (440–551)` → **CYAN LED** + 3D 位姿输出。
- **新增 ROS1 话题**：订阅 `/<veh>/camera_node/camera_info` 实时获取真机内参；发布 `/<veh>/led_emitter_node/led_pattern`（5 颗 RGB 车灯）、`~apriltag_detections`（JSON 检测与 3D 距离）、`~debug_image/compressed`（带绿框/ID/距离/LED 徽章的实时标注视频流）。
- **闭环 3D 路标仿真验收（[demo_apriltag_closedloop.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/scripts/demo_apriltag_closedloop.py)）**：单局跑完 **`1.48` 整圈（`14.53m`、0 碰撞、0 压线）**，全部检出 4/4 真实 3D `tag36h11` 路标（`ID=1 stop`、`ID=6 oneway-right`、`ID=8 4-way-intersect`、`ID=95 duck-crossing`，平均检测耗时 **`2.98 ms`**），完成 **2 次满 2.0s 停车牌刹停 + 1 次 MPPI 绕障超车** → 已逐帧抽检双视角视频 [v81_mppi_apriltag_demo.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/eval/v81_mppi_apriltag_demo.mp4)。

#### 多张严格未见地图 + 障碍物 + 3D `tag36h11` 路标 + 红线联合泛化验收（Table 8）

> **严格通关标准**：单局须同时满足 **`laps >= 1.00` 完整一圈**、**`coll = 0` 零碰撞**、**`off = 0` 零压线**、**`sv = 0` 零闯红线**、且在所有遇到的 **3D STOP 牌（`ID=1`） / 地面红线处均完成满 2.0s 完全刹停（`v=0.00`）**；脚本见 [eval_unseen_obs_apriltag.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/scripts/eval_unseen_obs_apriltag.py)（Colab L4 GPU + 本地 1:1 `480×480` 复测）。
> **关键 Sim-to-Real 工程发现**：测试发现若将 `640×480 (4:3)` 相机图直接压成 `128×128 (1:1)`，33% 水平畸变会导致多路口红线与弯道压线率大幅上升；改用 **`1:1` 中心裁剪后再缩放至 `128×128`（同时保留未裁剪全分辨率喂给 AprilTag 检测）** 后，`udem1` 违规率与 `ETH_large_loop` 压线率立即清零，该改进已同步合入真机 ROS1 节点 [risk_tdmpc2_node.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/packages/risk_tdmpc2_driver/src/risk_tdmpc2_node.py)（`preserve_square_aspect=True`）。

| 地图（是否训练未见） | 布置要素（障碍物 + 3D AprilTag + 红线） | 最优整圈通关实测（严格零碰零压线） | 3 局统计摘要（`MPPI` / `Policy`） | 已逐帧抽检的双视角视频 |
| :--- | :--- | :--- | :--- | :--- |
| **`Montreal_loop`**（**严格未见**） | 4 障碍 + 4 种 3D 路标（`1/6/8/95`） | **`MPPI` & `Policy` 双双 PASS**：**`1.36` 圈 (`14.2m`)**, **`6` 次实超车**, **`S_tag=1`** 满 2s 停稳, 4/4 路标全检出, `0` 碰 `0` 压 | `MPPI`: `succ=33.3%`, **`off=0%`**, `ot=2.33`<br>`Policy`: `succ=33.3%`, **`coll=0%`**, `ot=2.67` | [v81_mppi_UNSEEN_Montreal_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/unseen_obs_tag/v81_mppi_UNSEEN_Montreal_ObsTag.mp4) |
| **`ETH_large_loop`**（**严格未见**） | 2 障碍 + 3 种 3D 路标（`1/8/95`，`1:1`） | **`MPPI` & `Policy` 双双 PASS**：**`MPPI 1.72` 圈 (`12.8m`)**, `2` 次超车, **`S_tag=2`** 连停, 3/3 路标全检出, `0` 碰 `0` 压 | `MPPI`: `succ=33.3%`, 均 `1.85` 圈, **`off=0%`**<br>`Policy`: **`succ=66.7%` (2/3)**, **`coll=0%`**, `1.50` 圈 | [v81_mppi_UNSEEN_ETH_Large_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/unseen_obs_tag_1to1/v81_mppi_UNSEEN_ETH_Large_ObsTag.mp4) |
| **`small_loop`**（**严格未见**） | 2 障碍 + 2 种 3D 路标（`1/95`） | **`Policy` PASS**：**`1.95` 圈 (`9.9m`)**, **`4` 次超车**, **`S_tag=2`** 连停, 2/2 路标全检出, `0` 碰 `0` 压 | `Policy`: `succ=33.3%`, **`off=0%`**, `max 1.95` 圈<br>`MPPI`: **`off=0%`**, `max 0.83` 圈 (`ot=2, S_tag=1`) | [v81_policy_UNSEEN_small_loop_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/unseen_obs_tag/v81_policy_UNSEEN_small_loop_ObsTag.mp4) |
| **`Caltech_loop01`**（**严格未见**） | 2 障碍 + 2 种 3D 路标（`1/8`） | **`Policy` PASS**：**`1.97` 圈 (`10.1m`)**, **`3` 次超车**, **`S_tag=2`** 连停, 2/2 路标全检出, `0` 碰 `0` 压 | `Policy`: `succ=33.3%`, 均 `1.25` 圈, **`off=0%`**<br>`MPPI`: **`off=0%`**, `max 1.77` 圈 (`ot=2, S_tag=3`) | [v81_policy_UNSEEN_Caltech_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/unseen_obs_tag/v81_policy_UNSEEN_Caltech_ObsTag.mp4) |
| **`udem1_empty`**（红线多路口城镇） | 地面红线 + 3 障碍 + 3 种 3D 路标（`1:1`） | **`MPPI` 单局 `12.0m` 零碰零压线**：`3` 次超车 + **`4` 次满 2s 红线停稳** + 检出 `[1, 95]`（仅 1 次路口边沿轻微蹭红线 `sv=1`，未计严格 PASS） | `MPPI (1:1)`: **`off=0.0%`**, `S_red=2.33, S_tag=0.67`<br>`Policy (1:1)`: **`sv=0.0%`**, `S_red=1.33` | [v81_mppi_TOWN_udem1_RedLine_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/unseen_obs_tag_1to1/v81_mppi_TOWN_udem1_RedLine_ObsTag.mp4) |
| **`4way`**（4 路口红线城镇） | 地面红线 + 2 障碍 + 3 种 3D 路标 | 最高 `0.88` 圈（`S_red=2, coll=0`）；障碍+十字路口红线叠加时转向易越线或蹭红线（`succ=0%`，尚待针对多路口叠障补训） | `MPPI`: **`coll=0.0%`**, `max 0.74` 圈<br>`Policy (1:1)`: `max 0.88` 圈, `S_red=1.33` | [v81_mppi_TOWN_4way_RedLine_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v81_m4/unseen_obs_tag/v81_mppi_TOWN_4way_RedLine_ObsTag.mp4) |

#### v8.2 多路口叠障定向微调结果（Colab L4 GPU，单权重 [runs/v82_l4/hires_overlay/best.pt](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v82_l4/hires_overlay/best.pt)，Table 9）

> 针对 `udem1_empty / 4way` 多路口红线与障碍物叠加场景，在 Colab L4 上执行了 8 槽联合微调（[train_v82_colab_l4.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/scripts/train_v82_colab_l4.py)：50% `udem1/4way` 叠障 + 50% `loop/ETHZ/zigzag` 随机布障，**严格不碰 4 张未见图**；在线 4,000 步全周期 **`svs=0`**）。`v8.2` 已集成至 ROS1 节点 `v82` 预设并通过离线测试（`mppi+apriltag 29.17 ms / 34.3 Hz`，`policy+apriltag 5.52 ms / 181.2 Hz`）。

| 地图（1:1 `480×480` HD → `128×128`） | 微调前 `v8.1` 表现 | **微调后 `v8.2` 实测** | 已逐帧抽检的双视角视频 |
| :--- | :--- | :--- | :--- |
| **`4way`（红线 + 障碍 + 3D 路标）** | `MPPI`: `off=100%`, `max 0.74` 圈, `S_red=0.00` | **`MPPI` 3/3 局全跑满 `1.34–1.42` 整圈（`12.4m`）**、**`coll=0.0%`**、**`off=0.0%`**、**均连停 `4.33` 次红线 + `1.67` 次 Stop 牌**、`ot=1.33`；`Policy` 达 **`1.75` 圈 / `6` 次红线连停**（注：通过十字路口时对向红线边缘有 1 帧蹭判 `sv=1`，但全部正面红线均 `v=0.00` 停满 2.0s） | [v81_mppi_TOWN_4way_RedLine_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v82_l4/eval_6maps/v81_mppi_TOWN_4way_RedLine_ObsTag.mp4) |
| **`udem1_empty`（红线 + 障碍 + 3D 路标）** | `Policy`: `dist=2.7m`, `S_red=0.00`, `off=100%` | **`Policy` `coll=0.0%`、`dist=8.4m`（最高 `11.9m` 零碰零压线）**、**`ot=2.00`**、**均 `2.67` 次（最高 `4` 次）满 2.0s 红线连停** | [v81_policy_TOWN_udem1_RedLine_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v82_l4/eval_6maps/v81_policy_TOWN_udem1_RedLine_ObsTag.mp4) |
| **`ETH_large_loop`（严格未见）** | `MPPI`: `succ=33.3%`, `1.72` 圈 | **`MPPI` & `Policy` 均升至 `succ=66.7%`（2/3 严格通关）**、**`max 1.80` 圈 (`14.3m`)**、**`off=0.0%`**、`ot=2–4`、`S_tag=2` 满 2s 停稳 | [v81_mppi_UNSEEN_ETH_Large_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v82_l4/eval_6maps/v81_mppi_UNSEEN_ETH_Large_ObsTag.mp4) |
| **`Montreal_loop`（严格未见）** | `MPPI`: `max 1.36` 圈 (`14.2m`) | **`MPPI` & `Policy` 均严格通关**：**`max 1.61` 圈 (`15.8m`)**、**`6–7` 次实超车**、**`off=0.0%`**、4/4 路标全检出 + 满 2s 停稳 | [v81_mppi_UNSEEN_Montreal_ObsTag.mp4](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/runs/v82_l4/eval_6maps/v81_mppi_UNSEEN_Montreal_ObsTag.mp4) |
| **`small_loop` / `Caltech_loop01`（极限微环道）** | `v8.1 Policy`: `1.95 / 1.97` 圈严格通关 | `v8.2 MPPI`: `small_loop` 达 `1.15` 圈、`off=0%`（微环道绕障略趋保守；微环道纯绕障建议选用 `v8.1`，多路口红线叠障与大环道优先选用 `v8.2`） | — |

```mermaid
flowchart LR
    CAM["camera_node\n/<veh>/camera_node/image/compressed"] --> NODE["risk_tdmpc2_driver_node\n4-Frame RGB Stack (12x84x84)\nWorld Model + MPPI / Policy Prior\nSlew-Rate + Stop-Line + Watchdog"]
    NODE -->|"Twist2DStamped\n/<veh>/lane_controller_node/car_cmd"| SW["car_cmd_switch_node\n(fsm_node 仲裁)"]
    JOY["joy_mapper_node\n手柄 / 键盘急停优先"] -->|"随时按 's' 接管急停"| SW
    SW --> KIN["kinematics_node\n(v, omega) -> 左右轮占空比"]
    KIN --> WHL["wheels_driver_node\n电机驱动"]
    NODE -.->|"JSON 实时遥测"| DBG["~debug_state\n(v, omega, risk, infer_ms)"]
```

### 已验证的推理节点文件清单
- [Dockerfile](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/Dockerfile)：基于官方 `duckietown/dt-ros-commons:daffy-${ARCH}`（支持 `amd64` / `arm64v8` / `arm32v7`）。
- [risk_tdmpc2_node.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/packages/risk_tdmpc2_driver/src/risk_tdmpc2_node.py)：`DTROS` 推理主节点，具备 **双模式推理**（`mppi` 与 `policy`）、**纯 OpenCV/PIL JPEG 解码**（规避 Python3 `cv_bridge` ABI 报错）、**斜率限幅平滑**、**红线 2s 停稳状态机**、**0.5s 图像断流看门狗急刹**与**关机自动发零速**。
- [risk_tdmpc2_driver.launch](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/packages/risk_tdmpc2_driver/launch/risk_tdmpc2_driver.launch)：暴露全部安全参数（`max_v_phys`、`inference_mode`、`mppi_samples`、`force_stop_at_red_line`、`crop_top_ratio` 等）。
- [build_and_run.sh](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/build_and_run.sh)：一键构建与运行脚本（支持 WiFi 笔记本卸载、ARM64 交叉编译、板载运行）。
- [test_node_offline.py](file:///Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy/test_node_offline.py)：离线回归测试（已用真实 Stage 4 权重验证通过）。

### 实测控制周期耗时（2.93M 参数，15 Hz 周期上限 = `66.7 ms`）

| 推理模式 | 参数配置 | 硬件 | 实测单步耗时 | 等效最高频率 | 推荐场景 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`mppi` (`84×84`)** | `N=64, H=5, J=2` (`2.93M`) | CPU (M4 / 笔记本 / Orin) | **20.54 ms** | **48.7 Hz** (`3.2×` 实时) | WiFi 笔记本卸载 / Jetson Orin |
| **`policy` (`84×84`)** | 确定性先验 $\pi_\theta(z)$ (`2.93M`) | 纯 CPU (树莓派 / Jetson Nano) | **1.06 ms** | **942.4 Hz** (`62×` 实时) | 树莓派 / Jetson Nano 板载部署 |
| **`mppi` (`v8.0 128×128`)** | `N=64, H=5, J=2` (`3.39M`) | CPU (M4 / 笔记本 / Orin) | **64.63 ms** | **15.5 Hz** (`1.03×` 实时) | 高清巡航 / `udem1` 红线多图 |
| **`policy` (`v8.0 128×128`)** | 确定性先验 $\pi_\theta(z)$ (`3.39M`) | 纯 CPU (笔记本 / 板载) | **4.76 ms** | **210.1 Hz** (`14×` 实时) | **推荐**：高清移位绕障 + 多图 + 2s 红线 |

---

## 三、Duckiebot 真机分步部署指南

> [!IMPORTANT]
> **安全第一**：本节点默认发布至 `/<veh>/lane_controller_node/car_cmd`，完整保留 Duckiebot 原生 `fsm_node` + `car_cmd_switch_node` 仲裁机制！上车测试前请始终打开 `dts duckiebot keyboard_control <DUCKIEBOT_NAME>`：**按 `a` 进入自动驾驶模式，任何异常瞬间按 `s` 立即急停接管**。

### Step 0：真机上电前必做标定（首次部署）

如果小车尚未标定，请先在 Duckietown Shell (`dts`) 中完成三项基础标定（否则物理单位 `v, omega` 会有明显左右偏航）：

```bash
# 1. 相机内参标定（畸变矫正）
dts calibrate_intrinsics <DUCKIEBOT_NAME>

# 2. 相机外参标定（地面单应性）
dts calibrate_extrinsics <DUCKIEBOT_NAME>

# 3. 轮子直线增益与偏置标定（确保发 omega=0 时小车走直线！）
dts duckiebot calibrate_wheels <DUCKIEBOT_NAME>
```

---

### 方案 A（强烈推荐首次实测）：笔记本 / Mac WiFi 卸载部署

**优势**：无需在 Duckiebot 上漫长编译 PyTorch，零占用板载 CPU/内存，笔记本 CPU 即可满帧运行完整 **Risk-Aware MPPI（48.7 Hz）**，且调试参数/切换权重只需几秒！

1. 确保笔记本与 Duckiebot 连在同一局域网 WiFi，测试连通性：
   ```bash
   ping -c 3 <DUCKIEBOT_NAME>.local
   ```
2. 确认 Duckiebot 基础驱动栈（`dt-duckiebot-interface` 与 `dt-car-interface`）已在车上运行（开机默认自启，可在 `http://<DUCKIEBOT_NAME>.local` Dashboard 确认 `camera_node`、`kinematics_node`、`wheels_driver_node` 为 Running）。
3. 在项目目录运行一键卸载启动脚本（默认安全限速 `MAX_V_PHYS=0.30 m/s`）：
   ```bash
   cd /Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy

   # 运行 Stage 4（动态绕障+域随机化）完整 MPPI：
   ./build_and_run.sh offload <DUCKIEBOT_NAME> stage4 mppi

   # 若需在带红线十字路口赛道跑 Stage 3（2秒停稳）：
   ./build_and_run.sh offload <DUCKIEBOT_NAME> stage3 mppi
   ```
4. 打开另一个终端启动遥控急停监控器：
   ```bash
   dts duckiebot keyboard_control <DUCKIEBOT_NAME>
   # 按 'a' 开启自动驾驶（fsm 切换到 LANE_FOLLOWING）
   # 按 's' 随时一键急停并切回手动模式！
   ```

---

### 方案 B：Duckiebot 板载 Docker 部署（DB21M Jetson Nano / Orin Nano / RPi4 64-bit）

适合脱离笔记本独立运行（如赛道竞赛 / 演示）：

1. **在开发机上交叉编译 `linux/arm64` 镜像**：
   ```bash
   cd /Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2/deploy_ros1_daffy
   ./build_and_run.sh build-arm64
   ```
2. **通过 SSH 推送镜像与权重文件到 Duckiebot**：
   ```bash
   # 传输 Docker 镜像
   docker save risk-tdmpc2-daffy:arm64v8 | gzip | ssh duckie@<DUCKIEBOT_NAME>.local 'gunzip | docker load'

   # 传输最优权重（例如 Stage 4 best.pt）
   ssh duckie@<DUCKIEBOT_NAME>.local 'mkdir -p ~/weights'
   scp ../runs/v41_l4/stage4/best.pt duckie@<DUCKIEBOT_NAME>.local:~/weights/stage4_best.pt
   ```
3. **SSH 登录 Duckiebot 启动板载容器**：
   - **Raspberry Pi 4 / Jetson Nano（无 L4T CUDA 轮子）**：推荐使用 **`policy` 极速模式**（CPU 仅 ~1–4 ms，轻松跑满 15 Hz）：
     ```bash
     docker run --rm -it --name risk-tdmpc2-onboard --network host \
       -e ROS_MASTER_URI=http://localhost:11311 \
       -e VEHICLE_NAME=<DUCKIEBOT_NAME> \
       -e INFERENCE_MODE=policy \
       -e MAX_V_PHYS=0.30 \
       -e MAX_OMEGA_PHYS=4.5 \
       -v ~/weights/stage4_best.pt:/weights/model.pt:ro \
       risk-tdmpc2-daffy:arm64v8
     ```
   - **Jetson Orin Nano / Jetson Nano (GPU)**：在 `Dockerfile` 中替换为 NVIDIA L4T PyTorch wheel，并添加 `--runtime nvidia -e DEVICE=cuda -e INFERENCE_MODE=mppi` 即可在板载 GPU 上全速运行 Risk-Aware MPPI！

---

### Step 3：上地试跑前的话题与延迟自检

在按下 `a` 让车轮转动之前，先架空车轮（或停在手动模式），在容器内或 ROS 终端验证：

```bash
# 1. 确认相机帧率正常 (>= 15 Hz)
rostopic hz /<DUCKIEBOT_NAME>/camera_node/image/compressed

# 2. 确认推理节点稳定输出 15 Hz 控制量
rostopic hz /<DUCKIEBOT_NAME>/lane_controller_node/car_cmd

# 3. 实时观察推理耗时、预测风险、红线像素占比与控制输出
rostopic echo /<DUCKIEBOT_NAME>/risk_tdmpc2_driver_node/debug_state
```

预期遥测输出示例：
```json
{"step": 120, "mode": "mppi", "v_norm": 0.86, "omega_norm": -0.14, "v_phys": 0.258, "omega_phys": -0.63, "risk": 0.012, "safe_frac": 1.0, "red_ratio": 0.002, "stop_timer": 0, "stop_done": false, "infer_ms": 20.4}
```

---

## 四、Sim-to-Real 迁移调参 Checklist（实车最常见问题速查）

| 真机现象 | 根因分析 | 一键调节参数（`docker run -e ...`） |
| :--- | :--- | :--- |
| **首次下地车速偏快、弯道易冲出** | 仿真摩擦与实车地垫差异，训练上限为 `0.50 m/s` | 首次试跑固定 `-e MAX_V_PHYS=0.25`（熟悉后再逐步升至 `0.35–0.45`） |
| **相机仰角偏高，画面上方墙面/杂物过多** | 实车镜头支架角度与仿真 15° 俯角不完全一致 | 设置 `-e CROP_TOP_RATIO=0.10` ~ `0.20` 裁掉顶部干扰背景 |
| **室内灯光下红线不触发或误触发停车** | 实车室内色温导致红线 RGB 通道比值偏低或偏高 | 先看 `debug_state` 里的 `red_ratio` 实测值，调节 `-e RED_RATIO_THRESH=0.06`（更灵敏）或 `0.14`（防误触） |
| **使用 Stage 4 绕障权重但赛道同时有红线** | Stage 4 专注动态障碍+DR（无红线训练） | 开启确定性红线护盾 `-e FORCE_STOP_AT_RED_LINE=true` 即可兼得绕障 + 2.0s 红线停稳 |
| **只开基础驱动未跑 `dt-core` FSM** | 没有 `car_cmd_switch_node` 转发 `lane_controller_node/car_cmd` | 直发给底盘切换节点：`-e CMD_TOPIC=/<DUCKIEBOT_NAME>/car_cmd_switch_node/cmd`（注意此时需随时 `Ctrl+C` 急停） |
| **进阶：极低成本实车域适应（ReDRAW 思路）** | 地面反光、真实轮速死区导致世界模型一步预测有残差 | 手动遥控录制 3–5 分钟实车 `rosbag`（`camera/compressed` + `car_cmd`），冻结 CNN 底层仅用低学习率 `lr=5e-5` 微调 `dynamics_ensemble` 与 `policy` 500 步即可显著消除 Sim-to-Real 漂移 |
