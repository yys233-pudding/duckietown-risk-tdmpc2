# Risk-Aware TD-MPC2 for Duckietown (`daffy`)

面向资源受限单目小车（Duckiebot `daffy` / ROS1 Noetic）的**风险感知隐式世界模型与模型预测控制（Risk-Aware Latent World-Model MPC）**系统，集成 **4 阶段课程学习、反事实碰撞/违规风险校准、`128×128` 高清视觉输入、双分辨率 `tag36h11` AprilTag 路标识别（552 条官方编码表 + 3D PnP 测距 + RGB LED 灯光反馈）与端侧/卸载双模式 ROS1 Docker 部署**。

---

## 核心特性

- **紧凑隐式世界模型 + 约束安全规划（`3.39M` 参数，Decoder-Free）**：
  - 4 帧堆叠 `128×128` RGB + 4 维本体/规则状态向量 → `256-D` SimNorm 潜空间表征；
  - 集成动力学网络（`M=3`）估计认识不确定性方差，联合 Reward/Q（101-bin 离散回归）、Cost/Conservative Cost-Q（拉格朗日对偶约束）与辅助几何/阻挡感知监督；
  - 支持 **Risk-Aware MPPI**（`mppi` 模式：纯 CPU `29.2 ms / 34.3 Hz`）与蒸馏安全策略先验 **$\pi_\theta(z)$**（`policy` 模式：纯 CPU `5.5 ms / 181.2 Hz`）一键切换。
- **双分辨率 `tag36h11` AprilTag 路标感知与规则联动**（[perception/apriltag_signs.py](perception/apriltag_signs.py)）：
  - 原始高分辨率灰度图（`640×480` / `480×480`）直接喂给 `dt-apriltags` / OpenCV `DICT_APRILTAG_36h11`（单帧 `1.3–3.0 ms`），同时以 `1:1` 中心裁剪缩放至 `128×128` 送入神经网络，彻底避免 `4:3 → 1:1` 水平畸变；
  - 内置官方 [configs/apriltagsDB.yaml](configs/apriltagsDB.yaml)（552 条 `daffy` 编码），支持 `stop`（RED LED + 2.0s 刹停）、`duck-crossing/yield`（YELLOW LED + 限速）、`4-way/T-intersection`（BLUE LED）、`oneway/no-turn`（GREEN 转向灯）与 `do-not-enter`（MAGENTA 急停）的 3D 测距与驾驶决策联动。
- **完整 ROS1 `daffy` 真机容器**（[deploy_ros1_daffy/](deploy_ros1_daffy/)）：
  - 保留原生 `fsm_node` + `car_cmd_switch_node` 急停仲裁（`a` 自动驾驶 / `s` 急停）；
  - 具备斜率限幅、红线 2.0s 状态机、0.5s 断流看门狗急刹、`LEDPattern` 发布与实时标注图流 `~debug_image/compressed`。

---

## 仓库目录结构

```text
duckietown-risk-tdmpc2/
├── models/                  # Risk-Aware TD-MPC2 隐式世界模型、拉格朗日对偶更新与 Risk-Filtered MPPI
├── envs/                    # gym-duckietown (daffy) 风险封装、CBF 路沿护墙、红线 2.0s 状态机与 S 曲线专家
├── buffers/                 # Hazard-Prioritized Sequence Replay Buffer (危险优先序列采样)
├── perception/              # tag36h11 AprilTag 检测、3D IPPE-Square PnP 测距、LED 与规则仲裁器
├── configs/                 # default.yaml / v8_hires.yaml / v81_mppi.yaml / v82_overlay.yaml / apriltagsDB.yaml
├── deploy_ros1_daffy/       # Duckietown daffy (ROS1 Noetic) 多架构 Dockerfile、Catkin 功能包与离线单元测试
├── scripts/                 # v8.1 Q/cost 补训、v8.2 Colab L4 多路口叠障微调、多图/动态/AprilTag 评测与绘图脚本
├── weights/                 # 精简推理权重（去除优化器缓存，约 22–26 MB/个，开箱即用）
├── figures/                 # 论文级实验图表（300 DPI PNG + 矢量 PDF，fig1–fig4）
├── showcase_videos/         # 已逐帧抽检的双视角闭环实录视频（第一视角标注 + 俯视图）
├── docs/                    # 架构设计文档与完整实验/部署报告
├── train.py                 # 主训练与评估入口
└── colab_quickstart.ipynb   # Google Colab GPU 一键训练 Notebook
```

---

## 核心实验结果摘要

### 1. 论文级训练曲线、消融与三维度泛化图

![Four-Stage Curriculum Learning Dynamics](figures/fig1_training_curves.png)
![Quantitative Benchmark & Ablation](figures/fig2_benchmark_and_ablation.png)
![Qualitative Closed-Loop Filmstrip](figures/fig3_qualitative_filmstrip.png)
![Smoothness & Zero-Shot Generalization](figures/fig4_smoothness_and_generalization.png)

### 2. 多张严格未见图 + 障碍物 + 3D `tag36h11` 路标 + 红线城镇实测（`v8.1` / `v8.2` `128×128`）

| 测试地图（是否训练未见） | 场景要素 | 最佳整圈实测（零碰撞、零压线） | 展示视频 |
| :--- | :--- | :--- | :--- |
| **`Montreal_loop`**（严格未见） | 4 障碍 + 4 种 3D 路标（`1/6/8/95`） | `v8.2 MPPI`: **`1.61` 圈 (`15.8m`)**、`6` 超车、`4/4` 路标 + 2s 停稳、`off=0%` | [v82_mppi_unseen_Montreal_obstag.mp4](showcase_videos/v82_mppi_unseen_Montreal_obstag.mp4) |
| **`ETH_large_loop`**（严格未见） | 2 障碍 + 3 种 3D 路标（`1/8/95`） | `v8.2 MPPI & Policy`: **`succ=66.7%` (2/3)**、**`1.80` 圈 (`14.3m`)**、`2` 超车、`2×` 2s 停稳 | [v82_mppi_unseen_ETH_large_obstag.mp4](showcase_videos/v82_mppi_unseen_ETH_large_obstag.mp4) |
| **`small_loop` / `Caltech_loop01`**（严格未见） | 2 障碍 + 2 种 3D 路标 | `v8.1 Policy`: **`1.95 / 1.97` 圈**、`3–4` 超车、`2×` 2s 停稳、`off=0%` | 见 [docs/deployment_and_results.md](docs/deployment_and_results.md) |
| **`4way`**（红线多路口城镇） | 地面红线 + 2 障碍 + 3 种 3D 路标 | `v8.2 MPPI`: **3/3 局全跑满 `1.34–1.42` 圈 (`12.4m`)**、`coll=0%`、`off=0%`、均连停 `4.33` 红线 + `1.67` Stop 牌 | [v82_mppi_4way_redline_obstag.mp4](showcase_videos/v82_mppi_4way_redline_obstag.mp4) |
| **`udem1_empty`**（红线多弯城镇） | 地面红线 + 3 障碍 + 3 种 3D 路标 | `v8.2 Policy`: **`coll=0%`**、最高 **`11.9m`**、`2` 超车、连停 `4` 次满 2.0s 红线 | [v82_policy_udem1_redline_obstag.mp4](showcase_videos/v82_policy_udem1_redline_obstag.mp4) |
| **`loop_empty`（移位 1.5× 高速动态）** | 移位新坐标 + `0.24 m/s` 动态障碍 | `v8.1 MPPI`: **`max 1.36` 圈 (`9.8m`)**（均距较纯先验提升 **3.5×**） | [v81_mppi_shifted_fast_dyn024.mp4](showcase_videos/v81_mppi_shifted_fast_dyn024.mp4) |
| **`loop_empty`（4 类 3D AprilTag 闭环）** | 4 种真实 3D `tag36h11` 路标 + 障碍 | `v8.1 MPPI`: **`1.48` 圈 (`14.5m`)**、`4/4` 路标全检出（`2.98 ms`）、`2×` 2s 停稳 + 绕障 | [v81_mppi_apriltag_demo.mp4](showcase_videos/v81_mppi_apriltag_demo.mp4) |

> 完整消融实验、各版本权重演进（`v6.1 → v8.2`）与真机 Sim-to-Real 调参指南详见 [docs/deployment_and_results.md](docs/deployment_and_results.md) 与 [docs/architecture_design.md](docs/architecture_design.md)。

---

## 快速上手

### 1. 预训练权重选型（`weights/`）
- `weights/v82_hires_overlay_128.pt`（**默认推荐**）：`128×128`，针对多路口红线叠障（`4way / udem1`）与大环道未见图（`Montreal / ETH_large`）定向强化；
- `weights/v81_hires_mppi_128.pt`：`128×128`，Q/cost 反事实补训版，在高速动态障碍与极限微环道（`small_loop / Caltech`）表现优异；
- `weights/stage4_v63_smooth_84.pt`：`84×84` 轻量化平滑版，适合树莓派等极低算力板卡。

### 2. ROS1 `daffy` 真机部署（端侧 & WiFi 卸载双模式）

```bash
cd deploy_ros1_daffy

# 方案 A：端侧交叉编译并在 Duckiebot (Jetson Nano / Orin Nano / RPi4-64) 上本地运行（推荐正式演示，零网络延迟）
./build_and_run.sh build-arm64
./build_and_run.sh run-onboard <DUCKIEBOT_NAME> v82 policy   # 树莓派 / Nano CPU 推荐 policy；Jetson GPU 可选 mppi

# 方案 B：笔记本 WiFi 卸载调试（实时看 ~debug_image/compressed 标注画面）
./build_and_run.sh offload <DUCKIEBOT_NAME> v82 mppi

# 离线单元测试（验证模型推理延迟、tag36h11 4类路标解码/测距/LED、2s 红线与断流急刹）
python3 test_node_offline.py
```

### 3. 仿真训练与评测

```bash
# 快速纯 NumPy Mock 冒烟测试（无需 OpenGL）
python3 train.py --mock --stage 2 --total_steps 500

# 真实 gym-duckietown (daffy) 3D AprilTag + 障碍物闭环演示
python3 scripts/demo_apriltag_closedloop.py

# 6 图联合泛化评测（4 张严格未见图 + udem1 / 4way 红线叠障）
python3 scripts/eval_unseen_obs_apriltag.py --ckpt weights/v82_hires_overlay_128.pt --cfg configs/v82_overlay.yaml --mode both
```
