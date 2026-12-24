# Risk-Aware TD-MPC2 for Duckietown · v10.0

**B+ route** 使用四帧 64×64 RGB 图像和四维状态，结合策略、共享几何头和 Pure Pursuit 循迹。路口控制和 STOP 处理使用当前观测，在线控制关闭 MPPI。完整 TD-MPC2 及早期版本的实验保留在仓库中。

[版本说明](docs/v10.0.md) · [下载权重与实机包](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/releases/tag/v10.0) · [架构图](docs/architecture/README.md) · [六页 PDF](output/pdf/duckietown-architecture.pdf) · [离线交互版](docs/architecture/index.html)

- **六图仿真**　[停车复评](docs/stop_control.md)中，参与调参的已知起点通过 257/270（95.19%），同图新起点通过 46/54（85.19%）。两组各有 2 局碰撞。
- **Duckiebot**　[独立 ROS1 入口](deploy_ros1_daffy/bplus/README.md)使用 [B_31 权重](weights/joint/B_31.pt)。板载相机推理已测 120 帧，尚未验证带动力行驶。
- **历史版本**　[原始 v8.2](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/tree/v8.2-original) · [上版 v9.0](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/tree/v9.0)

## 原版 TD-MPC2 与 ROS1 驱动

面向资源受限单目小车（Duckiebot `daffy` / ROS1 Noetic）的**风险感知隐式世界模型与模型预测控制（Risk-Aware Latent World-Model MPC）**系统，集成 **4 阶段课程学习、危险场景采样与风险估计、`128×128` 高清视觉输入、双分辨率 `tag36h11` AprilTag 路标识别（552 条官方编码表 + 3D PnP 测距 + RGB LED 灯光反馈）与端侧/卸载双模式 ROS1 Docker 部署**。

- **紧凑隐式世界模型 + 约束安全规划（`3.39M` 参数，Decoder-Free）**：
  - 4 帧堆叠 `128×128` RGB + 4 维本体/规则状态向量 → `256-D` SimNorm 潜空间表征；
  - 集成动力学网络（`M=3`）估计认识不确定性方差，联合 Reward/Q（101-bin 离散回归）、Cost/Conservative Cost-Q（拉格朗日对偶约束）与辅助几何/阻挡感知监督；
  - 可选择 MPPI 规划或直接执行策略先验。ROS 默认规划预算与仿真不同，离线推理时间不含整车通信延迟。
- **双分辨率 `tag36h11` AprilTag 路标感知与规则联动**（[perception/apriltag_signs.py](perception/apriltag_signs.py)）：
  - 原始高分辨率灰度图（`640×480` / `480×480`）直接喂给 `dt-apriltags` / OpenCV `DICT_APRILTAG_36h11`，同时以 `1:1` 中心裁剪缩放至 `128×128` 送入神经网络，彻底避免 `4:3 → 1:1` 水平畸变；
  - 内置官方 [configs/apriltagsDB.yaml](configs/apriltagsDB.yaml)（552 条 `daffy` 编码），支持 `stop`（RED LED + 2.0s 刹停）、`duck-crossing/yield`（YELLOW LED + 限速）、`4-way/T-intersection`（BLUE LED）、`oneway/no-turn`（GREEN 转向灯）与 `do-not-enter`（MAGENTA 急停）的 3D 测距与驾驶决策联动。
- **完整 ROS1 `daffy` 真机容器**（[deploy_ros1_daffy/](deploy_ros1_daffy/)）：
  - 保留原生 `fsm_node` + `car_cmd_switch_node` 急停仲裁（`a` 自动驾驶 / `s` 急停）；
  - 具备斜率限幅、红线 2.0s 状态机、0.5s 断流看门狗急刹、`LEDPattern` 发布与实时标注图流 `~debug_image/compressed`。

---

## 仓库目录结构

```text
duckietown-risk-tdmpc2/
├── models/                  # Risk-Aware TD-MPC2 隐式世界模型、拉格朗日对偶更新与 Risk-Filtered MPPI
├── envs/                    # gym-duckietown (daffy) 风险封装、路沿预测惩罚、红线 2.0s 状态机与 S 曲线专家
├── buffers/                 # Hazard-Prioritized Sequence Replay Buffer (危险优先序列采样)
├── perception/              # tag36h11 AprilTag 检测、3D IPPE-Square PnP 测距、LED 与规则仲裁器
├── configs/                 # default.yaml / v8_hires.yaml / v81_mppi.yaml / v82_overlay.yaml / apriltagsDB.yaml
├── deploy_ros1_daffy/       # Duckietown daffy (ROS1 Noetic) 多架构 Dockerfile、Catkin 功能包与离线单元测试
├── scripts/                 # v8.1 Q/cost 补训、v8.2 Colab L4 多路口叠障微调、多图/动态/AprilTag 评测与绘图脚本
├── weights/                 # 原版推理权重、冻结编码器实验和 joint/ 下的 A–D 组权重
├── figures/                 # 历史实验图表（300 DPI PNG + 矢量 PDF，fig1–fig4）
├── showcase_videos/         # 精选双视角仿真视频（第一视角标注 + 俯视图）
├── docs/                    # 架构设计文档与完整实验/部署报告
├── train.py                 # 主训练与评估入口
└── colab_quickstart.ipynb   # Google Colab GPU 早期训练 Notebook
```

---

## 六图闭环仿真与复核

### B+ 的停车控制与逐帧复评

[实验报告](docs/stop_control.md) · [逐局变化](results/stop/changes.csv) · [图表](results/stop/comparison.pdf) · [逐次 STOP 审计](results/stop/stops.csv)

在宽幅相机与路口控制上增加按车道归属触发的 STOP、驶离判断、红线提前减速和斜向起步校正。沿用三组 B+ 权重和原有时限。已知起点从 242/270 提高至 257/270（95.19%），碰撞从 3 局降至 2 局。独立新起点从 43/54 提高至 46/54（85.19%），碰撞仍为 2 局。两批新版均未观察到红线违规。95% 只在参与调参的已知组达到。

### B+ 的 STOP 识别与路口绕障

[实验报告与复现](docs/bplus.md) · [逐局变化](results/bplus/changes.csv) · [图表](results/bplus/comparison.pdf)

固定 B+ 权重，关闭 MPPI，使用模拟器宽幅画面补检 STOP，并在左转时限制绕障偏移。原起点通过 147/162，原版为 124/162。新增起点通过 95/108，原版为 85/108。两批共 270 对试验，碰撞从 4 局降至 3 局，越界从 9 局降至 0 局。原起点多了 1 局红线违规。完整方案需要约 133° 水平视野，实车尚未验证。单独在原相机下使用路口控制，`udem1_empty` 通过 21/27，原版为 15/27。

### 几何监督、世界模型与在线 MPPI 的五组消融

[实验报告与复现](docs/geometry_world.md) · [指标和图表](results/joint/) · [12 份新训练权重](weights/joint/)

六图配对仿真中，关闭 MPPI 后，基础策略、几何监督、世界模型、联合训练的成功率分别为 38.27%、61.73%、45.06%、60.49%。联合训练相对单独几何监督没有稳定增益。补充实验将共享几何头接入 Pure Pursuit，几何监督组通过 124/162，碰撞 1/162，单线程模型推理中位数为 1.395 ms。结果仅适用于本轮 64×64 离线训练和模拟器配置。

### 冻结编码器和 AprilTag 停车实验

[报告与复现](docs/frozen_and_signs.md) · [表格与图](results/probes/) · [新 Actor 权重](weights/frozen/)

关闭 LanePreview 和 MPPI 后，固定回放世界模型预训练组的新 Actor 转向模仿误差降低 6.4%，闭环通过 8/162，对照组为 3/162。道路几何读出和安全表现没有一致优势。

另在 v9 Policy + LanePreview 上复测停车。原 54 个起点通过 42 局，修正标定后通过 44 局，加入额外 120° STOP 画面后通过 50 局。36 个新起点上原方案通过 31 局，含额外视野的方案通过 32 局。两批均未增加碰撞，实车默认配置保持原样。

### 世界模型、MPPI 和 LanePreview 消融

[完整报告与复现方法](docs/ablation.md) · [逐局记录](results/ablation/episodes.csv) · [配对差值](results/ablation/contrasts.csv) · [12 份新训练的推理权重](weights/ablation/)

在共享交通规则的 54 个固定起点上，**LanePreview 配合绕障与纯追踪通过 41 局，加入 v9 Policy 通过 42 局，改用 MPPI 通过 39 局**。关闭预瞄控制时，Policy 和 MPPI 分别通过 17 和 12 局。主要收益来自预瞄控制组合。另用 3 个种子从零训练，在固定回放和有限预算下未观察到世界模型训练的通过率收益。本次共 1,566 局，各组重复使用同一批起点。

### 车道恢复与绕障优化

新增 64 × 64 视觉预瞄网络，配合冻结的上轮候选模型、前视转向和转向受限时的减速。**108 对仿真比较中，通过率由 19.4% 升至 75.0%，碰撞从 30 局降到 1 局，越界或航向超限从 51 局降到 5 局。** 共 54 个地图与起点组合，两种模式共用起点。前两组用于问题分析，最终方案在三组上均完整运行。小环道有明显的方向性停车失败。结果仅限这六张地图的固定场景，实车默认配置保持原样。

![车道恢复配对结果](results/lane/pooled/comparison.png)

[诊断、训练与复现](docs/lane_recovery.md) · [108 对逐局比较](results/lane/pooled/pairs.csv) · [分地图结果](results/lane/pooled/summary.csv) · [预瞄权重](weights/lane_preview_64.pt)

### 上一轮 TD-MPC2 微调

2026-12-22 完成从 v8.1 出发的 4,400 次更新。以发布的 v8.2 为基线，在同一套 ObsTag-v2 评估中运行 72 局，覆盖六张地图、两种控制模式和三个起点种子。36 对初始位姿均匹配。

**完整微调通过 6/36 局，原版通过 4/36 局。** 碰撞从 22 局降至 9 局，越界或逆行从 8 局增至 18 局。两组在城镇均为 0/12。候选模型保留用于研究，不更改默认部署权重。

![完整配对结果](results/full/comparison.png)

[逐对结果](results/full/pairs.csv) · [训练曲线](results/full/training.png) · [候选推理权重](weights/obstag_v2_candidate_128.pt)

[逐局数据、方法、限制和复现步骤](docs/experiment_audit.md) · [历史版本与部署记录](docs/deployment_and_results.md) · [架构设计](docs/architecture_design.md)

图 1–4 展示早期版本。图 2、4 中的历史数值由人工摘录，图 3 是精选视频帧。修复后的 ObsTag-v2 使用独立判定，不能直接和旧协议相减。原有三个发布权重保持不变。所有性能结论限于仿真或离线测试，实车端到端安全性未验证。

## 快速上手

v10.0 请先查看 [B+ 离线复核与打包说明](docs/v10.0.md)和 [Duckiebot 运行说明](deploy_ros1_daffy/bplus/README.md)。以下为早期版本的训练与部署入口，原版节点不能直接加载 B+ 权重。

### 1. 预训练权重选型（`weights/`）
- `weights/lane_preview_64.pt` 与 `weights/obstag_v2_candidate_128.pt` 组合使用。仿真评估指定 `--ckpt weights/obstag_v2_candidate_128.pt --preview weights/lane_preview_64.pt --turn-brake`。
- `weights/v82_hires_overlay_128.pt`（历史基线）：`128×128`，在 udem1_empty、4way、loop_empty、ETHZ_loop 和 zigzag_dists 上微调；
- `weights/v81_hires_mppi_128.pt`：`128×128`，Q/cost 反事实补训版，用作修复后微调的起点；
- `weights/stage4_v63_smooth_84.pt`：`84×84` 轻量化平滑版，适合树莓派等极低算力板卡。

### 2. ROS1 `daffy` 真机部署（端侧 & WiFi 卸载双模式）

```bash
cd deploy_ros1_daffy

# 方案 A：端侧交叉编译并在 Duckiebot (Jetson Nano / Orin Nano / RPi4-64) 上本地运行（需在目标硬件验证）
./build_and_run.sh build-arm64
./build_and_run.sh run-onboard <DUCKIEBOT_NAME> v82 policy   # 树莓派 / Nano CPU 推荐 policy；Jetson GPU 可选 mppi

# 方案 B：笔记本 WiFi 卸载调试（实时看 ~debug_image/compressed 标注画面）
./build_and_run.sh offload <DUCKIEBOT_NAME> v82 mppi

# 离线单元测试（验证模型推理延迟、tag36h11 4类路标解码/测距/LED、2s 红线与断流急刹）
python3 test_node_offline.py
```

### 3. 训练、评测和复核

在仓库根目录运行。真实仿真需要 gym-duckietown daffy 及可用的 OpenGL 显示。完整脚本可自行启动 Xvfb。重复运行请提供新的输出目录。

```bash
python3 -m unittest discover -s tests
python3 -m scripts.plot_paired results/full
python3 -m scripts.report_obstag results/legacy --plot
python3 train.py --mock --stage 2 --warmstart_steps 48 --batch_size 4 --pretrain_updates 2 --total_steps 8 --eval_every 0 --save_dir runs/mock
python3 -m scripts.demo_apriltag_closedloop
python3 -m scripts.eval_unseen_obs_apriltag --mode both --out_dir runs/v82_eval
bash scripts/run_repaired.sh runs/repaired/repeat
```
