# Risk-Aware TD-MPC2 for Duckietown (`daffy`)

面向资源受限单目小车（Duckiebot `daffy` / ROS1 Noetic）的**风险感知隐式世界模型与模型预测控制（Risk-Aware Latent World-Model MPC）**系统，集成 **4 阶段课程学习、危险场景采样与风险估计、`128×128` 高清视觉输入、双分辨率 `tag36h11` AprilTag 路标识别（552 条官方编码表 + 3D PnP 测距 + RGB LED 灯光反馈）与端侧/卸载双模式 ROS1 Docker 部署**。

---

## 核心特性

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
├── weights/                 # 精简推理权重（去除优化器缓存，约 22–26 MB/个，开箱即用）
├── figures/                 # 历史实验图表（300 DPI PNG + 矢量 PDF，fig1–fig4）
├── showcase_videos/         # 精选双视角仿真视频（第一视角标注 + 俯视图）
├── docs/                    # 架构设计文档与完整实验/部署报告
├── train.py                 # 主训练与评估入口
└── colab_quickstart.ipynb   # Google Colab GPU 早期训练 Notebook
```

---

## 六图闭环仿真与复核

原版 v8.2 在固定障碍和 AprilTag 联合测试中，Policy 与 MPPI 均通过 **3/18 局**。两种模式在 Montreal 各通过 1/3，在 ETH_large 各通过 2/3，在另外四图均为 0/3。4way 上 MPPI 三局都绕行满一圈且无碰撞或越界，同时三局都触发了红线违规标记。精选视频只展示单局行为。

修复后的 ObsTag-v2 首轮单起点配对试跑中，原版 v8.2 通过 4/12 局，小规模微调通过 1/12 局。小规模权重未替换发布模型。

![原版逐图结果](results/legacy/outcomes.png)

[逐局数据、方法、限制和复现步骤](docs/experiment_audit.md) · [历史版本与部署记录](docs/deployment_and_results.md) · [架构设计](docs/architecture_design.md)

图 1–4 展示早期版本。图 2、4 中的历史数值由人工摘录，图 3 是精选视频帧。修复后的 ObsTag-v2 使用独立判定，不能直接和旧协议相减。仓库中的三个发布权重均来自修复前。所有性能结论限于仿真或离线测试，实车端到端安全性未验证。

## 快速上手

### 1. 预训练权重选型（`weights/`）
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
python3 -m scripts.report_obstag results/legacy --plot
python3 train.py --mock --stage 2 --warmstart_steps 48 --batch_size 4 --pretrain_updates 2 --total_steps 8 --eval_every 0 --save_dir runs/mock
python3 -m scripts.demo_apriltag_closedloop
python3 -m scripts.eval_unseen_obs_apriltag --mode both --out_dir runs/v82_eval
bash scripts/run_repaired.sh runs/repaired/full
```
