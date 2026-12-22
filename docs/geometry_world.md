# 几何监督能否让世界模型在关闭 MPPI 时提高成功率？

在本次六图仿真中，联合训练 D 的成功率比基础组 A 高 **22.22 个百分点**，每 162 局多通过 36 局，少碰撞 36 局。只加几何监督的 B 已经达到相近表现。D 相比 B 少通过 2 局，多碰撞 3 局，未观察到稳定的额外收益。

![六图成功率、碰撞率和单线程推理耗时](../results/joint/comparison.png)

[矢量图](../results/joint/comparison.pdf) · [汇总](../results/joint/summary.csv) · [配对差值与区间](../results/joint/contrasts.csv) · [分地图](../results/joint/by_map.csv) · [分训练种子](../results/joint/by_seed.csv) · [逐局记录](../results/joint/episodes.csv)

## 五组主实验

A–D 的推理路径相同，编码器和确定性 Actor 直接输出速度与转向。几何监督和世界模型预测只在训练时参与。E 使用 D 的同一份权重，开启在线 MPPI。所有组保留相同的路牌仲裁、转向限速与红线制动。

| 组 | 训练或控制条件 | 通过 | 成功率 | 碰撞 | 碰撞率 | 越界 | 推理 P50 / P95（ms） |
|---|---|---:|---:|---:|---:|---:|---:|
| A | 基础策略 | 62/162 | 38.27% | 70 | 43.21% | 11 | 1.305 / 1.396 |
| B | A + 当前几何监督 | 100/162 | 61.73% | 31 | 19.14% | 6 | 1.297 / 1.335 |
| C | A + 世界模型 | 73/162 | 45.06% | 59 | 36.42% | 10 | 1.295 / 1.363 |
| D | 当前几何 + 世界模型 + 未来几何 | 98/162 | 60.49% | 34 | 20.99% | 5 | 1.298 / 1.339 |
| E | D 开启 MPPI | 17/162 | 10.49% | 106 | 65.43% | 33 | 152.907 / 184.435 |

- **几何监督**在没有世界模型时带来 +23.46 个百分点的成功率变化，配对 95% 区间为 [+17.90, +29.01]。在有世界模型时加入当前和未来几何监督，变化为 +15.43 [+8.02, +23.46]。
- **世界模型**从 A 到 C 提高 6.79 个百分点 [+1.24, +12.35]。从 B 到 D 加入世界模型和未来几何后，成功率变化为 −1.23 [−4.94, +2.47]，碰撞率变化为 +1.85 [−1.23, +5.56]。三个种子分别少通过 5 局、多通过 2 局、多通过 1 局。四组成功率的交互项 (D−B)−(C−A) 为 −8.02 个百分点 [−14.81, −1.23]。这套损失组合没有显示正向协同。D 独有未来几何损失，五组无法单独估计这一项的贡献。
- **MPPI**从 D 到 E 有 4 局由失败转为通过，85 局由通过转为失败。每百米碰撞数从 1.95 增至 11.44。原规划器用 128 条候选轨迹、8 步预测、4 轮迭代，依据预测回报、风险及终值筛选动作，未另加显式几何代价。训练只展开 3 步，且 27,022 条训练转移只有 7 条带终止标志。长时预测误差和专家轨迹以外的动作覆盖值得检查，本实验没有分离这些因素。仿真逐步等待动作，不能用墙钟计时直接解释 E 的碰撞。

## 补充实验：将共享几何头接入控制

三组均复用上述训练权重。单次编码后，同时读出动作和当前的 12 维几何预测。Pure Pursuit 根据车道预瞄和障碍物信息计算曲率与绕行偏移，Actor 或 MPPI 参与速度选择，转向残差限于 ±0.072。没有额外加载独立 LanePreview 网络。这个比较同时改变了几何信息的使用与控制律。

| 组 | 通过 | 成功率 | 碰撞 | 碰撞率 | 越界 | 红线违规 | 推理 P50 / P95（ms） |
|---|---:|---:|---:|---:|---:|---:|---:|
| B+ | 124/162 | 76.54% | 1 | 0.62% | 6 | 3 | 1.395 / 1.447 |
| D+ | 126/162 | 77.78% | 2 | 1.23% | 6 | 1 | 1.417 / 2.203 |
| E+ | 128/162 | 79.01% | 3 | 1.85% | 9 | 0 | 152.215 / 156.546 |

若优先降低碰撞并保留低延迟，建议先验证 **B+**。D+ 比 B+ 多通过 2 局，少 2 局红线违规，多 1 局碰撞。成功率差的区间为 [−2.47, +4.94] 个百分点。E+ 比 D+ 多通过 2 局，区间为 [−1.85, +4.32]，多 1 局碰撞和 3 局越界。少量事件不足以确定安全性排名。

- D 到 D+ 通过率上升 17.28 个百分点，碰撞从 34 局降至 2 局。其中 `4way` 从 7/27 通过、17 局碰撞变成 23/27 通过、0 局碰撞。D+ 的 6 局越界都在 `udem1_empty`。
- D+ 的 36 局失败中有 17 局满足除 STOP 停车外的全部要求，分别来自 `Caltech_loop01` 9 局和 `small_loop` 8 局。这 17 局均无 STOP 检测帧，B+ 也有 18 局同类失败。应优先对照逐帧路牌投影与检测结果，区分视野、遮挡和漏检。计数不能直接当作修好识别后可增加的通过局数，停车也会改变后续轨迹。[逐局清单](../results/joint/tag_only_misses.csv)

## 数据、训练与统计口径

1. 用 [采集脚本](../scripts/collect_joint.py) 在五张训练图各重新收集 6,000 条转移。专家用模拟器几何真值驱动 Pure Pursuit，实际执行时加入动作扰动。各组共享专家动作、奖励、风险和观测。A、C 不读几何标签，仍然通过专家动作得到间接几何信息。每图最后三段轨迹留作验证，共 2,978 条转移，训练可用 26,790 个三步窗口。
2. [训练脚本](../scripts/train_joint.py) 从随机初始化训练 4 组 × 3 个种子（31、67、103）。同种子匹配初始权重和批次序列，每个模型固定 4,000 次更新，批量 32，取末次权重。输入为 4 帧 64×64 RGB 和 4 维状态，共享 256 维隐状态。共同损失为 25 倍专家模仿、0.1 倍风险正则策略损失及 0.25 倍 Q 和风险 Q 损失之和。B、D 监督车道偏移、航向、19/31/44 cm 预瞄点与切线、两侧占用和有障碍时的距离。C、D 训练三成员动力学集成的三步状态一致性、奖励与风险预测。D 再以 0.5 权重监督三个预测隐状态的几何读出。
3. [推理权重与训练记录](../weights/joint/) 的 JSON 含数据、初始化、采样顺序和文件摘要。权重按推理所需模块裁剪，C 只保存编码器和策略，D 保留 E 所需的规划模块。训练以脚本的损失和更新数为准，沿用基础配置中的在线课程字段不参与离线更新。[验证误差](../results/joint/training.csv)
4. [评估](../scripts/eval_joint.py) 使用固定静态障碍布局、原生 480×480 相机与 75° 标定。六图每图 9 个起点，三次训练重复，每组 162 局，主实验 810 局，补充 486 局。按 [ObsTag-v2](../scripts/benchmark_metrics.py) 需至少绕行一圈、通过一个障碍、完成一次 STOP 停车，城镇图还需完成红线停车，全程无碰撞、越界、红线违规及未完成的停车义务。碰撞率按发生碰撞的局数除以总局数计算。`4way` 和 `udem1_empty` 也用于训练。另四图上 B 通过 80/108，D 通过 77/108。
5. [配对分析](../scripts/report_joint.py) 核对 54 个起点与历史基准的初始位姿及每局通过判定。按地图分层重采样起点 10,000 次，每次保留同一起点全部训练种子和控制器，取百分位区间。区间以这批地图和模型为条件，不覆盖换地图或重新训练的全部变异。1,296 局复用了相同起点。与早期 128×128、独立 LanePreview 或广角实验的绝对值不宜直接比较。

## 延迟与复现

[独立计时](../scripts/latency_joint.py) 在 Apple M4 主机的 Linux ARM64 容器运行，PyTorch 2.5.1、CPU 单线程、批量 1。结束并行仿真后，打乱 24 个控制器与种子的组合，每个先预热 12 次，再用相同的 15 段验证轨迹各前 10 个观测栈计时，每组汇总 450 次。包含张量转换、编码、Actor 或 MPPI、可选几何头。不含摄像、缩放、AprilTag、Pure Pursuit、规则处理、通信和模拟器步进。E 和 E+ 全部超出 15 Hz 的 66.7 ms 单帧预算，其他组均未超出。A–D 路径相同，微小耗时差可视为计时波动。汇总的 parallel_control_ms 是并行仿真中包含感知和规则的每局控制中位数再取中位数。两种计时均不能代表实车端到端延迟。[逐帧计时](../results/joint/latency.csv) · [输入和计时摘要](../results/joint/latency.json)

在仓库根目录用项目 Python 环境复核随附权重、计时、起点和统计表，无需仿真器。

```bash
python -m unittest discover -s tests
python -m scripts.report_joint
python -m scripts.plot_joint
```

用随附权重重跑闭环需要本地 daffy 仿真镜像 `duckietown-daffy-m4:v6`、Xvfb 和 Docker。以下复用存档的独立计时，输出写入新目录。

```bash
bash scripts/run_joint.sh --weights weights/joint --out runs/replay-joint --resume
mkdir -p runs/tables
cp results/joint/inputs.npz results/joint/latency.csv results/joint/latency.json runs/tables/
python -m scripts.report_joint --source runs/replay-joint --folder runs/tables
python -m scripts.plot_joint runs/tables
```

从头训练需空的运行目录。原始回放和本地镜像未随仓库发布。第一段在已启动 Xvfb 的仿真环境运行，其后在主机 MPS 环境训练并启动闭环。跨设备训练可能产生数值差异。

```bash
for name in loop_empty ETHZ_loop zigzag_dists 4way udem1_empty; do
  python -m scripts.collect_joint "$name"
done
```

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m scripts.train_joint
bash scripts/run_joint.sh
python -m scripts.latency_joint --export --inputs runs/new/inputs.npz
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 -e OPENBLAS_NUM_THREADS=1 \
  duckietown-daffy-m4:v6 python -m scripts.latency_joint \
  --inputs runs/new/inputs.npz --output runs/new/latency.csv
python -m scripts.report_joint --source runs/joint/eval --weights runs/joint/weights --folder runs/new
python -m scripts.plot_joint runs/new
```
