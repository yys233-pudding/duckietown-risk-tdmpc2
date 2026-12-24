# 冻结编码器和 AprilTag 停车实验

两个实验分开控制变量。第一项评估编码器，关闭 LanePreview 和 MPPI，重训动作网络。第二项固定 v9 的 Policy、LanePreview、纯追踪与交通规则，只改 STOP 感知输入和标定。两项结论不能互相归因。

## 世界模型预训练带来了什么？

**新 Actor 更容易模仿专家动作，几何读出和闭环安全没有一致优势。** 对比重点为 `free` 和 `wm`。两者沿用[上次消融](ablation.md)的配对预训练，仅后者使用隐式动力学递推、一致性、即时奖励与风险预测。BC 和随机编码器用于判断是否确实有可迁移的信息。结果仅适用于这批从零、固定回放训练的权重，不能推算 v9 完整课程训练的反事实。

![冻结编码器的离线与闭环表现](../results/probes/frozen.png)

| 冻结编码器来源 | 速度 MAE | 转向 MAE | 横向 MAE (cm) | 航向 MAE (°) | 障碍纵向距离 MAE (cm) | 通过 | 碰撞 | 越界等 | 平均距离 (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 随机 | 0.03184 | 0.06388 | 3.46 | 7.08 | 45.17 | 0/162 | 1 | 161 | 0.42 |
| BC | 0.01905 | 0.05344 | 2.42 | 5.53 | 29.33 | 2/162 | 122 | 29 | 3.51 |
| 无世界模型 free | 0.02093 | 0.04880 | **2.00** | 4.83 | 26.24 | 3/162 | 137 | 6 | 4.59 |
| 有世界模型 wm | **0.01892** | **0.04566** | 2.06 | **4.82** | **25.77** | 8/162 | 138 | 9 | 4.45 |

- **动作模仿**。速度和转向都用归一化动作的平均绝对误差。相对于 free，wm 分别降低约 9.6% 和 6.4%。三个训练种子的转向误差都下降，绝对差均值为 −0.00314，按轨迹配对的 95% 区间为 [−0.00472, −0.00178]。
- **当前几何**。wm 相对 free 的横向误差增加 0.057 cm，航向误差减少 0.008°，障碍纵向距离误差减少 0.47 cm。后两项区间跨零。距离标签来自封装器中的 `block_fwd`，上限为 2 m，包含无阻挡时的封顶值。这里不衡量单独的障碍物检出率。
- **三步预测**。补充实验将冻结表征与已记录的连续三个动作拼接，用相同岭回归预测第三步后继的几何量。5,946 个测试窗口中，free 和 wm 分别得到横向 MAE 1.82 和 1.87 cm，航向 MAE 4.92° 和 4.93°，障碍距离 MAE 26.40 和 26.03 cm。仅用四维状态和动作的对照为 3.61 cm、7.24°、50.09 cm。这项测试衡量表征的线性可读性，未调用动力学网络，对未执行动作也没有真值。
- **闭环**。三个种子下，free 各通过 1 局，wm 通过 0、5、3 局。配对结果为 8 胜 3 负，净增 3.09 个百分点，按地图内起点配对的 95% 区间为 [0.00, 6.17]。两组通过率都很低且发生 137 和 138 局碰撞。随机组有 161 局因越界或航向超限结束，不能按碰撞总数判断安全性。

### 控制变量

在 3 个种子 31、67、103 下各比较四种编码器。对同一种子复用原始随机初始化，预训练组仅载入 Encoder。每组都丢弃旧 Actor，从同一个新初始化开始，用同一批 23,514 个专家标签、相同抽样顺序和转向加权 MSE 训练 2,000 步，批量 64，学习率 0.0002。只训练 Actor，冻结编码器采用评估模式且禁用梯度。训练后核验编码器指纹不变、Actor 指纹已变。没有按结果选种子。

在原有五张采集图上以新种子 18300–18304 生成 27 段新轨迹，每图 1,200 个转移。四组共用 6,000 个测试样本，测试样本没有参与训练或参数选择。按单个回合构造输入堆叠与预测窗口。用正则系数 1 的岭回归从 256 维隐状态读出几何。原始编码器看过训练用的回放内容，测试的是同类场景的迁移。闭环使用六图 ObsTag-v2、原 54 个起点与公共红线、限速、转向约束。各臂都与归档的初始位姿核对。

统计区间用 10,000 次配对 bootstrap。离线在地图内整段重采样轨迹并按样本计权，闭环在地图内重采样起点，保留每个起点的全部训练种子。区间不衡量训练新模型或换地图的变动。未做多重比较校正。

[各训练种子](../results/probes/probes_by_seed.csv) · [误差差值](../results/probes/probe_deltas.csv) · [三步预测记录](../results/probes/forecast.json) · [闭环逐局](../results/probes/frozen_episodes.csv) · [闭环配对](../results/probes/frozen_contrasts.csv) · [12 份推理权重和训练记录](../weights/frozen/)

## STOP 标签为什么没停车？

[逐帧审计](../scripts/sign_trials.py)重跑了原 54 局。基线的起点、步数、里程、转圈、超车、停车、检测帧数和通过判定均与上次 Policy + LanePreview 记录一致。原先 9 局已经完成行驶要求却没完成路标停车，原因分两类。

- **6 局没有完整标签入镜**。small_loop 和 Caltech_loop01 各有 783、1901、1983 三个起点。正面 STOP 标签的四个角同时落入 75° 原相机画面的帧数均为零。局部放大无法恢复画面之外的信息。
- **3 局能识别却没有触发**。4way 的 783、1942、2601 分别识别到 30、27、51 帧。最近估距 1.046、1.031、1.021 m，都超过原有 0.95 m 触发线。

下图为 small_loop 起点 783 的诊断试跑第 60 帧，同位置、同朝向的模拟器原始 RGB。右侧的正面 STOP 在扩展视野内。左图中的灰色背板属于另一方向，不能作为 STOP 指令。

| 原 75° 视野 | 补充 120° 视野 |
|---|---|
| ![前向相机](../results/probes/front75.png) | ![额外广角画面](../results/probes/wide120.png) |

### 处理方案

1. **相机标定**。480 × 480、垂直视场角 75° 对应焦距约 312.77 px。按 88 mm 牌宽和纹理中 184/256 的有效码宽计算，实际黑边方码边长为 63.25 mm。替换原 375 px 和 65 mm。修正作用于原相机的全部标签，限速、转向等路标的测距也会随之变化。
2. **局部重试**。原相机当前帧未读到 STOP 时，每三帧取第 64–271 行放大两倍再解码，换算局部内参并恢复原坐标。仅接纳解出的 STOP，补充检测要求同一来源同一 ID 在六帧内两次测距相差小于 0.25 m，且当前估距在触发距离内。原有前向解码仍沿用原仲裁。
3. **额外视野**。在上述重试时增加共光心、相同朝向的 480 × 480、120° 理想针孔渲染，只补 STOP。车道控制和 Policy 继续读取原 75° 画面。没有移动标牌、读取地图作控制或从原图合成视野。此组增加了视觉信息和计算开销，不能直接用原相机实现。实车需要另行验证镜头标定、畸变、时序与算力。

评分规则保持不变。仲裁器按 15 Hz 连续发出 30 帧零速度、零角速度命令记一次完成，冷却 7 秒。评估逐帧复核命令，未完成的停车依然判失败。这里是指令层测试，尚未验证真实轮速。仿真物体位姿只在动作产生后用于审计，按原渲染相机外参与正面四角做投影。完整入镜不等于无遮挡或必定解码成功。检测中心与投影中心相差小于 5 px 时才计算距离误差，连续停车可能重复观测，同一帧也没有在各方案中强制配对。

### 原起点与新起点

| 起点 | 方案 | 至少完成一次 STOP | 全部通过 | 碰撞 | 越界等 | 结束时停车未完成 | 匹配帧测距 MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| 原 54 | 原始 | 43 | 42 (77.78%) | 0 | 2 | 1 | 14.84 cm |
| 原 54 | 修正标定 | 46 | 44 (81.48%) | 0 | 2 | 2 | 1.40 cm |
| 原 54 | 再加局部重试 | 46 | 44 (81.48%) | 0 | 2 | 2 | 1.40 cm |
| 原 54 | 再加广角 | 52 | **50 (92.59%)** | 0 | 2 | 2 | 1.60 cm |
| 新 36 | 原始 | 33 | 31 (86.11%) | 1 | 1 | 2 | 14.27 cm |
| 新 36 | 完整方案含广角 | 34 | **32 (88.89%)** | 1 | 1 | 1 | 1.58 cm |

![各组完成停车与通过全任务的局数](../results/probes/sign.png)

- **原 54 个起点**。完整方案净增 8 局，通过率变化 +14.81 个百分点，地图内配对区间 [+7.41, +24.07]，未丢失已通过的局。原 9 局漏停均完成了至少一次 STOP。4way 2601 在第 983 步又触发一次，结束时仅保持了 17 帧，按原标准判失败。4way 701 还有红线停车未完成。udem1_empty 742、2642 依旧越界。局部重试没有独立修复任何通过判定。
- **36 个额外起点**。使用 3801、3842、3883、4701、4742、4783，逐一验证初始位姿与原 54 个起点无重合。地图、路标及障碍布局相同。完整方案只新增 Caltech_loop01 4742 一局成功，净增 +2.78 个百分点，区间 [0.00, +8.33]。原本通过的局均保留。两组都在 small_loop 4742 碰撞、4way 3842 越界。udem1_empty 4701 仍有停车未完成，4783 仍未达到圈数要求。样本量小，无法据此保证新布局上的收益或安全性。
- **触发核验**。含广角的原起点组触发 100 次，99 次完整执行，59 次由广角触发。新起点组触发 56 次，全部完成，29 次来自广角。两批共 156 次均匹配到正面 STOP 投影，触发时几何距离最大 0.944 m。此核验无法判定每块牌是否约束本车的行进路线。额外视野增加停车次数，仍需要车道归属测试。
- **使用建议**。在当前单视野模拟器上先采用修正后的标定。扩大视野可作为独立传感器实验继续评估。所有选项都由实验入口显式启用，原评估脚本默认行为和 ROS 实车配置保持原样。

[原起点逐局](../results/probes/sign_episodes.csv) · [触发清单](../results/probes/sign_stops.csv) · [原起点配对](../results/probes/sign_contrasts.csv) · [新起点逐局](../results/probes/held_episodes.csv) · [新起点触发](../results/probes/held_stops.csv) · [新起点配对](../results/probes/held_contrasts.csv)

## 复核与复现

在仓库根目录运行。已保存的模型、指标、压缩逐局与逐帧审计数据足够重新生成表图。数据包不含全部原始相机图像。报告脚本会检查评估协议、初始位姿、权重指纹和停车执行过程。

```bash
python -m unittest discover -s tests
python -m scripts.report_probes
python -m scripts.plot_probes
```

用随附权重重新跑模拟器。依赖本机 Linux ARM64 镜像 `duckietown-daffy-m4:v6`，详见[环境说明](experiment_audit.md)。镜像、约 1.1 GiB 原回放及 283 MiB 新测试回放未随仓库发布。各批次顺序执行，每张地图一个进程。使用空目录，保留每组连续三局的重置顺序，单独启动某个中间种子可能得到不同起点。

```bash
ABLATION_WEIGHTS=weights/frozen ABLATION_OUT=runs/reprobe/frozen bash scripts/run_frozen.sh
SIGN_OUT=runs/reprobe/sign bash scripts/run_sign_trials.sh
SIGN_OUT=runs/reprobe/held SIGN_SEEDS="3801 4701" bash scripts/run_sign_trials.sh baseline wide
mkdir -p runs/reprobe/tables
cp results/probes/forecast.json runs/reprobe/tables/
python -m scripts.report_probes --subset probes --output runs/reprobe/tables
for group in frozen sign held; do
  python -m scripts.report_probes --subset "$group" --source "runs/reprobe/$group" --output runs/reprobe/tables
done
python -m scripts.plot_probes runs/reprobe/tables
```

若需重训，先在有 Xvfb 和 gym-duckietown 的环境中按[上轮采集流程](ablation.md)恢复配套训练回放。按以下流程生成独立测试样本，随后在训练机上用 MPS 提取特征，CPU 拟合新 Actor 和岭回归。脚本要求训练数据指纹与各预训练权重一致。重新生成数据时若渲染环境改变指纹，应先在同一份新回放上重新训练上轮对照模型并分开保存结果。

```bash
for name in loop_empty ETHZ_loop zigzag_dists 4way udem1_empty; do
  python -m scripts.collect_ablation "$name" --seed-base 18300 --steps 1200 --out runs/frozen/data
done
python -m scripts.train_frozen
python -m scripts.frozen_forecast
bash scripts/run_frozen.sh
mkdir -p runs/frozen/tables
cp runs/frozen/forecast.json runs/frozen/tables/
python -m scripts.report_probes --subset probes --weights runs/frozen/weights --output runs/frozen/tables
python -m scripts.report_probes --subset frozen --source runs/frozen/eval --weights runs/frozen/weights --output runs/frozen/tables
```

[编码器训练](../scripts/train_frozen.py) · [三步读出](../scripts/frozen_forecast.py) · [补充识别](../perception/sim_stop.py) · [投影和评估入口](../scripts/sign_trials.py) · [审计及统计](../scripts/report_probes.py)
