# Duckietown 项目架构

对应代码版本 `9dedf75`，主线为六图仿真的 `B+ route`。打开[离线浏览版](index.html)后，使用左右方向键翻页，或[查看六页 PDF](../../output/pdf/duckietown-architecture.pdf)。下表中的 SVG 可单独编辑。第 3 页使用[同一台仿真相机的原始宽图](../../results/bplus/side.png)。

图 5 记录的是原版 ROS1 节点。v10.0 新增[独立 B+ 实机适配入口](../../deploy_ros1_daffy/bplus/README.md)，已验证相机推理，尚未进行带动力行驶测试。

![B+ route 训练与推理总览](overview.png)

| 图 | 读图重点 | 对应源码 |
|---|---|---|
| [01　系统总览](01-system.svg) | B 组训练权重如何接入 B+ 与停车控制 | [检查点选择与加载](../../scripts/eval_joint.py#L28) · [评估组装](../../scripts/eval_bplus.py#L12) |
| [02　训练与网络](02-training.svg) | 图像与状态融合，模仿学习、风险和几何监督 | [数据采集](../../scripts/collect_joint.py#L75) · [编码器](../../models/risk_tdmpc2.py#L103) · [训练损失](../../scripts/train_joint.py#L64) |
| [03　在线控制](03-control.svg) | 图像分流、路牌归属、循迹、制动及动作仲裁 | [执行顺序](../../scripts/eval_unseen_obs_apriltag.py#L300) · [补检](../../perception/side_stop.py#L18) · [停车](../../perception/route_stop.py#L115) · [循迹](../../models/lane_recovery.py#L119) · [路口](../../models/junction.py#L38) |
| [04　消融与规划](04-planning.svg) | A–E 与加号组的区别，世界模型和 MPPI 的调用关系 | [单步推理](../../scripts/eval_joint.py#L58) · [轨迹评价](../../models/risk_tdmpc2.py#L362) · [规划器](../../models/risk_tdmpc2.py#L424) · [实验结果](../geometry_world.md) |
| [05　评估与实车](05-evaluation.svg) | 配对评估、只读审计、原 ROS1 节点 | [通过判定](../../scripts/benchmark_metrics.py#L5) · [停车审计](../../scripts/stop_audit.py#L43) · [配对报告](../../scripts/report_stop.py#L104) · [ROS1 节点](../../deploy_ros1_daffy/packages/risk_tdmpc2_driver/src/risk_tdmpc2_node.py#L302) |
| [06　原版与实验](06-repository.svg) | 原版在线训练、独立 LanePreview、冻结编码器与当前 B+ | [主训练入口](../../train.py#L301) · [序列回放](../../buffers/replay_buffer.py#L14) · [冻结实验](../frozen_and_signs.md) · [当前方案](../stop_control.md) |

## 读图时需要区分的配置

- **B → B+ → route**　训练条件 B 用当前几何标签，不训练多步动力学。B+ 在推理时启用同一编码器上的几何头和循迹控制。`eval_bplus.py` 中的 `both` 增加宽幅补检与路口控制，`route` 再加入停车控制。每局只使用一份 B 权重。
- **分辨率**　当前仿真渲染 1440 × 480，中央裁剪为 480 × 480，网络接收四帧 64 × 64 RGB。旧版高分辨率模型使用 128 × 128 输入，模型和检查点格式不同。
- **几何与时间**　19、31、44 cm 是沿道路的空间预瞄距离。B+ 在当前时刻读出几何。C、D 的三步训练展开以及 E、E+ 的八步在线规划才涉及潜状态随动作演化。
- **审计与部署**　图 5 的旧版与新版指 `both` 和 `route`。已知起点参与调参，新起点只检验同图同布局下的起点变化。[逐组统计](../../results/stop/summary.csv)不能直接代表实车性能。
