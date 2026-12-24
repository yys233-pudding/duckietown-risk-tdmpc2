# Duck1 · B+ route 实机适配

本目录提供独立的 ROS1 Noetic 入口，保留原版完整 TD-MPC2 驱动。实机目录为 `~/tdmpc2`。使用 Jetson Nano 上已有的 `risk-tdmpc2-daffy:arm64v8` 镜像、Python 3.8 和 `np/` 中的 ARM64 NumPy 1.24.4。运行时只读挂载新版文件，绕开镜像内的旧版启动入口。车上未设置自动驾驶开机自启。

## 选择与验证

固定 [B_31](../../weights/joint/B_31.json)，加载 encoder、policy、aux_head，使用 B+ 的 RouteStop、SideStop 和 JunctionRecovery。三组权重来自同一轮训练，31 在[既有仿真复评](../../results/stop/by_seed.csv)的已知组为 86/90，新起点为 16/18，两组均无碰撞。这里用已知评估结果选择部署候选，不能作为另一次独立性能验证。权重 SHA-256 为 `aee1251d52a3d235fc97ffc9f3928130e39a4174774d1ac796adacc90e904122`。

登录 duck1 后，用下面的命令复测。默认模式只订阅相机，不创建速度发布器。日志的 proposed_v 与 proposed_w 是候选动作，控制器用上一候选动作推演状态。

```bash
cd ~/tdmpc2
sha256sum --quiet -c SHA256SUMS
./test-bplus.sh 120
```

[实机测试记录](onboard.jsonl)包含 120 帧测试的采样日志和汇总。Jetson CPU 上取得 12.67 Hz，每步计算中位数 61.82 ms，P95 为 105.67 ms。未因超出时限丢弃已处理的帧。相机发布 30 Hz，控制器只取最新帧，控制上限 15 Hz。没有验证车轮响应、实车循迹、识别实体 STOP、红线停车或避障性能。

## 相机视野

| 输入 | 水平 | 垂直 |
|---|---:|---:|
| 实机 640 × 480 原始 JPEG，默认内参估计 | 116.97° | 86.71° |
| 仿真训练 480 × 480 缩放至 64 × 64 | 75° | 75° |
| 仿真侧边检测 1440 × 480 | 133.04° | 75° |

ROS 话题为 `/duck1/camera_node/camera_info` 和 `/duck1/camera_node/image/compressed`。实机只找到 `default.yaml` 标定。根据 CameraInfo 的 K 和五参数 plumb_bob 畸变模型，沿光轴水平、垂直方向反求成像边缘角度。原始图像的视野估算不能替代用标定板对这台相机的实测。虚拟相机使用仿真焦距 312.77 px。中央 480 × 480 可完整映射，宽图有效像素约 70.93%，其余区域留黑。车载 dt-apriltags 与仿真 IPPE 的牌面法线方向相反，驱动已转换，并采用 65 mm 标签边长。仍需实测安装高度、俯仰、牌面朝向和物理标签尺寸。

## 驾驶入口与边界

`start-fsm.sh` 为原手动 / 循迹切换器启动独立容器，初始模式为手动。已有 FSM 时不要再启动第二个。独立的 `drive-bplus.sh` 才会向 `/duck1/lane_controller_node/car_cmd` 发布速度，经 car_cmd_switch_node 仲裁。驾驶端必须先见到手动模式，再进入 LANE_FOLLOWING 并持续收到新鲜的 Joy 按钮 7 保持信号。按钮 6 优先，保持信号超过 0.4 秒或图像超过 0.35 秒则输出零。归一化动作按 0.10 m/s 和 0.638 rad/s 缩放。STOP 和红线至少保持 30 个控制周期，实际帧率低于 15 Hz 时会长于 2 秒。安全逻辑仅做过离线检查，实车首次带动力测试应架空车轮，确认实体急停、失联停车及方向。未验证前不要无人值守运行。

## 从本地复现

在仓库根目录执行 `bash deploy_ros1_daffy/bplus/package.sh > bplus.tar.gz`。包内含运行文件、配置、B_31 权重及清单，依赖目标机现有的 ARM64 镜像和 `np/`。离线检查需在仓库根目录执行 `PYTHONPATH=. python3 deploy_ros1_daffy/bplus/test_offline.py`。
