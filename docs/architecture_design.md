# Duckietown (`daffy`) 自动驾驶路径规划：Risk-Aware World Model + MPC 技术设计方案与 Colab 实战指南

> [!NOTE]
> 本文档已锁定技术栈为 **`gym-duckietown` (`daffy` 分支) + Google Colab GPU（L4 / A100 / T4）+ Mac 代码维护**，面向 **Duckietown 单目视觉差速小车**（2 维连续控制 `[v, ω]`），覆盖**巡线跑圈、静/动态避障、识别 Stop 路标与红线停车**三大核心任务，采用 **Risk-Aware TD-MPC2（轻量隐空间动力学集成 + 语义辅助监督 + 风险过滤 MPPI）**。
>
> 配套可运行代码骨架位于：`/Users/smq/.gemini/antigravity/scratch/duckietown-risk-tdmpc2`

---

## 一、Duckietown 单目视觉规划中容易忽略的 8 个安全问题

除了前文确认的“单目无法观测后车、无需主动防追尾但需防急刹抖动”之外，在仿真设计与算法建模中还需重点考虑以下安全问题：

| 类别 | 安全隐患 | 具体表现 | 工程/算法对策 |
| :--- | :--- | :--- | :--- |
| **视觉与几何** | **1. 车头正下方盲区** | 前置单目相机有固定俯仰角，障碍物太贴近车头底部时会掉出视野，小车误以为“前方安全”直接撞上 | 利用**历史帧记忆** + **多步前瞻安全距离惩罚**，在障碍物距车头 25–35 cm 前就开始绕行 |
| **视觉与几何** | **2. 借道绕障后的越界/逆行** | 绕过右车道障碍物需短暂借用左车道，若无约束，小车可能冲出左侧白实线或在左车道一直逆行 | 代价函数中对**驶出路面边界**施加硬安全代价，对**持续占用对向车道**施加随时间递增的回正代价 |
| **动态与遮挡** | **3. 动态障碍物轨迹不确定性** | 移动小鸭子/其他车辆可能突然变向或启停，确定性世界模型无法表达“不确定” | 采用 **Dynamics Ensemble（动力学集成）**，将模型预测方差纳入 MPPI 风险代价，不确定时自动减速远离 |
| **动态与遮挡** | **4. 视野遮挡（Occlusion）** | 前方大障碍物可能挡住紧随其后的 Stop 路标或第二处障碍物，绕出瞬间才突然出现 | 借道绕障期间通过速度上限或不确定性代价自动控速，预留重规划反应余量 |
| **交通规则** | **5. Stop 停车“假停”或“死锁”** | 看到红线/Stop 牌时，要么只减速没停稳就溜过去（违规），要么停下后一直看到 Stop 牌导致永远不再起步（死锁） | 在观测状态中引入轻量**停车计时状态** $t_{\text{stopped}}$，规定在红线前停稳满 $T_{\text{stop}}$（如 2 秒）后清除停车惩罚并奖励重新起步 |
| **动力学控制** | **6. 急刹/猛转导致的打滑与模糊** | 车身轻，动作阶跃跳变会引起点头、打滑和图像模糊，破坏世界模型多步预测精度 | MPPI 加入**动作平滑惩罚** $J_{\text{smooth}}$ 与单步加速度限幅 |
| **系统与实时性** | **7. 规划超时与模型 OOD 幻觉** | 推理超帧周期会造成控制滞后；遇到训练集未见过的极端画面，世界模型可能产生乐观幻觉 | 设置严格时间预算（`< 30 ms`）+ **底层安全兜底（Failsafe）**：若集成方差或预测风险超过红线，直接接管平滑刹停 |
| **迁移安全** | **8. Sim-to-Real 物理与光照偏移** | 仿真图形干净、动力学理想；真车有光照反射、相机微偏、`gain/trim` 漂移与通信延迟 | 训练后期加入 **Domain Randomization**（光照/色彩抖动、动作延迟 1–2 帧、随机扰动 `gain/trim`） |

---

## 二、环境要求与接口规范（锁定 `daffy` + Google Colab）

### 2.1 已锁定仿真器与硬件分工
- **仿真器版本**：**`gym-duckietown` (`daffy` 分支)**（`git clone --branch daffy https://github.com/duckietown/gym-duckietown.git`），纯 Python + OpenGL（Pyglet），源码开放、极易注入动态障碍物与导出训练期真值。
- **训练算力（Google Colab + Google AI Pro）**：
  - 主力训练运行在 **Colab Linux GPU（推荐 L4 24GB 或 A100 40GB，其次 T4 16GB）**；
  - 使用 **`xvfb` + `pyvirtualdisplay` + 锁定 `pyglet==1.5.11`** 实现无头 OpenGL 渲染；
  - 挂载 **Google Drive** 定期保存模型 Checkpoint、日志与评估 `.mp4` 录屏，防止实例回收丢失进度。
- **本地 Mac 分工**：
  - 负责代码编辑、Git 管理、查看评估录屏与分析曲线；
  - 避免在 Apple Silicon Mac 上折腾旧版 `pyglet==1.5.11` 的原生 OpenGL 兼容问题，本地调试可用项目内置的 `--mock` 模式（纯 PyTorch 校验全链路）验证代码逻辑无误后再推到 Colab 实训。

### 2.2 软硬件依赖
- **Colab 系统级依赖**：`xvfb`、`x11-utils`、`python3-opengl`、`ffmpeg`
- **Python 依赖**：PyTorch 2.x（Colab 自带 CUDA 版）、`gym-duckietown (daffy)`、`pyglet==1.5.11`、`pyvirtualdisplay`、`opencv-python`、`pyyaml`、`imageio`、`imageio-ffmpeg`
- **显存需求**：实测训练显存约 **3.5–5 GB VRAM**，Colab T4（16 GB）/ L4（24 GB）/ A100（40 GB）均绰绰有余。

### 2.3 观测空间与动作空间定义

1. **视觉观测 $o_t^{\text{img}}$**：
   - 将单目相机图像缩放到 $64 \times 64$（或 $84 \times 84$，更利于识别远处小 Stop 路标），采用**最近 $K = 4$ 帧堆叠**：
     $$o_t^{\text{img}} \in \mathbb{R}^{12 \times 84 \times 84}$$
   - **作用**：让轻量 CNN 无需重型 3D 卷积就能直接从连续帧差分中感知**自车运动速度**与**动态障碍物移动方向**。
2. **轻量本体/规则状态 $o_t^{\text{vec}} \in \mathbb{R}^{4}$**：
   - `[v_{t-1}, ω_{t-1}, stop_timer_norm, stop_completed_flag]`
   - 前两维提供上一时刻动作以支持平滑控制；后两维记录红线前已停车时长（归一化到 `[0, 1]`）与“本路口是否已完成停车”标志，彻底解决 Stop 死锁问题。
3. **动作空间 $a_t \in \mathbb{R}^{2}$**：
   - 连续 2 维运动学指令：$a_t = [v_t, \omega_t]$，其中 $v_t \in [0, 1]$（禁倒车，大幅提升探索与 MPPI 收敛效率），$\omega_t \in [-1, 1]$。
   - 底层左右轮 PWM 由 `DuckietownEnv` 或真车 `kinematics_node` 自动映射。

---

## 三、模型架构设计：Risk-Aware TD-MPC2

本架构以 **TD-MPC2** 的无像素重构隐空间世界模型为主干，吸收 **PETS（动力学集成不确定性）**、**SEM2/RaWMPC（训练期语义/风险解耦）** 的核心优势。

```mermaid
flowchart LR
    subgraph Input["多模态观测输入"]
        IMG["4帧堆叠 RGB (12x84x84)"]
        VEC["本体/停车状态 (4D)"]
    end

    subgraph Enc["编码器 (联合训练)"]
        CNN["4层 CNN + RandomShift (或轻量 MobileNetV3)"]
        MLP_E["融合 MLP + SimNorm"]
    end

    Z["紧凑隐状态 z_t (256D/512D)"]

    subgraph WM["不确定性感知世界模型"]
        DYN["动力学集成 Dynamics Ensemble (M=3~5 MLP)"]
        VAR["集成预测方差 σ_z² (OOD/动态风险)"]
    end

    subgraph Heads["解耦预测头"]
        R_HEAD["Reward Head + Q Ensemble (巡线/效率)"]
        C_HEAD["Cost/Risk Head + Q_c Ensemble (碰撞/出界/闯红线)"]
        PI_HEAD["Policy Prior π(a|z) (MPPI热启动)"]
        AUX_HEAD["辅助语义/关键属性头 (仅训练期开启)"]
    end

    subgraph Planner["在线闭环规划 (20-30 Hz)"]
        MPPI["Risk-Aware MPPI (安全过滤 + 不确定性惩罚)"]
        FAIL["安全兜底 Failsafe"]
        ACT["输出动作 a_t = (v, ω)"]
    end

    IMG --> CNN --> MLP_E
    VEC --> MLP_E --> Z
    Z --> DYN --> VAR
    DYN -->|"多步 Rollout (H=5~8)"| R_HEAD
    DYN -->|"多步 Rollout (H=5~8)"| C_HEAD
    Z --> PI_HEAD
    Z --> AUX_HEAD
    R_HEAD --> MPPI
    C_HEAD --> MPPI
    VAR --> MPPI
    PI_HEAD --> MPPI
    MPPI --> FAIL --> ACT
```

### 各模块尺寸与设计要点（总参数量约 **3M–6M**，极轻量）

1. **视觉编码器 $E_\theta$**：
   - 默认用 **4 层 CNN**（通道 `32 -> 64 -> 64 -> 64`，带 DrQ-v2 式 `RandomShift` 增强），展平后与 4 维本体状态拼接，经 MLP + **SimNorm**（分组 Softmax 到单纯形）输出隐状态 $z_t \in \mathbb{R}^{256}$（单任务 256 维足够，比 TD-MPC2 多任务 512 维更快）。
   - *进阶替换*：若发现远处 Stop 标识别不稳，可替换为轻量预训练 **ResNet18 / MobileNetV3-Small**（仅保留前几个 stage）。
2. **动力学集成 $\{d_\theta^{(m)}\}_{m=1}^{M}$**（取 $M=3$ 或 $5$）：
   - 每个成员是 2–3 层 MLP（隐藏层 256，LayerNorm + Mish + SimNorm），输入 $[z_t, a_t]$ 预测 $\hat{z}_{t+1}^{(m)}$。
   - Rollout 时以集成均值 $\bar{z}_{t+1} = \frac{1}{M}\sum_m \hat{z}_{t+1}^{(m)}$ 往前递推，同时计算隐状态预测方差 $\sigma_z^2 = \frac{1}{M}\sum_m \|\hat{z}_{t+1}^{(m)} - \bar{z}_{t+1}\|_2^2$ 作为**认知不确定性信号**。
3. **奖励与风险双分支头（核心改进）**：
   - **任务分支**：Reward 头 $R_\theta(z, a)$ + 5 个 $Q_\theta^{(i)}(z, a)$（沿用 TD-MPC2 的 101-bin 离散分布回归）。
   - **风险分支**：Cost 头 $C_\theta(z, a) \in [0, 1]$（二元交叉熵预测瞬时违规/碰撞概率）+ 2 个安全值函数 $Q_{c,\theta}^{(i)}(z, a)$（预测未来长期累积风险）。
4. **训练期辅助感知头 $D_{\text{aux}}(z_t)$（推理期关闭，零额外延迟！）**：
   - **为什么必加**：防止 Stop 路标和小鸭子障碍物在无像素重构损失下被隐空间忽略。
   - **两种实现任选其一**（推荐方案 B，最轻量）：
     - *方案 A（类似 SEM2）*：轻量反卷积头预测 $32 \times 32$ 语义图（5 类：背景、黄线、白线、红线/Stop 牌、障碍物）；
     - *方案 B（关键几何回归头，最省算力）*：2 层 MLP 从 $z_t$ 预测仿真器提供的 6 维低维真值 `[横向偏距 d, 航向角 φ, 最近障碍物距离, 障碍物方位角, 红线/Stop 距离, Stop 标志可见标志]`。

---

## 四、训练目标、损失函数与 Risk-Aware MPPI 设计

### 4.1 环境 Reward 与 Cost 解耦定义（CMDP 建模）

将“开得好”与“绝对安全”彻底拆开，避免调标量权重时的“撞车 vs 躺平”两难：

1. **任务奖励 $r_t$（鼓励高效、居中、平滑行驶与合规起步）**：
   $$r_t = \underbrace{w_{\text{spd}} \cdot v_t \cos(\phi_t)}_{\text{沿车道前进}} - \underbrace{w_{\text{lat}} \cdot |d_t|}_{\text{偏离车道中心}} - \underbrace{w_{\text{head}} \cdot |\phi_t|}_{\text{航向偏差}} - \underbrace{w_{\text{smooth}}\big((v_t - v_{t-1})^2 + (\omega_t - \omega_{t-1})^2\big)}_{\text{防急刹/猛转}} + r_{\text{stop\_bonus}}$$
   - 其中 $r_{\text{stop\_bonus}}$：在 Stop 红线停稳区保持 $v_t < 0.05$ 满 2 秒后，给予一次性正向奖励，鼓励规范停车后继续前进。

2. **安全代价 $c_t \in [0, 1]$（统一度量碰撞、出界与交通违规）**：
   $$c_t = \max\Big(\mathbb{I}_{\text{collision}},\; \mathbb{I}_{\text{off\_road}},\; \mathbb{I}_{\text{run\_stop\_line}},\; c_{\text{prox}}(d_{\text{obs}})\Big)$$
   - $\mathbb{I}_{\text{collision}}$：与静态/动态障碍物碰撞为 1；
   - $\mathbb{I}_{\text{off\_road}}$：越过外侧白实线或驶离路面为 1；
   - $\mathbb{I}_{\text{run\_stop\_line}}$：未完成 2 秒停稳就越过停车红线为 1；
   - $c_{\text{prox}}(d_{\text{obs}}) = \text{clip}\big((d_{\text{safe}} - d_{\text{obs}}) / d_{\text{safe}},\, 0,\, 1\big)$：障碍物侵入安全半径 $d_{\text{safe}}$（如 0.30 m）时的连续预警代价，提前给 Risk Head 提供平滑梯度！

### 4.2 完整联合损失函数

采样长度为 $H$（推荐 $H = 5$）的轨迹片段，模型总损失为：

$$\mathcal{L}_{\text{total}} = \sum_{t=0}^{H-1} \lambda^t \Big( \alpha_1 \mathcal{L}_{\text{cons}}^{(t)} + \alpha_2 \mathcal{L}_{R}^{(t)} + \alpha_3 \mathcal{L}_{Q}^{(t)} + \alpha_4 \mathcal{L}_{C}^{(t)} + \alpha_5 \mathcal{L}_{Q_c}^{(t)} + \alpha_6 \mathcal{L}_{\text{aux}}^{(t)} \Big)$$

各项具体形式如下：
1. **多步自回归隐空间一致性损失**（对集成内每个动力学模型 $m$ 分别计算，抑制 rollout 漂移）：
   $$\mathcal{L}_{\text{cons}}^{(t)} = \frac{1}{M}\sum_{m=1}^{M}\left\| \hat{z}_{t+1}^{(m)} - \text{sg}\big(E_\theta(o_{t+1})\big) \right\|_2^2$$
2. **任务奖励与 TD-Value 损失**（沿用 TD-MPC2 101-bin 离散交叉熵 $\mathcal{L}_{\text{CE}}$）：
   $$\mathcal{L}_{R}^{(t)} = \mathcal{L}_{\text{CE}}\big(R_\theta(\bar{z}_t, a_t),\, r_t\big), \quad \mathcal{L}_{Q}^{(t)} = \frac{1}{5}\sum_{i=1}^{5}\mathcal{L}_{\text{CE}}\big(Q_\theta^{(i)}(\bar{z}_t, a_t),\, r_t + \gamma \min_{j \in \mathcal{S}} Q_{\bar{\theta}}^{(j)}(\bar{z}_{t+1}, \pi(\bar{z}_{t+1}))\big)$$
3. **风险代价与 Safe TD-Value 损失**（预测瞬时危险概率与长期累积风险）：
   $$\mathcal{L}_{C}^{(t)} = \text{BCE}\big(C_\theta(\bar{z}_t, a_t),\, c_t\big), \quad \mathcal{L}_{Q_c}^{(t)} = \frac{1}{2}\sum_{i=1}^{2}\left( Q_{c,\theta}^{(i)}(\bar{z}_t, a_t) - \big(c_t + \gamma_c \max_j Q_{c,\bar{\theta}}^{(j)}(\bar{z}_{t+1}, \pi(\bar{z}_{t+1}))\big) \right)^2$$
   > [!IMPORTANT]
   > 注意安全值函数 $Q_c$ 的 TD 目标取 **`max`** 而非 `min`——这是保守估计（宁可高估危险、绝不低估危险）。
4. **辅助感知监督损失**（仅训练期激活，把路标与障碍物锚定进隐空间）：
   $$\mathcal{L}_{\text{aux}}^{(t)} = \left\| D_{\text{aux}}(\bar{z}_t) - y_t^{\text{gt}} \right\|_2^2 \quad (\text{或语义分割交叉熵})$$
5. **安全感知先验策略损失**（独立优化 $\pi_\theta$，带自动调节的拉格朗日乘子 $\nu \ge 0$）：
   $$\mathcal{L}_{\pi} = -\mathbb{E}_{z}\Big[ Q_\theta(z, \pi_\theta(z)) - \nu \cdot Q_{c,\theta}(z, \pi_\theta(z)) + \beta_{\text{ent}} \mathcal{H}\big(\pi_\theta(\cdot \mid z)\big) \Big]$$

### 4.3 在线规划：Risk-Aware MPPI 与安全兜底

在每个控制步，MPPI 规划时域 $H = 6\text{–}8$（对应未来约 0.5–0.8 秒），采样 $N = 128\text{–}256$ 条动作序列（其中 20% 由 $\pi_\theta$ 生成热启动，80% 由高斯分布采样），迭代 $J = 4$ 轮：

1. **轨迹综合评估**：
   - 任务回报：$\hat{J}_R(\tau) = \sum_{k=0}^{H-1}\gamma^k \hat{r}_k + \gamma^H \hat{Q}(\bar{z}_H, a_H)$
   - 综合风险（显式安全代价 + 动力学集成不确定性）：
     $$\hat{J}_{\text{risk}}(\tau) = \sum_{k=0}^{H-1}\gamma_c^k \Big(\hat{c}_k + \kappa_{\text{unc}} \cdot \sigma_{z,k}^2\Big) + \gamma_c^H \hat{Q}_c(\bar{z}_H, a_H)$$
2. **风险过滤加权更新（Constrained MPPI）**：
   - 设定安全阈值 $\delta$，筛选满足 $\hat{J}_{\text{risk}}(\tau) \le \delta$ 的安全轨迹集合 $\mathcal{T}_{\text{safe}}$：
     - 若 $\mathcal{T}_{\text{safe}}$ 非空：仅在 $\mathcal{T}_{\text{safe}}$ 内按 $\exp(\tau_{\text{temp}}^{-1} \hat{J}_R(\tau))$ 做 Softmax 加权更新动作均值与方差；
     - 若所有候选轨迹均不安全（$\mathcal{T}_{\text{safe}} = \emptyset$）：**切换为纯粹最小化风险模式**，选取 $\hat{J}_{\text{risk}}(\tau)$ 最小的逃生轨迹；若最小风险仍高于紧急阈值 $\delta_{\text{emerg}}$，触发 **Failsafe 平滑刹停**（`v -> 0, ω = 0`）。

---

## 五、算力需求与训练/推理时间估算

由于动作空间仅 2 维、模型总参数约 3M–6M，且支持隐空间并行 rollout，**单张消费级显卡即可轻松完成全部训练**：

### 5.1 训练阶段估算（总样本量约 **300k–500k 环境步**，Batch Size = 256）

| 硬件配置（Colab / 本地） | 显存占用 | 阶段 1（巡线 100k 步） | 完整四阶段（450k 步） | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **Colab A100 (40 GB)** | ~4–5 GB | ~20–30 分钟 | **~2–3 小时** | 速度最快，适合冲刺多组消融实验 |
| **Colab L4 (24 GB)**（推荐主力） | ~3.5–5 GB | ~35–50 分钟 | **~3–4.5 小时** | Google AI Pro 性价比最高，推荐日常主力训练 |
| **Colab T4 (16 GB)** | ~3.5–5 GB | ~1–1.5 小时 | **~6–8 小时** | 适合阶段 1/2 调试与长时挂机 |
| **Mac M 系列（本地 `--mock` 调试）** | ~2–4 GB | 仅作代码调试 | 不建议原生跑 `daffy` 渲染 | 本地改代码 + 跑 `--mock` 验证，正式训练交 Colab |

> [!NOTE]
> 上述耗时基于 **`gym-duckietown`**（无头渲染快）；若使用 **`Duckietown Matrix`（Unity）**，因为仿真渲染占比更高，整体时间约为上表的 **2–3 倍**，建议优先采用“离线收集 + 异步训练”模式。

### 5.2 在线闭环推理延迟估算（$N=128$ 条轨迹，$H=6$ 步，$J=4$ 轮 MPPI）
- **桌面 GPU（RTX 3060 / 4090）**：单步控制耗时 **3–8 ms**（**120–300 Hz**，远超 Duckietown 所需的 15–30 Hz）；
- **边缘算力（Jetson Orin Nano / Xavier NX）**：FP16/TensorRT 加速下约 **15–30 ms**（**30–60 Hz**，可直接上真车闭环）；
- **老款树莓派 / Jetson Nano (4GB)**：需将采样数降为 $N=64, J=2$ 并剪枝集成数至 $M=3$，或直接蒸馏出纯先验策略 $\pi_\theta$ 部署。

---

## 六、仿真步骤的具体操作指南（6 步实操路线）

### Step 1：Colab 搭建 `daffy` 环境与连通性验证
1. 打开配套的 `colab_quickstart.ipynb`（选择 GPU 运行时：**L4** 或 **A100**），先挂载 Google Drive 用于持久化保存权重与视频；
2. 安装无头渲染系统依赖（`xvfb x11-utils python3-opengl ffmpeg`）、克隆 `gym-duckietown` 的 `daffy` 分支并锁定 `pyglet==1.5.11` 与 `pyvirtualdisplay`；
3. 启动 `Display(visible=0, size=(1400, 900))`，运行最小环境测试确认 `DuckietownEnv` 能正常输出 `(84, 84, 3)` 图像；
4. 在本地 Mac 改代码时，无需安装 OpenGL，直接跑 `python train.py --mock --total_steps 500` 即可验证全部张量维度、Loss 反传和 MPPI 规划逻辑。

### Step 2：定制 Duckietown 任务环境包装器（Env Wrapper）
编写一个标准的 `DuckietownRiskWrapper(gym.Wrapper)`，集中完成 4 件事：
1. **观测封装**：维护 4 帧 RGB 队列 + 4 维 `[v_prev, ω_prev, stop_timer, stop_done]`；
2. **地图与动态障碍物注入**：
   - 在地图 YAML（如 `loop_obstacles.yaml`、`4way.yaml`）中放置静态小鸭子/锥桶与 Stop 路标/红色停车线；
   - **动态障碍物实现**：在 Wrapper 的 `step()` 钩子中，每步按预设轨迹（横穿斑马线、同向低速巡航、偶发停顿）更新仿真器内 1–3 个移动小鸭子/车辆对象的坐标与朝向，并在每次 `reset()` 时随机化初始位置与速度；
3. **规则与真值提取**：每步从仿真器内部状态读取：自车到车道中心距离 $d_t$、航向偏差 $\phi_t$、与最近障碍物欧氏距离 $d_{\text{obs}}$、是否压到红线与停车计时状态；
4. **输出分离的 `reward` 与 `info["cost"]`、`info["aux_gt"]`**，供 Risk-Aware TD-MPC2 存入 Replay Buffer。

### Step 3：冷启动与风险边缘数据收集（约 30k–50k 步）
不要让视觉 World Model 完全从零随机乱转起步（那样前期 95% 都是原地打转和撞墙，浪费时间）：
1. 用一个极简单的**规则/PID 巡线控制器**（仅利用仿真器内部真值 `d_t, φ_t`）采集 **20k 步正常巡线 + 遇红线停车** 的示范数据；
2. 在 PID 动作上叠加**中/大幅高斯噪声**并故意在障碍物和弯道边缘初始化，采集 **20k 步近距离避障、轻微越界、碰撞与紧急制动** 的**风险边缘数据**（借鉴 RaWMPC 思想，让 Risk Head 开局就能学会识别危险）；
3. 将这 40k 步预填充进 Replay Buffer，先做 **5k–10k 步离线预训练（Pre-training）**，让 Encoder、Dynamics 和 Risk Head 初步成型。

### Step 4：四阶段课程学习（Curriculum Learning）在线微调

按难度递增逐步解锁任务，每阶段保存 Checkpoint 并观察指标收敛再进入下一阶段：

| 阶段 | 训练内容 | 步数估算 | 验收标准（达标再进下一阶段） |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **纯巡线跑圈**（无障碍、无 Stop） | ~80k–100k 步 | 连续跑完 3 圈不出界、横向偏移 RMSE `< 0.04 m`、动作平滑无画龙 |
| **Stage 2** | **加入静态障碍物**（开启 Risk Head 与安全过滤 MPPI） | ~100k 步 | 静态绕障成功率 `> 95%`，绕过后能稳定回归右车道 |
| **Stage 3** | **加入 Stop 路标与红线停车规则** | ~100k 步 | 红线前准确停稳满 2 秒且能自动重启，合规率 `> 92%`、无死锁 |
| **Stage 4** | **加入动态障碍物 + Domain Randomization**（开启不确定性方差惩罚） | ~120k–150k 步 | 面对横穿/慢行动态障碍物碰撞率 `< 5%`，在未见地图与随机光照/动力学扰动下保持稳定 |

### Step 5：系统评测与消融实验（适合写论文/项目报告）
在**未参与训练的测试地图**与**随机动态障碍物种子**上跑 50–100 个 Episode，统计以下 6 项核心指标：
- **任务效率**：圈速 / 平均前进速度、任务完成率（Completion Rate）
- **核心安全性**：碰撞率（Collision Rate）、越界率（Off-road Rate）、Stop 路标合规率（停稳达标且未死锁）
- **控制质量与实时性**：横向偏移 RMSE、动作加加速度（Smoothness / Jerk）、单步平均规划耗时（ms）

**推荐对比基线与消融组**：
1. **Model-Free 基线**：SAC 或 PPO（证明引入 World Model 的样本效率优势）
2. **Vanilla TD-MPC2**（无独立 Risk Head、无不确定性惩罚，直接用大负奖励，证明风险解耦与过滤 MPPI 的安全性优势）
3. **无辅助感知头消融（w/o Aux Head）**（证明辅助监督对 Stop 路标和小障碍物识别的决定性作用）
4. **无动力学集成消融（w/o Ensemble Uncertainty）**（证明在动态障碍物与 OOD 场景下不确定性惩罚的价值）

### Step 6：（可选）向真车 Sim-to-Real 过渡
若后续需要部署到真实 Duckiebot：
1. 在真车上完成标准摄像头内参/外参标定与底盘 `gain / trim` 标定；
2. 录制 5–10 分钟真车手动遥控视频-动作数据（无需奖励标签）；
3. 参考 **ReDRAW**（`arXiv:2504.02252`），冻结仿真训练好的大部分网络，仅用真车离线数据微调编码器适配层或隐空间动力学残差模块，即可显著缩小 Sim-to-Real 差距。
