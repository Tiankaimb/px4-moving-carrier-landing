# PX4 SITL 移动车载起飞 → 多车搜索 → 移动中降落（原方法 PI-D / MPCC / DRL-SAC × 25 轮）

<p align="center">
  <a href="https://github.com/Tiankaimb/px4-moving-carrier-landing"><img src="https://img.shields.io/badge/GitHub-Tiankaimb%2Fpx4--moving--carrier--landing-181717?logo=github" alt="GitHub"/></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10"/>
  <img src="https://img.shields.io/badge/PX4-Autopilot%20v1.16.2-00A8E8" alt="PX4 v1.16.2"/>
  <img src="https://img.shields.io/badge/Gazebo-Harmonic%208.16-F58113" alt="Gazebo Harmonic"/>
  <img src="https://img.shields.io/badge/Vision-YOLO11n%20%2B%20KCF-00C853" alt="YOLO11n + KCF"/>
  <img src="https://img.shields.io/badge/Control-PI--D%20%7C%20MPCC%20(OSQP)%20%7C%20DRL--SAC%20(PyTorch)-E67E22" alt="PI-D / MPCC / DRL-SAC"/>
  <img src="https://img.shields.io/badge/Trials-25%20per%20controller%20(75%20total)-2e9d6f" alt="25 trials per controller, 75 total"/>
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"/>
</p>

> **一句话**：子无人机一开始停在**正在行驶的载车 A 车顶**并随车运动，直接从 A 车顶起飞；在空中从 5 辆行驶车辆中识别、锁定**目标车 B**（红色 H 圆板）；在 B 继续以 0.25 m/s 行驶时完成视觉跟踪、下降、触地，并先带动力随车共乘 3 s、再停桨继续验证 2 s 仍被 B 带着走。仓库给出 **原方法（PI-D + 视觉速度前馈 + 精细终端）**、**MPCC（模型预测轮廓控制）** 与 **DRL-SAC（视觉几何→三维速度的 actor-critic 策略）** 三套可复现实现、**各 25 次**重复闭环测试、演示视频与开源复现脚本。

- **GitHub 仓库**：https://github.com/Tiankaimb/px4-moving-carrier-landing
- **75 轮逐轮数据、统计与深度分析**：[docs/TRIALS_75.md](docs/TRIALS_75.md)（旧 50 轮报告：[docs/TRIALS_25.md](docs/TRIALS_25.md)）
- **答辩知识储备**：[docs/DEFENSE_KNOWLEDGE.md](docs/DEFENSE_KNOWLEDGE.md) ｜ **最终答辩手册**：[docs/DEFENSE_HANDBOOK.md](docs/DEFENSE_HANDBOOK.md)
- **DRL 实践记录**：[docs/DRL_PRACTICE.md](docs/DRL_PRACTICE.md) ｜ **方法/公式/失败复盘/局限**：[docs/METHODS.md](docs/METHODS.md)

## 与同事方案 A 的区别（重要）

同事方案 A：[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)（MIT）做的是**固定起飞点 → 单个静止/圆周运动 UGV** 的视觉跟踪降落（README：静止约 4.3 cm；R=2.2 m 圆周 0.5 m/s 落点 11.6–17.6 cm；0.8 m/s 30.4 cm；YOLO11n+ByteTrack vs YOLOv8n+KCF、粗-精靶心定位、五态 FSM 等）。

本项目是**不同且更完整的工况**：**移动载车 A 上起飞 → 5 车干扰中搜索目标 B → 在另一辆仍行驶的 B 上降落并随车保持**。方案 A 仅作为独立参考与移动平台落点量级参照，本仓库**未复制其源码**，采用 Python + MAVSDK + Gazebo 技术栈；速度/路径/起飞方式不同，指标不能直接等同比较。

## 25 轮/方法 核心结果（共 75 轮真实闭环）

受控协议：每轮**全新 PX4 SITL + Gazebo 实例**；同一多车世界/初始位姿/检测模型；三方法统一**逐帧 YOLO11n（KCF 后备）**、相同的捕获时姿态时间戳同步与延迟传播、相同的预检姿态守卫、相同高度剖面（4.1→2.0 m @0.24 m/s）与**共享终端策略**（视觉回归目标速度前馈 + 2.0→0.8 m 红板质心粗-精视觉引导 + 0.8→0 m 盲降交接误差比例修正）。原方法与 MPCC 在 track/descent 使用解析/优化控制器；DRL-SAC 用 19 维视觉几何+遥测观测输出三维速度（其高度参考下限延伸至1.80 m以稳定穿过2.06 m终端触发，终端共享逻辑不变）。成功判据：触地 + 带动力随车 3 s + 停桨随车 2 s，全过程水平偏差 <0.55 m、相对高度 <0.10 m。

| 指标（成功轮次统计；均值 ± 标准差，括号中位/范围） | 原方法 PI-D（25 轮） | MPCC（25 轮） | **DRL-SAC（25 轮）** |
|---|---:|---:|---:|
| 完整任务成功次数 / 成功率 | **25/25（100.0%）** | **25/25（100.0%）** | **25/25（100.0%）** |
| 最终落点水平偏差（停桨随车 2 s 后） | **0.067 ± 0.039 m（中位 0.062；范围 0.010–0.162；P95 0.129）** | 0.092 ± 0.085 m（中位 0.062；范围 0.004–0.305；P95 0.255） | 0.082 ± 0.056 m（中位 0.063；范围 0.021–0.215；P95 0.198） |
| 终端段（2.0→0 m）最大水平误差 | 0.079 ± 0.030 m（中位 0.074；范围 0.041–0.140） | 0.286 ± 0.120 m（中位 0.277；范围 0.052–0.524） | 0.246 ± 0.096 m（中位 0.237；范围 0.094–0.404） |
| 视觉引导下降段（4.1→2.0 m）RMSE | 0.135 ± 0.038 m（中位 0.137；范围 0.071–0.202） | 0.272 ± 0.038 m（中位 0.282；范围 0.181–0.323） | 0.383 ± 0.040 m（中位 0.378；范围 0.310–0.452） |
| 锁定后接近至水平误差 <0.25 m | 6.28 ± 1.50 s（中位 6.82；范围 2.73–8.18） | 3.85 ± 1.35 s（中位 3.19；范围 2.75–6.74） | 10.49 ± 1.68 s（中位 10.34；范围 7.78–13.17） |
| 最大倾角 | 9.95 ± 2.18°（中位 10.62；范围 4.76–14.31） | 9.25 ± 0.61°（中位 9.32；范围 7.57–10.46） | 7.32 ± 1.82°（中位 8.34；范围 3.99–8.94） |
| 随车阶段最大水平偏差 | 0.070 ± 0.038 m（中位 0.062；范围 0.016–0.162） | 0.095 ± 0.084 m（中位 0.065；范围 0.012–0.305） | 0.083 ± 0.055 m（中位 0.063；范围 0.022–0.220） |
| 指令抖动：每控制步 mean\|Δcmd\| | 0.0488 ± 0.0062 m/s | 0.1076 ± 0.0141 m/s | 0.0765 ± 0.0116 m/s |
| 单步计算耗时（MPCC QP / DRL 推理） | — | 6.21 / 7.12 ms | 1.10 ± 0.12 ms（中位 1.07；P95 1.28） |
| 平均感知耗时（wall） | 108.1 ± 8.6 ms | 107.0 ± 4.1 ms | 127.8 ± 11.1 ms |

**结论**：
- **三方法各 25/25 全部成功**（25/25 的 Wilson 95% 置信下界约 86.7%；25 轮是有限样本，不代表真实飞行安全）。
- **原方法达到同事移动平台量级**：最终落点均值 **6.7 cm**、中位 **6.2 cm**、P95 **12.85 cm**、范围 0.95–16.16 cm；早期 0.315 m 级版本经终端视觉回归前馈 + 低空红板粗-精定位 + 盲降交接后大幅提升。方案 A 单个 UGV 圆周 0.5 m/s 落点为 11.6–17.6 cm——本任务目标直道 0.25 m/s 且含移动车载起飞/多车干扰/随车保持，**不是同一工况直接对比**，仅说明落点精度处于同一量级/更优。
- **MPCC 对照**：接近最快（锁定到 <0.25 m 用时约 3.85 s vs 原方法 6.28 s）、最大倾角更低；最终落点中位 6.2 cm 与原方法相同，但均值/尾部更大；下降段出现约 3 s 周期横向振荡（RMSE 0.272 m vs 原方法 0.135 m）。原因：高 RTF 设置下固定权重/固定模型的 MPCC 对速度环延迟与执行滞后更敏感；原方法带显式实际速度阻尼 `kd·v_actual` 且 PI 参数经调优，下降更平稳。终端粗-精视觉与交接修正仍把两种方法的最终落点压到厘米级。
- **DRL-SAC 对照**：25/25 成功；最终落点 **0.082 ± 0.056 m（中位 0.063，0.021–0.215）**（中位 6.26 cm，与原方法6.20/MPCC6.24几乎一致；最终落点两两 Mann–Whitney 检验 p=0.655/0.771/0.846，**组间差异不显著**，不能宣称原方法统计显著更优；描述上原方法均值/P95/最大更小）。DRL 下降 RMSE 0.383 m，显著大于原 0.135 m 与 MPCC 0.272 m（p<0.0001）；接近至<0.25 m 用时 10.49 s（仅19/25轮在下降段达到，策略更保守/滞后）；最大倾角 7.32°（最低）；每步指令抖动 0.0765 m/s（介于原0.0488与MPCC0.1076）；推理约 1.10 ms/步。终端入口误差0.200 m经共享粗-精引导降到盲降入口0.022 m，最终靠共享终端兜底到厘米级。它验证了特征级视觉 actor-critic 可零样本部署到 PX4 闭环，但策略本身下降跟踪明显弱于解析/MPCC控制，sim2real 与跟踪精度是明确改进点。DRL 与论文 RA-L 2024/2026、论文2 AC-MPC 的关系、训练消融与 sim2real 差距见 [docs/DRL_PRACTICE.md](docs/DRL_PRACTICE.md)、[docs/TRIALS_75.md](docs/TRIALS_75.md) 与 [docs/METHODS.md](docs/METHODS.md)。

![75轮三方法对比](results/trials_all_comparison.png)

![逐轮落点稳定性](results/trials_all_per_trial.png)

![误差剖面与误差预算](results/analysis/phase_error_profile.png)

## 演示视频

| 视频 | 内容 |
|---|---|
| **[原方法代表轮](media/original_moving_landing_demo.mp4)** | PI-D + 视觉速度前馈 + 回归终端前馈 + 低空红板质心粗-精终端；真实机载相机、YOLO 框、俯视真值态势图、实时指标（`trials_original_07`，最终 0.064 m） |
| **[MPCC 代表轮](media/mpcc_moving_landing_demo.mp4)** | 逐帧 YOLO + 长窗口目标速度估计 + MPCC（N=20，OSQP）+ 共享精细终端（`trials_mpcc_07`，最终 0.062 m） |
| **[DRL-SAC 代表轮](media/drl_sac_demo.mp4)** | 19维视觉几何+遥测 → SAC actor → 三维速度；含机载原图/YOLO、俯视态势、实时指标（`trials_drl_19`，最终 0.063 m，接近中位） |
| [原方法 + YOLO每3帧/KCF 周期链路（pilot）](media/original_yolo_kcf_demo.mp4) | 早期 `orig_kcf_1` 验证：YOLO 绿框 / KCF 橙框交替（旧终端版本，最终 0.337 m，不计入 25 轮统计） |
| [更早基线（try4，2026-12-25）](media/工况一_移动车载起飞_多车搜索_移动中降落.mp4) | 第一版成功告警视频；旧终端/旧姿态同步；保留作历史对照 |

> 视频按仿真时间 10 fps 回放；去阴影世界 + 多线程 llvmpipe 软渲染下闭环 RTF≈0.9–1.0。DRL 代表轮 `trials_drl_19`（最终落点 0.0626 m，恰等于 DRL 25 轮中位数）过程完整；三方法全部 25 轮逐轮数据见 [docs/TRIALS_75.md](docs/TRIALS_75.md)。

![DRL-SAC 关键帧](media/poster_drl.jpg)

## 方法要点

### 原方法（PI-D + 视觉速度前馈 + 共享精细终端）
- 水平：`v_cmd = kp·e + I - kd·v_actual`，`kp=1.0, ki=0.36, kd=0.10`，`|v_cmd|≤1.35 m/s`；`e` 为捕获时姿态/延迟补偿后的视觉相对位置误差（NED）。
- 竖直：P 控 4.1 m 悬停；稳定后 0.24 m/s 斜坡下降至 2.0 m（DRL 参考下限 1.80 m）。
- 终端（三方法共用）：`h∈[2.05,3.60] m` 视觉回归目标速度前馈 → `2.0→0.8 m` 红板掩膜质心粗-精视觉引导 → `0.8→0 m` 盲降交接（`v=v_t_reg+k·e_last`，`k=0.27 1/s`，`kT≈1`）。
- 预检姿态稳定守卫：`|roll|,|pitch|<3.5°`、`yaw∈[88°,104°]` 连续 1 s 仿真时间；异常直接中止不起飞并归档/新实例重试；规避 PX4 上电偶发 EKF 姿态未收敛导致的起飞翻滚。

### MPCC（`pv/mpcc.py`）
- 相对运动预测 `N=20` 步、`Δt=0.10 s`、`τ_v=0.16 s`；目标路径切向 `d=v_t/||v_t||`，误差分解为轮廓 `e_c=d⊥ᵀe` 与滞后 `e_l=dᵀe`。
- 代价：`q_c=4.0, q_l=1.2` + 终端×3；控制相对前馈 `q_u=0.30`、增量平滑 `q_du=1.0`；每轴速度约束 `±0.95 m/s`；40 维 QP 用 OSQP 每周期求解并执行首步；25轮求解均值约 6.21 ms。
- 在线目标速度：视觉偏移+世界位姿（仿真中充当 VIO/定位）组成目标位置，8 s 滑窗线性回归 + EMA α=0.15；高度<2.5 m 冻结；终端前馈改用回归（与视觉精定位一致）。使用 PX4 局部位姿在快 RTF 下偶发跳变导致过振荡（见 METHODS 失败复盘）。

### DRL-SAC（`pv/drl_policy.py`、`pv/drl_env.py`、`scripts/train_drl_sac.py`）
- **论文依据**：Ladosz et al., RA-L 2024（视觉 DRL 移动平台降落、3D速度、领域随机化）；Shin et al., RA-L 2026（主动感知）；Romero et al., T-RO 2026（论文2，Actor–Critic MPC：可微MPC嵌入actor-critic）。**定位**：特征级视觉 actor-critic 实践，不是 raw-image 端到端复刻；raw-image/AC-MPC 列为未来。
- **观测19维**：归一化检测框中心/尺度、视觉像素几何地面偏移、视觉偏移差分 EMA、视觉派生目标速度、高度/高度误差、飞控速度、上一指令、测量年龄；**不输入真实相对位置/目标速度**。
- **动作3维**：NED 速度 `(1.0,1.0,0.5)·a`，水平合速度≤1.35 m/s；部署取确定性均值。
- **训练**：轻量视觉伺服仿真（一阶速度环+延迟+噪声+丢帧+扰动+目标速度0.20–0.31m/s+宽锁定分布）；120条同观测解析教师示范 → BC 30 epochs 热启动 → **SAC 在线24 000步**（双Q、target EMA、自动温度、BC正则λ=15）；按留出种子选择 **SAC更新后**检查点（best step 18 000）。仿真100个留出种子：教师/BC/SAC 均100%严格成功，交接误差约0.023–0.024 m，回报接近（SAC未显著超过教师，详见 DRL_PRACTICE）。
- **部署**：`--controller drl` 在每个控制周期以最新视觉几何+遥测推理（约0.8–1.3 ms/步）；对部署 `vt_est` 做0.8/0.2 EMA+物理限幅以抑制帧间 bbox 噪声；视觉丢失>0.8 s 保持上一步速度；终端由共享粗-精+盲降接管。
- **失败/调试**：纯SAC探索漂移→加示范/BC正则；终止阈值2.02比策略稳态更严→改2.06/参考1.80；初始分布窄致晚锁定东向过冲→扩分布重训；部署 vt 噪声→滤波限幅。全过程见 [docs/DRL_PRACTICE.md](docs/DRL_PRACTICE.md)。

### 感知与几何（三方法共用）
- **多车域适应 YOLO11n**：120 正（目标红 H 不同画内位置）+100 难负（彩色干扰车/载车甲板）；微调 26 epochs；val P 0.997 / R 1.000 / mAP50 1.000 / mAP50-95 0.838；try1 的 333 张纯干扰车旧帧原始检测框 0；外加红板像素占比 ≥10% 门控。
- **捕获时姿态同步 + 延迟传播**：相机 `header.stamp`（捕获仿真时间）+ 50 Hz `dynamic_pose/info` 位姿时间戳插值 → 射线与车顶平面求交；标定飞行显示 2D 偏移误差从 0.167 m（P95 0.539）降到 **0.080 m（P95 0.188）**。
- **低空红板质心**：2.0→0.8 m 红色掩膜 bbox 中心作为近距离地标；0.82 m 时约 229×199 px 仍完整可见；0.8 m 以下盲降交接。

## 仓库结构

```
px4_vehicle_mission/
├── README.md / LICENSE / requirements.txt
├── docs/
│   ├── METHODS.md               # 方法、公式、与方案A区别、失败复盘、局限
│   ├── DRL_PRACTICE.md          # DRL 论文→实践、训练、调试、sim2real、结果
│   ├── TRIALS_75.md             # 25×3 = 75轮自动生成报告（主结果+深度分析）
│   ├── TRIALS_25.md             # 早期 25×2 报告（原方法 vs MPCC，历史保留）
│   ├── DEFENSE_KNOWLEDGE.md     # 答辩知识储备（Q&A/公式/速查）
│   └── DEFENSE_HANDBOOK.md      # 最终答辩手册（逐页讲稿/时间/问答/检查清单）
├── pv/
│   ├── gz_io.py                 # Gazebo 相机/带捕获时间戳位姿历史/车辆速度
│   ├── flight.py                # MAVSDK 缓存遥测 + 起飞/Offboard 速度/停桨
│   ├── yolo_kcf.py              # YOLO11n + KCF + 红板门控
│   ├── mpcc.py                  # MPCC QP 控制器 + 长窗口目标速度估计器
│   ├── drl_policy.py            # DRL 观测/动作契约、视觉速度估计、actor网络与加载
│   └── drl_env.py               # 轻量视觉伺服训练环境（PX4速度环/相机/延迟/噪声）
├── scripts/
│   ├── make_mission_world.py    # 多车世界生成（去阴影快速渲染）
│   ├── install_mission_world.sh # 安装到 PX4-Gazebo（PX4_DIR 可覆盖）
│   ├── run_mission.py           # 状态机 --controller original|mpcc|drl --yolo-period
│   ├── run_single_trial.sh      # 一键重启仿真+单轮
│   ├── run_batch_trials.sh      # N 轮重复测试（每轮全新实例；预检异常自动归档重试）
│   ├── train_drl_sac.py         # DRL训练（示范采集→BC→SAC→仿真消融/曲线）
│   ├── analyze_mission.py / analyze_trials.py
│   ├── aggregate_all_trials.py / analyze_deep.py / make_trials_all_figure.py / make_all_trial_report.py
│   ├── fill_defense_docs.py     # 将最终统计自动填入答辩文档/README占位符
│   ├── aggregate_trials.py / make_trials25_figure.py / make_trial_report.py   # 早期25×2
│   ├── make_comparison.py / make_mission_video.py
│   ├── collect_traffic_data.py / build_traffic_dataset.py / train_traffic_yolo.py / eval_traffic_yolo.py
│   └── probe_tilt.py / probe_carry.py / probe_takeoff.py
├── tests/                       # CPU-only单元/回归测试（12项）
├── models/{traffic_yolo11n.pt, landing_pad_yolo11n_base.pt, drl_sac_actor.pt, drl_bc_actor.pt, drl_meta.json}
├── data/traffic_yolo/           # raw + dataset (YOLO格式) + metadata
├── worlds/traffic_mission.sdf
├── results/
│   ├── trials_all_metrics.csv / trials_all_summary.json / trials_all_comparison.png / trials_all_per_trial.png
│   ├── analysis/{run_details.csv, stats_summary.csv, pairwise_tests.csv, phase_error_profile.png, control_smoothness.png, error_budget.png}
│   ├── drl_training/{train.log, sac_log.csv, eval.json, training_curves.png}
│   ├── tilt_probe/ tilt_probe.csv / traffic_yolo_eval.json / mission_metrics.json
│   ├── batch_trials_*.log / trials_*.log / diagnostics/（预检首跑异常归档）
│   └── runs/<run>/{log.csv, summary_raw.json, config.json, rawframes/}  # rawframes 未纳入Git
└── media/                       # 演示视频、封面
```

## 复现步骤（WSL2 Ubuntu 22.04）

环境：PX4-Autopilot v1.16.2（`~/PX4-Autopilot`）、Gazebo Harmonic 8.16（含 `gz.msgs10`/`gz.transport13` Python 绑定）、Mesa llvmpipe 软渲染；WSLg 无独显时用 `HEADLESS=1` 即可下视相机离屏渲染。脚本相对路径定位项目，可用 `PX4_DIR` 指定 PX4。

```bash
cd ~/px4_vehicle_mission        # 或任意 clone 路径
pip install -r requirements.txt

# 1) 生成并安装多车世界（去阴影提升软渲染RTF）
python3 scripts/make_mission_world.py
bash scripts/install_mission_world.sh

# 2) 单轮：一键启动新SITL→运行→清理（约70–90s）
bash scripts/run_single_trial.sh original demo_original 1
bash scripts/run_single_trial.sh mpcc     demo_mpcc     1
bash scripts/run_single_trial.sh drl      demo_drl      1
# 原方法完整YOLO每3帧+KCF周期链路pilot：
bash scripts/run_single_trial.sh original demo_kcf 3

# 3) DRL训练与仿真消融（约5–6分钟CPU；输出 models/drl_* 与 results/drl_training/）
python3 scripts/train_drl_sac.py --demo-episodes 120 --bc-epochs 30 --online-steps 24000 \
    --update-after 800 --eval-every 2000 --actor-lr 3e-5 --bc-coef 15 --alpha-init 0.025

# 4) 25轮×3方法重复测试（每轮全新仿真；约1–1.5分钟/轮）
bash scripts/run_batch_trials.sh original 25 trials_original 1
bash scripts/run_batch_trials.sh mpcc     25 trials_mpcc     1
bash scripts/run_batch_trials.sh drl      25 trials_drl      1

# 5) 汇总指标、深度分析、图、报告、答辩文档
python3 scripts/analyze_trials.py
python3 scripts/aggregate_all_trials.py
python3 scripts/analyze_deep.py
python3 scripts/make_trials_all_figure.py
python3 scripts/make_all_trial_report.py
python3 scripts/fill_readme_stats.py        # 如重跑，按需填README旧占位（新README已填好）
python3 scripts/fill_defense_docs.py

# 6) 重新合成演示视频（需中文字体；默认 /mnt/c/Windows/Fonts/msyh*.ttc，可用 CJK_FONT_B/R 覆盖）
python3 scripts/make_mission_video.py --run trials_original_07 --out media/original_moving_landing_demo.mp4
python3 scripts/make_mission_video.py --run trials_mpcc_07     --out media/mpcc_moving_landing_demo.mp4
python3 scripts/make_mission_video.py --run <DRL代表轮>         --out media/drl_sac_demo.mp4

# 7) CPU-only测试（无需启动仿真）
python3 -m unittest discover -s tests -v
```

> 无 `ffmpeg` 系统包时 `pip install imageio-ffmpeg`（视频脚本用其自带二进制）。模型权重随仓库提供（YOLO 域适应 + DRL SAC actor），直接运行无需重训；重训流程见 `docs/METHODS.md` 与 `docs/DRL_PRACTICE.md`。批量脚本要求每轮全新 SITL；PX4 上电偶发 EKF 姿态未收敛由预检守卫识别，异常时直接中止并在 `results/diagnostics/` 留档（DRL 批次自动重试；原/MPCC 首跑异常已归档重跑）。

## 失败尝试与诚实边界

- 早期 try4（旧终端、旧姿态同步、YOLO每3帧+KCF）成功但落点约 0.315 m；后续版本加入捕获时姿态同步、终端视觉回归前馈、红板质心粗-精与盲降交接后，原方法落点降至厘米级。
- 原方法批次 `trials_original_04`、MPCC 批次 `trials_mpcc_09` 首跑时 PX4 上电初期 EKF 航向未收敛（yaw≈79.8°/−17.5°）起飞翻滚，属预检异常而非控制器失败；首跑日志归档 `results/diagnostics/`，加入预检姿态稳定守卫后重跑成功。DRL 批次如遇同类异常由 `run_batch_trials.sh` 自动归档重试；最终 25 轮有效结果与全部异常见 [docs/TRIALS_75.md](docs/TRIALS_75.md)。
- 更多失败链（旧模型误检紫车、无姿态补偿、帧姿态不同步、KCF 高机动框滞后、PX4 局部位姿跳变污染回归/在线速度、MPCC v4 批次 trial3 在线估计振荡、DRL 纯探索漂移/终止阈值/初始分布/观测噪声）见 `docs/METHODS.md`、`docs/DRL_PRACTICE.md` 与 `results/` 日志。

## 已知限制

- 仅验证**直道匀速 0.25 m/s** 目标；未覆盖变速/转弯/圆周/风扰/真实飞行。MPCC 的 `d` 取在线估计目标速度方向，转弯目标需改为预测路径切向并重调权重；DRL 训练目标速度范围也仅0.20–0.31 m/s直道。
- 终端 0.8 m 以下盲降依赖目标速度回归前馈与交接修正；若目标突然变速/转向，回归会滞后。相机几何/延迟传播在仿真中使用 Gazebo 位姿（充当 VIO/定位），实机需替换并验证噪声/延迟。
- DRL 为**特征级视觉** actor-critic，不是 raw-image 端到端；训练仿真为一阶速度环近似，真实 PX4 响应/延迟/视觉噪声存在 sim2real gap；安全/可解释性弱于解析方法，尚无 CBF/可达集硬保证。
- 逐帧 YOLO CPU 约 100–135 ms；GPU/TensorRT 可降延迟。阴影关闭为软渲染加速，训练/验证域与去阴影世界有轻微光照差异（25轮+YOLO验证仍稳定）。
- 仿真成功不代表真实飞行安全；实机需风扰、通信中断、复飞/避障保护等。

## License 与致谢

本项目采用 **[MIT License](LICENSE)** 开源。参考的同事方案 A（[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)，MIT）作为独立对照与落点量级参照；DRL 实践受 Ladosz et al. (RA-L 2024)、Shin et al. (RA-L 2026) 与 Romero et al. (T-RO 2026, Actor–Critic MPC) 启发，具体差异见 `docs/DRL_PRACTICE.md`；本项目任务设定、代码、实验与文档均为“移动车 A → 多车 → 移动目标车 B”场景的独立实现。工具链：PX4-Autopilot、Gazebo Harmonic、MAVSDK-Python、Ultralytics YOLO11n、OpenCV KCF、OSQP、PyTorch、SciPy/NumPy、Pandas/Matplotlib、Pillow、imageio-ffmpeg。欢迎 Issue/PR 扩展变速/转弯目标、风扰鲁棒性、AC-MPC 与真实飞行验证。
