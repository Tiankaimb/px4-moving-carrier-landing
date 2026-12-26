# PX4 SITL 移动车载起飞 → 多车搜索 → 移动中降落（原方法与 MPCC × 25 轮验证）

<p align="center">
  <a href="https://github.com/Tiankaimb/px4-moving-carrier-landing"><img src="https://img.shields.io/badge/GitHub-Tiankaimb%2Fpx4--moving--carrier--landing-181717?logo=github" alt="GitHub"/></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10"/>
  <img src="https://img.shields.io/badge/PX4-Autopilot%20v1.16.2-00A8E8" alt="PX4 v1.16.2"/>
  <img src="https://img.shields.io/badge/Gazebo-Harmonic%208.16-F58113" alt="Gazebo Harmonic"/>
  <img src="https://img.shields.io/badge/Vision-YOLO11n%20%2B%20KCF-00C853" alt="YOLO11n + KCF"/>
  <img src="https://img.shields.io/badge/Control-MPCC%20(OSQP)%20vs%20PI--D-E67E22" alt="MPCC vs PI-D"/>
  <img src="https://img.shields.io/badge/Trials-25%20per%20controller-2e9d6f" alt="25 trials per controller"/>
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"/>
</p>

> **一句话**：子无人机一开始停在**正在行驶的载车 A 车顶**并随车运动，直接从 A 车顶起飞；在空中从 5 辆行驶车辆中识别、锁定**目标车 B**；在 B 继续以 0.25 m/s 行驶时完成视觉跟踪、下降、触地，并先带动力随车共乘 3 s、再停桨继续验证 2 s 仍被 B 带着走。仓库给出**原方法（PI-D + 视觉速度前馈 + 低空精定位终端）**与 **MPCC（模型预测轮廓控制）**两套可复现实现、**各 25 次**重复闭环测试、演示视频与开源复现脚本。

- **GitHub 仓库**：https://github.com/Tiankaimb/px4-moving-carrier-landing
- **完整 25×2 轮逐轮数据与统计**：[docs/TRIALS_25.md](docs/TRIALS_25.md)
- **方法/公式/失败复盘/局限**：[docs/METHODS.md](docs/METHODS.md)

## 与同事方案 A 的区别（重要）

同事的方案 A：[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)（MIT）做的是 **固定起飞点 → 单个静止/圆周运动 UGV 平台** 的视觉跟踪降落（其 README：静止靶标落点约 4.3 cm；R=2.2 m 圆周 0.5 m/s 落点 11.6–17.6 cm；0.8 m/s 落点 30.4 cm；YOLO11n+ByteTrack vs YOLOv8n+KCF、低空粗-精靶心定位、五态 FSM、圆周弯道前馈等）。

本项目是**不同工况**：**移动载车 A 上起飞 → 5 车干扰中搜索目标 B → 在另一辆仍行驶的 B 上降落并随车保持**。方案 A 仅作为独立参考与移动平台落点量级参照，本仓库**未复制其源码**，采用不同的 Python + MAVSDK + Gazebo 技术栈；速度/路径/起飞方式均不同，指标不能直接等同比较。详见 [docs/METHODS.md](docs/METHODS.md)。

## 25 轮/方法 核心结果

受控协议：每轮**全新 PX4 SITL + Gazebo 实例**；同一多车世界/初始位姿/检测模型；两方法均使用**逐帧 YOLO11n（KCF 后备）**测量、相同的捕获时姿态时间戳同步与延迟传播、相同的预检姿态守卫、相同竖直高度剖面（4.1→2.0 m @0.24 m/s）与**共享终端策略**（视觉回归目标速度前馈 + 2.0→0.8 m 红板质心粗-精视觉引导 + 0.8→0 m 盲降交接误差比例修正）；唯一主动变量为水平控制器。成功判据：触地 + 带动力随车 3 s + 停桨随车 2 s，全过程水平偏差 <0.55 m、相对高度 <0.10 m。

| 指标（成功轮次统计；均值 ± 标准差，括号中位/范围） | 原方法 PI-D（25 轮） | MPCC（25 轮） |
|---|---:|---:|
| 完整任务成功次数 / 成功率 | **25/25（100.0%）** | **25/25（100.0%）** |
| 锁定后接近至水平误差 <0.25 m | 6.28 ± 1.50 s（中位 6.82；2.73–8.18） | 3.85 ± 1.35 s（中位 3.19；2.75–6.74） |
| 稳定跟踪+下降段 RMSE | 0.115 ± 0.039 m（中位 0.105；0.063–0.245） | 0.275 ± 0.035 m（中位 0.282；0.182–0.327） |
| 视觉引导下降段（4.1→2.0 m）RMSE | 0.135 ± 0.038 m（中位 0.137；0.071–0.202） | 0.272 ± 0.038 m（中位 0.282；0.181–0.323） |
| 终端段（2.0→0 m）最大水平误差 | 0.079 ± 0.030 m（中位 0.074；0.041–0.140） | 0.286 ± 0.120 m（中位 0.277；0.052–0.524） |
| **最终落点水平偏差（停桨随车 2 s 后）** | **0.067 ± 0.039 m（中位 0.062；0.010–0.162）** | **0.092 ± 0.085 m（中位 0.062；0.004–0.305）** |
| 最大倾角 | 9.95 ± 2.18°（中位 10.62；4.76–14.31） | 9.25 ± 0.61°（中位 9.32；7.57–10.46） |
| 随车阶段最大水平偏差 | 0.070 ± 0.038 m（中位 0.062；0.016–0.162） | 0.095 ± 0.084 m（中位 0.065；0.012–0.305） |
| MPCC QP 求解均值 / P95 | — | 6.21 / 7.12 ms（中位 5.99 ms） |
| 平均感知耗时（wall） | 108.1 ± 8.6 ms（中位 104.5；95.8–126.9） | 107.0 ± 4.1 ms（中位 105.9；101.4–115.8） |

**结论**：
- **原方法达到同事移动平台量级**：25/25 成功，最终落点偏差均值 **6.7 cm**、中位 **6.2 cm**、95% 分位 **12.9 cm**、范围 0.95–16.2 cm；早期 0.3 m 级版本经终端视觉回归前馈 + 低空红板粗-精定位 + 盲降交接后大幅提升。作为参照，同事方案 A 单个 UGV 圆周 0.5 m/s 落点为 11.6–17.6 cm——但本任务目标为直道 0.25 m/s，且含移动车载起飞/多车干扰/随车保持，**不是同一工况的直接对比**，仅说明落点精度处于同一量级。
- **MPCC 对照**：25/25 成功；接近更快（锁定到 <0.25 m 用时 3.85 s vs 原方法 6.28 s）、最大倾角更低（9.25° vs 9.95°），最终落点中位数与原方法相同（6.2 cm），但均值/尾部更大（均值 9.2 cm、范围 0.4–30.5 cm）；下降段出现更明显的横向振荡（RMSE 0.272 m vs 原方法 0.135 m）。原因：高 RTF 设置下固定权重/固定模型的 MPCC 对速度环延迟与执行滞后更敏感，横向欠阻尼振荡（周期约 3 s）；原方法带显式实际速度阻尼 `kd·v_actual` 且 PI 参数经调优，下降更平稳。终端粗-精视觉与交接修正仍把两种方法的最终落点压到厘米级（MPCC 中位 6.2 cm）。MPCC 依赖逐帧准确检测（KCF 周期锚定在高机动下会框滞后）。详见 [TRIALS_25.md](docs/TRIALS_25.md) 与 [METHODS.md](docs/METHODS.md)。
- 原方法完整 **YOLO 每 3 帧 + KCF 逐帧** 周期链路也单独验证成功（`orig_kcf_1`，最终 0.337 m；视频 `media/original_yolo_kcf_demo.mp4`）；25 轮基准中两方法统一逐帧 YOLO 以隔离控制器变量。

![25轮重复测试对比](results/trials25_comparison.png)

![逐轮落点稳定性](results/trials25_per_trial.png)

## 演示视频

| 视频 | 内容 |
|---|---|
| **[原方法演示（代表轮）](media/original_moving_landing_demo.mp4)** | PI-D + 视觉速度前馈 + 回归终端前馈 + 低空红板质心粗-精终端；真实机载相机、YOLO 框、俯视真值态势图、实时指标 |
| **[MPCC 演示（代表轮）](media/mpcc_moving_landing_demo.mp4)** | 逐帧 YOLO + 长窗口目标速度估计 + MPCC（N=20，OSQP）+ 共享精细终端 |
| [原方法 + YOLO每3帧/KCF 周期链路（pilot）](media/original_yolo_kcf_demo.mp4) | 早期 `orig_kcf_1` 验证：画面可见 YOLO 绿框 / KCF 橙框交替（此轮最终偏差 0.337 m） |
| [更早基线（try4，2026-12-25）](media/工况一_移动车载起飞_多车搜索_移动中降落.mp4) | 第一版成功告警视频；旧终端/旧姿态同步；保留作历史对照 |

> 视频按仿真时间 10 fps 回放；去阴影世界 + 多线程 llvmpipe 软渲染下闭环 RTF≈0.9–1.0（墙钟约 1.0–1.4×仿真时间）。

![MPCC 关键帧](media/poster_mpcc.jpg)

## 方法要点

### 原方法（PI-D + 视觉速度前馈 + 共享精细终端）
- 水平：`v_cmd = kp·e + I - kd·v_actual`，`kp=1.0, ki=0.36, kd=0.10`，`|v_cmd|≤1.35 m/s`；`e` 为捕获时姿态/延迟补偿后的视觉相对位置误差（NED）。
- 竖直：P 控 4.1 m 悬停；稳定后 0.24 m/s 斜坡下降至 2.0 m。
- 终端（与 MPCC 共用）：`h∈[2.05,3.60] m` 视觉回归目标速度前馈 → `2.0→0.8 m` 红板掩膜质心粗-精视觉引导 → `0.8→0 m` 盲降交接（`v=v_t_reg+k·e_last`，`k=0.27 1/s`，`kT≈1`）。
- 预检姿态稳定守卫：`|roll|,|pitch|<3.5°`、`yaw∈[88°,104°]` 连续 1 s 仿真时间；规避 PX4 上电偶发 EKF 姿态未收敛导致的起飞翻滚。

### MPCC（`pv/mpcc.py`）
- 相对运动预测 `N=20` 步、`Δt=0.10 s`、`τ_v=0.16 s`；目标路径切向 `d=v_t/||v_t||`，误差分解为轮廓 `e_c=d⊥ᵀe` 与滞后 `e_l=dᵀe`。
- 代价：`q_c=4.0, q_l=1.2` + 终端×3；控制相对前馈 `q_u=0.30`、增量平滑 `q_du=1.0`；每轴速度约束 `±0.95 m/s`；40 维 QP 用 OSQP 每周期求解并执行首步。
- 在线目标速度：视觉偏移+世界位姿（仿真中充当 VIO/定位）组成目标位置，8 s 滑窗线性回归 + EMA α=0.15；高度<2.5 m 冻结；终端前馈改用 5.2 回归（与视觉精定位一致）。窗口与 α 经离线对比选定；使用 PX4 局部位姿在快 RTF 下偶发跳变导致过振荡（见 METHODS 失败复盘）。

### 感知与几何（两方法共用）
- **多车域适应 YOLO11n**：120 正（目标红 H 在不同画内位置）+100 难负（彩色干扰车/载车甲板）；微调 26 epochs；val P 0.997 / R 1.000 / mAP50 1.000 / mAP50-95 0.838；try1 的 333 张纯干扰车旧帧原始检测框 0；外加红板像素占比 ≥10% 门控。
- **捕获时姿态同步 + 延迟传播**：相机 `header.stamp`（捕获仿真时间）+ 50 Hz `dynamic_pose/info` 位姿时间戳插值 → 射线与车顶平面求交；标定飞行显示 2D 偏移误差从 0.167 m（P95 0.539）降到 **0.080 m（P95 0.188）**。
- **低空红板质心**：2.0→0.8 m 红色掩膜 bbox 中心作为近距离地标；0.82 m 时约 229×199 px 仍完整可见；80 轮（25×2 + 试飞）验证了该几何/颜色精定位的有效性。

## 仓库结构

```
px4_vehicle_mission/
├── README.md / LICENSE / requirements.txt
├── docs/
│   ├── METHODS.md               # 方法、公式、与方案A区别、失败复盘、局限
│   └── TRIALS_25.md             # 25×2 轮自动生成报告（逐轮表+汇总）
├── pv/
│   ├── gz_io.py                 # Gazebo 相机/带捕获时间戳位姿历史/车辆速度
│   ├── flight.py                # MAVSDK 缓存遥测 + 起飞/Offboard 速度/停桨
│   ├── yolo_kcf.py              # YOLO11n + KCF + 红板门控
│   └── mpcc.py                  # MPCC QP 控制器 + 长窗口目标速度估计器
├── scripts/
│   ├── make_mission_world.py    # 多车世界生成（去阴影快速渲染）
│   ├── install_mission_world.sh # 安装到 PX4-Gazebo（PX4_DIR 可覆盖）
│   ├── run_mission.py           # 状态机 --controller original|mpcc --yolo-period
│   ├── run_single_trial.sh      # 一键重启仿真+单轮
│   ├── run_batch_trials.sh      # N 轮重复测试（每轮全新实例）
│   ├── analyze_mission.py / analyze_trials.py
│   ├── aggregate_trials.py / make_trials25_figure.py / make_trial_report.py
│   ├── make_comparison.py / make_mission_video.py
│   ├── collect_traffic_data.py / build_traffic_dataset.py / train_traffic_yolo.py / eval_traffic_yolo.py
│   └── probe_tilt.py / probe_carry.py / probe_takeoff.py
├── tests/test_mpcc.py, test_geometry.py    # CPU-only单元/回归测试（6项）
├── models/{traffic_yolo11n.pt, landing_pad_yolo11n_base.pt}
├── data/traffic_yolo/           # raw + dataset (YOLO格式) + metadata
├── worlds/traffic_mission.sdf
├── results/
│   ├── trials_25_metrics.csv / trials_25_summary.json
│   ├── trials25_comparison.png / trials25_per_trial.png
│   ├── tilt_probe/tilt_probe.csv / traffic_yolo_eval.json / mission_metrics.json
│   ├── batch_trials_*.log / trials_*.log / comparison*.csv/.png
│   └── runs/<run>/{log.csv,summary_raw.json,config.json,rawframes/}  # rawframes 未纳入Git（大）
└── media/                       # 演示视频、封面
```

## 复现步骤（WSL2 Ubuntu 22.04）

环境：PX4-Autopilot v1.16.2（`~/PX4-Autopilot`）、Gazebo Harmonic 8.16（含 `gz.msgs10`/`gz.transport13` Python 绑定）、Mesa llvmpipe 软渲染；WSLg 无独显时用 `HEADLESS=1` 即可下视相机离屏渲染。代码通过脚本相对路径定位项目，无需硬编码用户目录（可用 `PX4_DIR` 指定 PX4）。

```bash
# 0) Python依赖（建议虚拟环境；mavsdk 2.8.4 配 protobuf 3.20.1 以兼容 gazebo pb2）
cd ~/px4_vehicle_mission        # 或任意 clone 路径
pip install -r requirements.txt

# 1) 生成并安装多车世界（一次性；已关闭阴影提升软渲染RTF）
python3 scripts/make_mission_world.py
bash scripts/install_mission_world.sh

# 2) 单轮：一键启动新SITL→运行→清理（默认原方法、逐帧YOLO；约70–90s）
bash scripts/run_single_trial.sh original demo_original 1
bash scripts/run_single_trial.sh mpcc     demo_mpcc     1
# 或原方法完整YOLO每3帧+KCF周期链路：
bash scripts/run_single_trial.sh original demo_kcf 3

# 3) 25轮×2方法重复测试（每轮全新仿真；串行约1–1.5分钟/轮，总计约50–70分钟）
bash scripts/run_batch_trials.sh original 25 trials_original 1
bash scripts/run_batch_trials.sh mpcc     25 trials_mpcc     1

# 4) 汇总指标、统计、图、报告
python3 scripts/analyze_trials.py
python3 scripts/aggregate_trials.py
python3 scripts/make_trials25_figure.py
python3 scripts/make_trial_report.py
# 另: python3 scripts/make_comparison.py 生成 pilot 对照图

# 5) 重新合成演示视频（需中文字体；默认 /mnt/c/Windows/Fonts/msyh*.ttc，可用 CJK_FONT_B/R 覆盖）
python3 scripts/make_mission_video.py --run <代表轮run> --out media/original_moving_landing_demo.mp4
python3 scripts/make_mission_video.py --run <代表轮run> --out media/mpcc_moving_landing_demo.mp4

# 6) CPU-only测试（无需启动仿真）
python3 -m unittest discover -s tests -v
```

> 无 `ffmpeg` 系统包时 `pip install imageio-ffmpeg`（视频脚本使用其自带二进制）。相机模型为旧项目安装的 320×240@10 Hz `mono_cam`（`x500_mono_cam_down`）；若你的 PX4 源码里相机分辨率不同，请对齐 `pv/yolo_kcf.py` 的 `IMG_W/IMG_H/FOCAL_PX` 与 `make_mission_world.py` 相机配置。模型权重已随仓库提供，直接运行无需重训；重训流程见 `docs/METHODS.md` 第3节。

## 与原方法早期版本/失败尝试

- 早期 try4（旧终端、旧姿态同步、YOLO每3帧+KCF）虽成功但落点约 0.315 m；后续 25 轮版本加入捕获时姿态同步、终端视觉回归前馈、红板质心粗-精与盲降交接后，原方法落点降至厘米级。
- 25 轮原方法首轮批次中 `trials_original_04` 因 PX4 上电初期 yaw≈79.8°/roll≈−3.2° 时提前起飞导致翻滚（搜索失败）；加入预检姿态稳定守卫后重跑成功。该异常及重跑在 [docs/TRIALS_25.md](docs/TRIALS_25.md) 中如实记录；所有其他轮次均保留原始日志，未删除失败记录。
- 更多失败链（旧模型误检紫车、无姿态补偿、帧姿态不同步、KCF 高机动框滞后、PX4 局部位姿跳变污染回归/在线速度）见 `docs/METHODS.md` 第8节及 `results/runs/`。

## 已知限制

- 仅验证**直道匀速 0.25 m/s** 目标；未覆盖变速/转弯/圆周/风扰/真实飞行。MPCC 的 `d` 取在线估计目标速度方向，转弯目标需改为预测路径切向并重调权重。
- 终端 0.8 m 以下盲降依赖目标速度回归前馈与交接修正；若目标突然变速/转向，回归会滞后。目标速度回归与相机几何补偿在仿真中使用 Gazebo 位姿（充当 VIO/定位），实机需替换并验证噪声/延迟。
- 逐帧 YOLO CPU 约 100–135 ms；GPU/TensorRT 可降延迟。阴影关闭为软渲染加速，训练/验证域与去阴影世界有轻微光照差异（25 轮+YOLO验证仍稳定）。
- 仿真成功不代表真实飞行安全；实机需风扰、通信中断、复飞/避障保护等。

## License 与致谢

本项目采用 **[MIT License](LICENSE)** 开源。参考的同事方案 A（[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)，MIT）作为独立对照与落点量级参照；本项目任务设定、代码、实验与文档均为“移动车 A → 多车 → 移动目标车 B”场景的独立实现。工具链：PX4-Autopilot、Gazebo Harmonic、MAVSDK-Python、Ultralytics YOLO11n、OpenCV KCF、OSQP、SciPy/NumPy、Pandas/Matplotlib、Pillow、imageio-ffmpeg。欢迎 Issue/PR 扩展变速/转弯目标、风扰鲁棒性与真实飞行验证。
