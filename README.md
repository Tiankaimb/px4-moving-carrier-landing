# PX4 SITL 移动车载起飞 → 多车搜索 → 移动中降落（原方法与 MPCC 对比）

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10"/>
  <img src="https://img.shields.io/badge/PX4-Autopilot%20v1.16.2-00A8E8" alt="PX4 v1.16.2"/>
  <img src="https://img.shields.io/badge/Gazebo-Harmonic%208.16-F58113" alt="Gazebo Harmonic"/>
  <img src="https://img.shields.io/badge/Vision-YOLO11n%20%2B%20KCF-00C853" alt="YOLO11n + KCF"/>
  <img src="https://img.shields.io/badge/Control-MPCC%20(OSQP)%20vs%20PI--D-E67E22" alt="MPCC vs PI-D"/>
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"/>
</p>

> **一句话**：子无人机一开始停在**正在行驶的载车 A 车顶**并随车运动，直接从 A 车顶起飞；在空中从 5 辆行驶车辆中识别、锁定**目标车 B**；在 B 继续以 0.25 m/s 行驶时完成视觉跟踪、下降、触地，并先带动力随车共乘 3 s、再停桨继续验证 2 s 仍被 B 带着走。仓库同时给出**原方法（PI-D + 视觉速度前馈）**与 **MPCC（模型预测轮廓控制）**两套可复现实现、受控对比实验、演示视频与开源复现脚本。

## 与同事方案 A 的关系（重要）

同事的方案 A：[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)（MIT License）做的是 **固定起飞点 → 单个静止/圆周运动 UGV 平台** 的视觉跟踪降落（YOLO11n+ByteTrack vs YOLOv8n+KCF、低空靶心精定位、五态 FSM、圆周弯道前馈等）。

本项目是**不同工况**：**移动载车 A 上起飞 → 5 车中搜索目标 → 在另一辆仍行驶的目标车 B 上降落**。方案 A 作为独立参考和对照，本仓库**未复制其源码**，采用不同的 Python + MAVSDK + Gazebo 技术栈；二者指标不直接互换。详细比较、方法公式与全部实验复盘见 **[docs/METHODS.md](docs/METHODS.md)**。

## 演示视频

| 视频 | 内容 | 结果 |
|---|---|---|
| **[MPCC 方法演示（推荐先看）](media/mpcc_moving_landing_demo.mp4)** | 运行 `mpcc6`：逐帧 YOLO 测量 + 在线视觉速度估计 + MPCC（N=20，OSQP）跟踪/下降/移动中降落；含真实机载相机、YOLO 框、俯视真值态势图、实时指标 | **成功**；最终水平偏差 **0.060 m**，相对车顶高度 0.74 mm |
| **[原方法演示：YOLO每3帧 + KCF逐帧](media/original_yolo_kcf_demo.mp4)** | 运行 `orig_kcf_1`：PI-D + 视觉速度前馈 + 终端共速下降；机载画面可见 YOLO 绿框 / KCF 橙框交替 | **成功**；最终水平偏差 **0.337 m** |
| [早期基线视频（try4，旧姿态同步）](media/工况一_移动车载起飞_多车搜索_移动中降落.mp4) | 2026-12-25 第一版成功告警视频；原方法 + YOLO每3帧/KCF，未使用捕获时姿态时间戳同步 | 成功；最终 0.315 m（姿态/延迟补偿升级前） |

> 视频按仿真时间 10 fps 回放；Mesa llvmpipe 软件渲染下实时因子约 0.55×。

![关键帧：YOLO逐帧测量+MPCC跟踪](media/poster_mpcc.jpg)

## 核心结果：原方法 vs MPCC（同一工况、同一感知）

受控对比设置：同一多车世界/初始位姿/检测模型；两种控制器均采用**逐帧 YOLO（KCF 后备）**测量、相同的捕获时姿态时间戳同步与延迟补偿、相同竖直高度剖面与终端共速前馈、相同成功判据；唯一变量为水平控制器。每组重复 2 次，**均 2/2 成功**（含停桨后随车保持 2 s）。详细设置与失败复盘见 [docs/METHODS.md](docs/METHODS.md)。

| 指标（均值 ± 标准差；括号为两轮） | 原方法 PI-D（n=2） | MPCC（n=2） |
|---|---:|---:|
| 完整任务成功率（含停桨随车 2 s） | 2/2 | 2/2 |
| 锁定后自动接近到水平误差 <0.25 m | 4.04 ± 0.50 s (3.68, 4.39) | **2.83 ± 0.07 s** (2.78, 2.88) |
| 稳定跟踪+下降段 RMSE | 0.130 ± 0.011 m | **0.129 ± 0.005 m** |
| 视觉引导下降段 RMSE | 0.135 ± 0.016 m | **0.128 ± 0.004 m** |
| 终端盲降段最大水平误差 | 0.333 ± 0.012 m | **0.140 ± 0.107 m** (0.215, 0.064) |
| **停桨后最终落点水平偏差** | 0.345 ± 0.022 m (0.330, 0.361) | **0.139 ± 0.112 m** (0.218, 0.060) |
| 最终相对车顶高度 | 1.33 / 0.63 mm | 1.51 / 0.74 mm |
| 最大倾角 | 9.78° / 10.07° | 9.08° / 9.70° |
| 触地后保持时长（带动力 3 s + 停桨 2 s） | 5.02 / 5.00 s | 5.00 / 5.00 s |
| MPCC QP 求解均值 / P95 | — | 9.96 ms / 14.63 ms（CPU，100% solved） |
| 平均捕获→控制延迟（仿真） | 114 ms | 115 ms |

**结论**：两种方法都完成车对车移动起降；MPCC 把接近时间缩短约 **30%**，并把最终落点偏差均值从 **0.345 m 降到 0.139 m**（约 −60%），代价是倾角活动度略大、需要逐帧准确检测。

补充验证：原方法完整 **YOLO每3帧 + KCF逐帧** 周期链路 `orig_kcf_1` 同样成功（最终 0.337 m，YOLO 43 帧 + KCF 85 帧，视觉偏移 RMSE 0.103 m，感知计算均值 44 ms）。早期失败尝试（旧模型追错紫车、未补偿倾斜振荡、KCF 在 MPCC 高机动下框滞后、终端视觉回归噪声等）均已保留日志并在文档中复盘。

![原方法 vs MPCC 对比](results/comparison_original_vs_mpcc.png)

![落点阶段俯视轨迹](results/landing_trajectories.png)

## 方法要点

### 原方法（PI-D + 视觉速度前馈 + 终端共速下降）
- 水平：`v_cmd = kp·e + I - kd·v_actual`，`kp=1.0, ki=0.36, kd=0.10`，`|v_cmd|≤1.35 m/s`；`e` 为视觉估计的相对位置误差（NED）。
- 竖直：P 控 4.1 m 悬停；锁定稳定后按 0.24 m/s 斜坡下降到 2.0 m；终端 0.22 m/s 盲降。
- 终端前馈：在稳定下降窗口 `h∈[2.05,3.45] m` 对 PX4 实测 NED 速度取均值（此时与 B 基本共速），冻结用于盲降段。

### MPCC（模型预测轮廓控制，`pv/mpcc.py`）
- 在目标相对系预测 `N=20` 步、`Δt=0.10 s` 的误差与速度；速度环建模为一阶惯性 `τ_v=0.16 s`。
- 将 `e` 沿目标速度方向 `d` 分解：轮廓误差 `e_c=d⊥ᵀe`（横向偏离目标路径）与滞后误差 `e_l=dᵀe`（沿路径偏差）；**轮廓权重更高**（`q_c=4.0, q_l=1.2`），同时惩罚 `||u-v_t||²`（`q_u=0.30`）与指令增量（`q_du=1.0`），终端误差加权 ×3。
- 每步求解带盒约束 `|u_n|,|u_e|≤0.95 m/s` 的 40 维凸 QP（OSQP），只执行首步指令（滚动时域）。实测 QP 求解 9–11 ms。
- 在线目标速度 `v_t`：视觉相对偏移 + 捕获时姿态同步补偿后，对最近 0.9 s 目标位置回归并 EMA 平滑（α=0.25），高度 <2.5 m 停止更新；终端盲降段使用与原方法相同的稳定窗口实测速度均值。

### 感知与几何（两方法共用）
- **多车域适应 YOLO11n**：原模型在灰色地面红板上训练，用于多车时误检紫色干扰车；采集 120 正 + 100 难负样本微调 26 epochs，val P 0.997 / R 1.000 / mAP50 1.000 / mAP50-95 0.838；try1 的 333 张纯干扰车旧帧原始检测框为 0；另加红板像素占比 ≥10% 门控。
- **姿态/时间同步**：使用 Gazebo 相机 `header.stamp`（捕获仿真时间）+ `/dynamic_pose/info` 的 50 Hz 时间戳四元数做位姿插值，把像素射线按捕获时刻姿态旋转到世界系后与车顶平面求交；再补偿捕获→当前时刻的无人机位移与目标运动（延迟约 0.11 s 仿真）。倾斜标定飞行显示 2D 偏移误差从 0.167 m（P95 0.539 m）降到 **0.080 m（P95 0.188 m）**。
- **感知-控制带宽匹配**：MPCC 高机动时 OpenCV KCF 在每帧 ~30 px 图像位移下会框滞后约一帧，导致测量噪声；MPCC 最终采用逐帧 YOLO（KCF 仅作漏检后备）。原方法周期 YOLO+KCF 仍稳定工作。

## 仓库结构

```
px4_vehicle_mission/
├── README.md / LICENSE / requirements.txt
├── docs/METHODS.md              # 详细方法、公式、与方案A区别、实验复盘、限制
├── pv/
│   ├── gz_io.py                 # Gazebo 相机/50Hz 带时间戳位姿/车辆速度接口
│   ├── flight.py                # MAVSDK 遥测缓存 + 起飞/Offboard 速度/停桨
│   ├── yolo_kcf.py              # YOLO11n + KCF + 红板门控
│   └── mpcc.py                  # MPCC QP 控制器 + 视觉目标速度估计器
├── scripts/
│   ├── make_mission_world.py    # 生成多车世界 SDF
│   ├── install_mission_world.sh # 安装到 PX4-Gazebo 世界目录（支持 PX4_DIR）
│   ├── run_mission.py           # 完整任务状态机（--controller original|mpcc）
│   ├── analyze_mission.py       # 指标统计 → results/mission_metrics.json
│   ├── make_comparison.py       # 对照 CSV + 图
│   ├── make_mission_video.py    # 演示视频合成（机载相机+态势图+指标）
│   ├── collect_traffic_data.py / build_traffic_dataset.py / train_traffic_yolo.py / eval_traffic_yolo.py
│   ├── probe_tilt.py / probe_carry.py / probe_takeoff.py   # 标定/可行性探针
│   └── run_single_trial.sh      # 一键：重启仿真+运行一轮+清理（可选）
├── tests/test_mpcc.py           # CPU-only 单元测试（QP方向/闭环收敛/速度估计）
├── models/
│   ├── traffic_yolo11n.pt       # 多车域适应最终权重
│   └── landing_pad_yolo11n_base.pt # 原地面红板基座权重（域适应起点）
├── data/traffic_yolo/           # 多车域数据（dataset 划分 + raw 元数据/图像）
├── worlds/traffic_mission.sdf
├── results/
│   ├── comparison.csv / comparison_summary.csv / comparison_original_vs_mpcc.png
│   ├── landing_trajectories.png / mission_metrics.json / traffic_yolo_eval.json
│   ├── tilt_probe/tilt_probe.csv    # 倾斜标定原始数据
│   └── runs/<run>/{log.csv,summary_raw.json,config.json}   # 全部试验日志（rawframes 未入库，体积大）
└── media/                       # 演示视频、封面帧
```

## 复现步骤（WSL2 Ubuntu 22.04）

环境：PX4-Autopilot v1.16.2（`~/PX4-Autopilot`）、Gazebo Harmonic 8.16（含 `gz.msgs10` / `gz.transport13` Python 绑定）、无独显可用 Mesa llvmpipe 软渲染。若你的项目不在 `~/px4_vehicle_mission`，把仓库放到任意目录并设置 `PX4_DIR`；代码中的项目路径已改为相对脚本位置。

```bash
# 0) 依赖（建议虚拟环境；mavsdk 2.8.4 需 protobuf 3.20.1 以兼容 gazebo pb2）
cd ~/px4_vehicle_mission
pip install -r requirements.txt

# 1) 生成并安装多车世界（一次性）
python3 scripts/make_mission_world.py
bash scripts/install_mission_world.sh      # 可用 PX4_DIR=... 覆盖

# 2) 启动自定义 SITL（建议使用软件渲染；需要 WSLg/X 时去掉 HEADLESS=1）
cd ~/PX4-Autopilot
LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe HEADLESS=1 \
  PX4_GZ_WORLD=traffic_mission PX4_GZ_MODEL_POSE=0,0,0.428 \
  make px4_sitl gz_x500_mono_cam_down

# 3) 另开终端运行完整任务（约 100 s 墙钟 / 44 s 仿真时间）
cd ~/px4_vehicle_mission
# MPCC（逐帧 YOLO，KCF 后备）
OMP_WAIT_POLICY=PASSIVE python3 -W ignore -u scripts/run_mission.py \
  --controller mpcc --yolo-period=1 --run-name mpcc6
# 或原方法（完整 YOLO每3帧 + KCF逐帧）
OMP_WAIT_POLICY=PASSIVE python3 -W ignore -u scripts/run_mission.py \
  --controller original --run-name orig_kcf_1
# 或受控对照的原方法（逐帧 YOLO）
# --controller original --yolo-period=1 --run-name orig_y1_1

# 4) 指标与对比图
python3 scripts/analyze_mission.py mpcc6 orig_kcf_1 orig_y1_1 orig_y1_2 mpcc5 try4
python3 scripts/make_comparison.py

# 5) 重新合成演示视频（需要中文字体；默认读 /mnt/c/Windows/Fonts/msyh*.ttc，可用 CJK_FONT_B/CJK_FONT_R 覆盖）
python3 scripts/make_mission_video.py --run mpcc6 --out media/mpcc_moving_landing_demo.mp4
python3 scripts/make_mission_video.py --run orig_kcf_1 --out media/original_yolo_kcf_demo.mp4

# 6) 单元测试（不需启动仿真）
python3 -m unittest discover -s tests -v
```

> 无 `ffmpeg` 系统包时 `pip install imageio-ffmpeg` 即可（视频脚本使用其自带 ffmpeg 二进制）。
> 默认相机模型为旧项目安装的 320×240@10 Hz `mono_cam`（`x500_mono_cam_down`）；若你的 PX4 源码中该模型分辨率不同，请按 `pv/yolo_kcf.py` 中 `IMG_W/IMG_H/FOCAL_PX` 与 `make_mission_world.py` 的相机配置对齐。`models/` 已包含最终权重，直接运行无需重新训练；重训见 `docs/METHODS.md`。

## 已知限制

- 当前验证目标为**直道匀速 0.25 m/s**；未覆盖变速/转弯/圆周目标、风扰与真实飞行。MPCC 的路径切向 `d` 用在线估计的 `v_t` 方向，转弯目标需进一步改为预测路径切向并重调权重。
- 终端 2 m 以下为盲降段，依赖稳定窗口实测速度均值；其估计误差 ±0.02 m/s 会导致约 0.2 m 级落点漂移（原方法两轮落点 0.330/0.361 m，MPCC 0.218/0.060 m 也体现此随机性）。
- 逐帧 YOLO 在 CPU 上约 100 ms wall/帧，推荐 GPU 或 TensorRT 部署以降低延迟；Mesa 软渲染 RTF≈0.55，视频按仿真时间回放。
- 相机近似针孔模型，未单独标定相机光心/原点偏置，视觉偏移存在约 5–6 cm 静态偏差。
- 仿真成功不代表真实飞行安全；实机需加入风扰/通信中断/复飞保护等。

## License 与致谢

本项目采用 **[MIT License](LICENSE)** 开源。参考的同事方案 A（[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)，MIT）作为独立对照；本项目任务设定、代码、实验与文档均为“移动车 A → 多车 → 移动目标车 B”场景的独立实现。欢迎提 Issue/PR 扩展变速/转弯目标、风扰鲁棒性与真实飞行验证。
