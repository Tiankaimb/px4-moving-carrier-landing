# PX4 SITL 移动车载起飞 → 多车搜索 → 移动中降落（PI-D / MPCC / DRL-SAC / AC-MPC × 25 轮 = 100 轮）

<p align="center">
  <a href="https://github.com/Tiankaimb/px4-moving-carrier-landing"><img src="https://img.shields.io/badge/GitHub-Tiankaimb%2Fpx4--moving--carrier--landing-181717?logo=github" alt="GitHub"/></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10"/>
  <img src="https://img.shields.io/badge/PX4-Autopilot%20v1.16.2-00A8E8" alt="PX4 v1.16.2"/>
  <img src="https://img.shields.io/badge/Gazebo-Harmonic%208.16-F58113" alt="Gazebo Harmonic"/>
  <img src="https://img.shields.io/badge/Vision-YOLO11n%20%2B%20KCF-00C853" alt="YOLO11n + KCF"/>
  <img src="https://img.shields.io/badge/Control-PI--D%20%7C%20MPCC%20%7C%20DRL--SAC%20%7C%20AC--MPC%20(paper2)-E67E22" alt="Controllers"/>
  <img src="https://img.shields.io/badge/Trials-4%20controllers%20%C3%97%2025%20%3D%20100-2e9d6f" alt="100 trials"/>
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"/>
</p>

> **一句话**：子无人机一开始停在**正在行驶的载车 A 车顶**并随车运动，直接从 A 车顶起飞；在空中从 5 辆行驶车辆中识别、锁定**目标车 B**（红色 H 圆板）；在 B 继续以 0.25 m/s 行驶时完成视觉跟踪、下降、触地，并先带动力随车共乘 3 s、再停桨继续验证 2 s 仍被 B 带着走。仓库给出四套可复现控制器：**原方法（PI-D + 视觉速度前馈 + 精细终端）**、**MPCC（模型预测轮廓控制）**、**DRL v1：DRL-SAC（视觉几何→三维速度 actor-critic）**、以及按论文2改进的 **DRL v2：AC-MPC（神经代价图 + 可微 MPC 最后一层 + PPO + MPVE）**；每套 25 次同任务真实闭环，共 **100 轮**，附开源复现、视频、统计与答辩文档。

- **GitHub 仓库**：https://github.com/Tiankaimb/px4-moving-carrier-landing
- **100 轮四方法数据、统计与深度分析**：[docs/TRIALS_100.md](docs/TRIALS_100.md)（历史 75 轮三方法：[docs/TRIALS_75.md](docs/TRIALS_75.md)）
- **论文2 AC-MPC 改进实践（DRL v2）**：[docs/ACMPC_PRACTICE.md](docs/ACMPC_PRACTICE.md)
- **DRL v1 实践记录**：[docs/DRL_PRACTICE.md](docs/DRL_PRACTICE.md) ｜ **方法/公式/失败复盘/局限**：[docs/METHODS.md](docs/METHODS.md)
- **答辩知识储备**：[docs/DEFENSE_KNOWLEDGE.md](docs/DEFENSE_KNOWLEDGE.md)（含第16节 AC-MPC 增补） ｜ **最终答辩手册**：[docs/DEFENSE_HANDBOOK.md](docs/DEFENSE_HANDBOOK.md)（含第13节 AC-MPC 增补）

## 与同事方案 A 的区别（重要）

同事方案 A：[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)（MIT）做的是**固定起飞点 → 单个静止/圆周运动 UGV** 的视觉跟踪降落（README：静止约 4.3 cm；R=2.2 m 圆周 0.5 m/s 落点 11.6–17.6 cm；0.8 m/s 30.4 cm；YOLO11n+ByteTrack vs YOLOv8n+KCF、粗-精靶心定位、五态 FSM 等）。

本项目是**不同且更完整的工况**：**移动载车 A 上起飞 → 5 车干扰中搜索目标 B → 在另一辆仍行驶的 B 上降落并随车保持**。方案 A 仅作为独立参考与移动平台落点量级参照，本仓库**未复制其源码**，采用 Python + MAVSDK + Gazebo 技术栈；速度/路径/起飞方式不同，指标不能直接等同比较。

## 25 轮/方法 核心结果（四方法共 100 轮真实闭环）

受控协议：每轮**全新 PX4 SITL + Gazebo 实例**；同一多车世界/初始位姿/检测模型；四方法统一**逐帧 YOLO11n（KCF 后备）**、相同的捕获时姿态时间戳同步与延迟传播、相同的预检姿态守卫、相同高度剖面（4.1→2.0 m @0.24 m/s）与**共享终端策略**（视觉回归目标速度前馈 + 2.0→0.8 m 红板质心粗-精视觉引导 + 0.8→0 m 盲降交接误差比例修正）。原方法与 MPCC 在 track/descent 使用解析/优化控制器；DRL-SAC 用 19 维视觉几何+遥测观测输出三维速度；**AC-MPC（DRL v2）**用 21 维观测→神经代价图→10 步可微视觉伺服 MPC（输入约束）→首步三维速度，并用 PPO+MPVE 训练。DRL-SAC/AC-MPC 高度参考下限延伸至 1.80 m 以稳定穿过 2.06 m 终端触发，终端共享逻辑不变。成功判据：触地 + 带动力随车 3 s + 停桨随车 2 s，全过程水平偏差 <0.55 m、相对高度 <0.10 m。

| 指标（成功轮次统计；均值 ± 标准差，括号中位/P95） | 原方法 PI-D（25） | MPCC（25） | DRL v1 SAC（25） | **DRL v2 AC-MPC（25）** |
|---|---:|---:|---:|---:|
| 完整任务成功次数 / 成功率 | **25/25（100%）** | **25/25（100%）** | **25/25（100%）** | **25/25（100.0%）** |
| 最终落点水平偏差（停桨随车 2 s 后） | **0.067 ± 0.039 m**（中位 0.062；P95 0.129） | 0.092 ± 0.085 m（中位 0.062；P95 0.255） | 0.082 ± 0.056 m（中位 0.063；P95 0.198） | 0.077 ± 0.051 m（中位 0.076；范围 0.018–0.234；P95 0.159） |
| 终端段（2.0→0 m）最大水平误差 | 0.079 ± 0.030 m（中位 0.074） | 0.286 ± 0.120 m（中位 0.277） | 0.246 ± 0.096 m（中位 0.237） | 0.164 ± 0.053 m（中位 0.172；范围 0.055–0.267；P95 0.235） |
| 视觉引导下降段（4.1→2.0 m）RMSE | **0.135 ± 0.038 m**（中位 0.137） | 0.272 ± 0.038 m（中位 0.282） | 0.383 ± 0.040 m（中位 0.378） | 0.119 ± 0.023 m（中位 0.122；范围 0.080–0.169；P95 0.155） |
| 锁定后接近至水平误差 <0.25 m | 6.28 ± 1.50 s（中位 6.82） | **3.85 ± 1.35 s**（中位 3.19） | 10.49 ± 1.68 s（中位 10.34；n=19） | 3.36 ± 0.09 s（中位 3.35，范围 3.16–3.60） |
| 最大倾角 | 9.95 ± 2.18°（中位 10.62） | 9.25 ± 0.61°（中位 9.32） | 7.32 ± 1.82°（中位 8.34） | 8.24 ± 2.20°（中位 8.95，范围 0.98–9.20） |
| 随车阶段最大水平偏差 | 0.070 ± 0.038 m | 0.095 ± 0.084 m | 0.083 ± 0.055 m | 0.079 ± 0.051 m（中位 0.076；范围 0.022–0.234；P95 0.159） |
| 指令抖动：每控制步 mean\|Δcmd\| | 0.0488 ± 0.0062 m/s | 0.1076 ± 0.0141 m/s | 0.0765 ± 0.0116 m/s | 0.0651 ± 0.0058 m/s |
| 单步计算（QP / DRL 推理 / AC-MPC 求解） | — | 6.21 / 7.12 ms | 1.10 ± 0.12 ms（P95 1.28） | 6.44 ± 0.66 ms（中位 6.33，范围 5.20–8.07） |

**关键结论**：
- **成功率**：四方法各 **25/25 全部成功**（Wilson 95% 下界约 86.7%；有限样本，不代表真实飞行安全）。
- **最终落点**：原方法均值 6.72 cm/中位 6.20 cm/P95 12.85 cm；MPCC 均值 9.18 cm/中位 6.24 cm/P95 25.46 cm；DRL-SAC 均值 8.16 cm/中位 6.26 cm/P95 19.81 cm；**AC-MPC 均值 7.71 cm/中位 7.56 cm/P95 15.91 cm**。四方法最终落点两两 Mann–Whitney 均不显著（AC-MPC vs 原 p=0.614、vs MPCC p=0.969、vs DRL p=0.846；δ 均 |≤0.08|）：AC-MPC 均值/P95 描述性优于 DRL-SAC 与 MPCC 但中位略高，原方法均值/中位/P95 最小；**不能宣称任何方法最终落点统计显著更优**。完整统计见 [TRIALS_100.md](docs/TRIALS_100.md) 第4节。
- **论文2 AC-MPC 相对上一版 DRL-SAC（真实25轮）**：最终落点均值 8.16→7.71 cm、P95 19.81→15.91 cm（MW p=0.846，不显著；中位 6.26→7.56 cm 略高）；**下降 RMSE 0.383→0.119 m（p<0.0001, δ=+1.00）**、**终端最大 0.246→0.164 m（p=0.0038, δ=+0.48）**、**接近时间 10.49→3.36 s（p<0.0001, δ=+1.00，且25/25轮全部达到）**、高度跟踪 RMSE 0.147→0.053 m（p<0.0001）、指令抖动 0.0765→0.0651 m/s（p=0.0002）、实测加速度 0.830→0.391 m/s²（p=0.0003）；DRL-SAC 倾角更低（7.32 vs 8.24°，p<0.0001）；单步求解 1.10→6.44 ms（每步解25/40次FISTA box-QP，仍远小于感知~100ms）。**模型先验+学习代价让 DRL 的下降跟踪/终端误差/接近速度/高度跟踪/控制平滑性显著改善，这是论文2改进的核心证据；最终落点因共享终端兜底差异不显著。**
- **AC-MPC 相对原方法/MPCC（各有取舍，不预设全面最优）**：vs 原方法——AC-MPC 接近更快（3.36 vs 6.28 s, p<0.0001）、高度跟踪更好（0.053 vs 0.142 m, p<0.0001）、加速度更低（0.391 vs 0.594 m/s², p=0.020）、倾角更低（8.24 vs 9.95°, p=0.0001）、下降RMSE 0.119 vs 0.135 m（p=0.162，不显著但描述性更好）；**原方法终端最大误差更小（0.079 vs 0.164 m, p<0.0001）、指令抖动更低（0.0488 vs 0.0651 m/s, p<0.0001）、最终落点均值/中位/P95 更小（最终 MW p=0.614，不显著）**。vs MPCC——AC-MPC 下降RMSE 0.119 vs 0.272 m（p<0.0001）、终端最大 0.164 vs 0.286 m（p=0.0002）、接近 3.36 vs 3.85 s（p=0.028）、高度/加速度/抖动均更好；最终落点均值 7.71 vs 9.18 cm、P95 15.91 vs 25.46 cm（MW p=0.969，不显著）；单步求解 6.44 vs 6.21 ms 相近。
- **MPCC 对照**：接近最快；高 RTF 下固定权重横向欠阻尼振荡（下降 RMSE 0.272 m）；终端粗-精把中位落点压到 6.24 cm。
- **DRL-SAC 对照**：25/25、最终中位6.26 cm，但下降 RMSE 0.383 m、接近10.49 s（19/25轮），靠共享终端兜底；正是这次论文2改进的动机。
- **外部参照**：方案 A 单个 UGV 圆周 0.5 m/s 落点 11.6–17.6 cm；本任务目标直道 0.25 m/s 且含移动车载起飞/多车/随车保持，**不是同一工况直接对比**；四方法中位/均值均处于同一厘米级或更优。

![100轮四方法对比](results/trials_100_comparison.png)

![四方法逐轮落点](results/trials_100_per_trial.png)

![误差剖面与误差预算（四方法）](results/analysis_100/phase_error_profile.png)

## 演示视频

| 视频 | 内容 |
|---|---|
| **[原方法代表轮](media/original_moving_landing_demo.mp4)** | PI-D + 视觉速度前馈 + 回归终端前馈 + 低空红板质心粗-精终端（`trials_original_07`，最终 0.064 m） |
| **[MPCC 代表轮](media/mpcc_moving_landing_demo.mp4)** | 逐帧 YOLO + 长窗口目标速度估计 + MPCC（N=20，OSQP）+ 共享终端（`trials_mpcc_07`，最终 0.062 m） |
| **[DRL-SAC 代表轮](media/drl_sac_demo.mp4)** | 19维视觉几何+遥测 → SAC actor → 三维速度（`trials_drl_19`，最终 0.063 m，接近DRL中位） |
| **[AC-MPC 代表轮（论文2，DRL v2）](media/acmpc_demo.mp4)** | 神经代价图→可微MPC→首步三维速度；PPO+MPVE训练（`trials_acmpc_23`，最终落点接近中位） |
| [原方法 + YOLO每3帧/KCF 周期链路（pilot）](media/original_yolo_kcf_demo.mp4) | 早期 `orig_kcf_1` 验证：YOLO 绿框 / KCF 橙框交替（旧终端版本，最终 0.337 m，不计入统计） |
| [更早基线（try4，2026-12-25）](media/工况一_移动车载起飞_多车搜索_移动中降落.mp4) | 第一版成功告警视频；旧终端/旧姿态同步；保留作历史对照 |

> 视频按仿真时间 10 fps 回放；去阴影世界 + 多线程 llvmpipe 软渲染下闭环 RTF≈0.9–1.0。DRL/AC-MPC 代表轮选择最终落点接近中位且过程完整的一轮；具体编号在 `docs/TRIALS_100.md` / `TRIALS_75.md` 注明。

![AC-MPC 关键帧](media/poster_acmpc.jpg)

## 方法要点

### 原方法（PI-D + 视觉速度前馈 + 共享精细终端）
- 水平：`v_cmd = kp·e + I - kd·v_actual`，`kp=1.0, ki=0.36, kd=0.10`，`|v_cmd|≤1.35 m/s`；`e` 为捕获时姿态/延迟补偿后的视觉相对位置误差（NED）。
- 竖直：P 控 4.1 m 悬停；稳定后 0.24 m/s 斜坡下降至 2.0 m（DRL/AC-MPC 参考下限 1.80 m）。
- 终端（四方法共用）：`h∈[2.05,3.60] m` 视觉回归目标速度前馈 → `2.0→0.8 m` 红板掩膜质心粗-精视觉引导 → `0.8→0 m` 盲降交接（`v=v_t_reg+k·e_last`，`k=0.27 1/s`，`kT≈1`）。
- 预检姿态稳定守卫：`|roll|,|pitch|<3.5°`、`yaw∈[88°,104°]` 连续 1 s 仿真时间；异常直接中止不起飞并归档/新实例重试；规避 PX4 上电偶发 EKF 姿态未收敛导致的起飞翻滚。

### MPCC（`pv/mpcc.py`）
- 预测 `N=20` 步、`Δt=0.10 s`、`τ_v=0.16 s`；轮廓误差 `e_c=d⊥ᵀe` 与滞后误差 `e_l=dᵀe`；`q_c=4.0,q_l=1.2,q_u=0.30,q_du=1.0,vmax=0.95`；40维QP OSQP每周期求解；25轮求解均值约6.21 ms。
- 在线目标速度：视觉偏移+世界位姿 8 s 滑窗回归+EMA α=.15；高度<2.5 m冻结；终端用回归前馈。高RTF延迟下振荡与调参/局限见 `docs/METHODS.md`。

### DRL v1：DRL-SAC（`pv/drl_policy.py`、`pv/drl_env.py`、`scripts/train_drl_sac.py`）
- 论文依据：Ladosz et al., RA-L 2024（视觉 DRL 移动平台降落、3D速度、领域随机化）；Shin et al., RA-L 2026（主动感知）。
- 19维视觉几何+遥测→3维NED速度；Gaussian actor 256×256、双Q、target EMA、自动温度；120条同观测解析教师示范→BC 30 epochs→SAC在线24 000步；部署SAC更新后检查点（best step 18k）。
- 真实25轮：25/25、最终均值8.16cm/中位6.26cm，但下降RMSE0.383m/接近10.49s；纯MLP缺模型先验，靠共享终端兜底——由此引出论文2 AC-MPC 改进。

### DRL v2：AC-MPC（论文2改进；`pv/acmpc.py`、`scripts/train_acmpc.py`）
- **论文**：Romero et al., *Actor–Critic MPC: Differentiable Optimization Meets Reinforcement Learning for Agile Flight*, IEEE T-RO 42, 2026, DOI 10.1109/TRO.2025.3644945。
- **架构**：21维观测（DRL视觉几何+遥测+descending flag+h_des）→ **神经代价图**输出每步对角 `Q_k(6),R_k(3),p_k(6),r_k(3)`（N=10）+终端 `P,p_N`（Q/R/P sigmoid正定有界，p/r tanh有界）→ **可微MPC最后一层**：6状态视觉伺服速度环模型（τ=0.16，Δt=0.04，N=10）、输入盒约束 `|u_n|,|u_e|≤0.95, |u_d|≤0.45`、展开FISTA box-QP（25步训练/40步部署）→首步三维速度；**PPO actor-critic**（Gaussian探索σ可学习、clip=0.2、GAE、ValueCritic 10维物理状态）+ **MPVE**（H=4步预测状态/奖励、TD-k目标、value loss=TD MSE+0.5·MPVE MSE）。
- **训练**：标称tracking-MPC权重初始化（Q=[2.5,2.5,1.2,.15,.15,.25]、R=.8、P=[12,12,6,.5,.5,.6]）+ 训练奖励终端连续误差惩罚−60·final_err（仅训练；成功判据/评测不变）→ 24 576 env steps、约10.2min CPU；best_iter=10。
- **仿真消融（40留出种子）**：标称MPC交接误差0.0659m/回报−6.97 → **AC-MPC 0.0329m（−50.1%）/回报−0.74**，成功/严格成功100%；critic loss 22.1→约1.6、MPVE loss 2.40→约1.1；末期有波动，按验证集选best checkpoints。
- **真实25轮**：25/25成功；最终落点 0.077 ± 0.051 m（中位 0.076，0.018–0.234）；下降RMSE 0.119 m；终端最大见主表；接近 3.36 s；倾角 8.24°；单步求解 6.44 ms。完整实现/差异/局限见 [docs/ACMPC_PRACTICE.md](docs/ACMPC_PRACTICE.md)。
- **与论文2差异（诚实）**：MPC模型是PX4速度接口下的一阶视觉伺服模型而非完整四旋翼推力/角速度模型；求解器是展开FISTA而非diffMPC[31]隐式/定制求解；观测为特征级非raw-image；未做Cholesky/Full矩阵消融、风扰/参数扫描/BEM/值函数-代价关系/实机；详见ACMPC_PRACTICE第5节。

### 感知与几何（四方法共用）
- **多车域适应 YOLO11n**：120 正（目标红 H 不同画内位置）+100 难负（彩色干扰车/载车甲板）；微调 26 epochs；val P 0.997 / R 1.000 / mAP50 1.000 / mAP50-95 0.838；try1 的 333 张纯干扰车旧帧原始检测框 0；外加红板像素占比 ≥10% 门控。
- **捕获时姿态同步 + 延迟传播**：相机 `header.stamp`（捕获仿真时间）+ 50 Hz `dynamic_pose/info` 位姿时间戳插值 → 射线与车顶平面求交；标定飞行显示 2D 偏移误差从 0.167 m（P95 0.539）降到 **0.080 m（P95 0.188）**。
- **低空红板质心**：2.0→0.8 m 红色掩膜 bbox 中心作为近距离地标；0.82 m 时约 229×199 px 仍完整可见；0.8 m 以下盲降交接。

## 仓库结构

```
px4_vehicle_mission/
├── README.md / LICENSE / requirements.txt
├── docs/
│   ├── METHODS.md               # 方法、公式、与方案A区别、失败复盘、局限
│   ├── DRL_PRACTICE.md          # DRL v1（SAC）实践记录
│   ├── ACMPC_PRACTICE.md        # 论文2 AC-MPC 改进实践（DRL v2）：要求对照/训练/消融/真实结果
│   ├── TRIALS_100.md            # 25×4=100轮四方法自动生成报告（主结果+深度分析）
│   ├── TRIALS_75.md             # 早期 75轮三方法报告（原/MPCC/DRL-SAC，历史保留）
│   ├── TRIALS_25.md             # 更早 50轮报告（原/MPCC）
│   ├── DEFENSE_KNOWLEDGE.md     # 答辩知识储备（含第16节 AC-MPC 增补）
│   └── DEFENSE_HANDBOOK.md      # 最终答辩手册（含第13节 AC-MPC 增补）
├── pv/
│   ├── gz_io.py / flight.py / yolo_kcf.py / mpcc.py
│   ├── drl_policy.py / drl_env.py        # DRL v1 SAC 观测契约/环境
│   └── acmpc.py                          # 论文2 AC-MPC：CostMap/DiffMPC/ValueCritic/ACMPCPolicy
├── scripts/
│   ├── make_mission_world.py / install_mission_world.sh
│   ├── run_mission.py                    # --controller original|mpcc|drl|acmpc
│   ├── run_single_trial.sh / run_batch_trials.sh
│   ├── train_drl_sac.py                  # DRL v1 SAC训练
│   ├── train_acmpc.py                    # 论文2 AC-MPC训练（PPO+MPVE，神经代价图→可微MPC）
│   ├── analyze_mission.py / analyze_trials.py
│   ├── aggregate_100_trials.py / analyze_100_deep.py / make_trials_100_figure.py / make_100_report.py
│   ├── fill_acmpc_docs.py / fill_defense_docs.py
│   ├── aggregate_all_trials.py / analyze_deep.py / make_trials_all_figure.py / make_all_trial_report.py  # 历史75轮
│   ├── aggregate_trials.py / make_trials25_figure.py / make_trial_report.py  # 历史50轮
│   ├── make_mission_video.py / collect_traffic_data.py / build_traffic_dataset.py / train_traffic_yolo.py / eval_traffic_yolo.py / probe_*.py
├── tests/                       # CPU-only单元/回归测试（17项：原6+DRL6+AC-MPC5）
├── models/{traffic_yolo11n.pt, landing_pad_yolo11n_base.pt, drl_sac_actor.pt, drl_bc_actor.pt, drl_meta.json,
│           acmpc_policy.pt, acmpc_nominal.pt, acmpc_meta.json}
├── data/traffic_yolo/  worlds/traffic_mission.sdf
├── results/
│   ├── trials_100_metrics.csv / trials_100_summary.json / trials_100_comparison.png / trials_100_per_trial.png
│   ├── analysis_100/{run_details.csv, stats_summary.csv, pairwise_tests.csv, phase_error_profile.png, control_smoothness.png, error_budget.png}
│   ├── acmpc_training/{train.log, acmpc_log.csv, eval.json, training_curves.png, checkpoints/}
│   ├── drl_training/{...}, trials_all_* / analysis/（历史75轮）, tilt_probe/, traffic_yolo_eval.json, mission_metrics.json
│   ├── batch_trials_*.log / trials_*.log / diagnostics/（预检异常归档）
│   └── runs/<run>/{log.csv, summary_raw.json, config.json, rawframes/}  # rawframes 未入库
└── media/                       # 演示视频、封面
```

## 复现步骤（WSL2 Ubuntu 22.04）

环境：PX4-Autopilot v1.16.2（`~/PX4-Autopilot`）、Gazebo Harmonic 8.16、Mesa llvmpipe 软渲染；`HEADLESS=1` 下视相机离屏渲染。脚本相对路径定位项目，可用 `PX4_DIR` 指定 PX4。

```bash
cd ~/px4_vehicle_mission
pip install -r requirements.txt
python3 scripts/make_mission_world.py && bash scripts/install_mission_world.sh

# 单轮（默认逐帧YOLO；约70–90s）
bash scripts/run_single_trial.sh original demo_original 1
bash scripts/run_single_trial.sh mpcc     demo_mpcc     1
bash scripts/run_single_trial.sh drl      demo_drl      1
bash scripts/run_single_trial.sh acmpc    demo_acmpc    1

# DRL v1 SAC 训练（约5–6分钟CPU；输出 models/drl_*）
python3 scripts/train_drl_sac.py --demo-episodes 120 --bc-epochs 30 --online-steps 24000 \
  --update-after 800 --eval-every 2000 --actor-lr 3e-5 --bc-coef 15 --alpha-init 0.025

# 论文2 AC-MPC（DRL v2）训练（约10分钟CPU；输出 models/acmpc_* 与 results/acmpc_training/）
python3 scripts/train_acmpc.py --rollout-steps 2048 --iterations 12 --epochs 4 --minibatch 256 \
  --lr-actor 3e-4 --lr-critic 5e-4 --std-init 0.15 --eval-episodes 30 --mpc-iters 25 \
  --terminal-err-penalty 60 --eval-every 1

# 25轮×4方法重复测试（每轮全新仿真；约1–1.5分钟/轮）
bash scripts/run_batch_trials.sh original 25 trials_original 1
bash scripts/run_batch_trials.sh mpcc     25 trials_mpcc     1
bash scripts/run_batch_trials.sh drl      25 trials_drl      1
bash scripts/run_batch_trials.sh acmpc    25 trials_acmpc    1

# 四方法汇总/深度分析/图/报告/答辩文档
python3 scripts/analyze_trials.py
python3 scripts/aggregate_100_trials.py
python3 scripts/analyze_100_deep.py
python3 scripts/make_trials_100_figure.py
python3 scripts/make_100_report.py
python3 scripts/fill_acmpc_docs.py

# 重新合成演示视频（需中文字体；默认 /mnt/c/Windows/Fonts/msyh*.ttc）
python3 scripts/make_mission_video.py --run trials_original_07 --out media/original_moving_landing_demo.mp4
python3 scripts/make_mission_video.py --run trials_mpcc_07     --out media/mpcc_moving_landing_demo.mp4
python3 scripts/make_mission_video.py --run trials_drl_19      --out media/drl_sac_demo.mp4
python3 scripts/make_mission_video.py --run <AC-MPC代表轮>      --out media/acmpc_demo.mp4

# CPU-only测试（17项）
python3 -m unittest discover -s tests -v
```

> 模型权重随仓库提供（YOLO域适应、DRL-SAC、AC-MPC），直接运行无需重训；重训流程见 docs/METHODS.md、docs/DRL_PRACTICE.md、docs/ACMPC_PRACTICE.md。无ffmpeg系统包时 `pip install imageio-ffmpeg`。批量脚本对预检异常（PX4上电EKF姿态未收敛）自动归档到`results/diagnostics/`并最多重试3次；原/MPCC/DRL 首跑异常已归档重跑，AC-MPC 见 `results/acmpc_trial_notes.json`。

## 失败尝试与诚实边界

- 早期 try4（旧终端/旧姿态同步/YOLO每3帧+KCF）成功但落点约0.315 m；终端回归前馈+红板粗-精+盲降交接+捕获时姿态同步后，原方法落点降到厘米级。
- 预检异常：`trials_original_04`、`trials_mpcc_09`、`trials_drl_08`、`trials_acmpc_02` 首跑为PX4上电EKF姿态未收敛（非控制器失败），首跑日志归档`results/diagnostics/`，加预检守卫/自动重试后成功；报告如实记录两种口径。
- 更多失败链（旧模型误检紫车、无姿态补偿、帧姿态不同步、KCF滞后、PX4局部位姿跳变污染回归/在线速度、MPCC高RTF振荡、DRL纯探索漂移/终止阈值/初始分布/观测噪声、AC-MPC小rollout PPO噪声/奖励无精度梯度/检查点选择）见 METHODS / DRL_PRACTICE / ACMPC_PRACTICE。
- **DRL/AC-MPC 局限**：DRL v1为特征级SAC；AC-MPC为特征级观测+简化的速度环视觉伺服MPC（非完整四旋翼推力/角速度模型）+展开FISTA（非diffMPC隐式求解）；未做风扰/动力学参数扫描、Cholesky/Full矩阵消融、值函数-MPC代价关系分析与实机；目标仅直道匀速0.25 m/s、仿真；25/25不代表真实安全。
- 逐帧YOLO CPU约100–135 ms；阴影关闭为软渲染加速（重新域适应并验证）；Gazebo位姿在仿真中充当VIO/定位用于延迟传播/回归，实机需替换并重验；终端0.8 m以下盲降依赖回归前馈+交接修正，目标变速/转向会滞后；仿真成功不代表真实飞行安全。

## License 与致谢

本项目采用 **[MIT License](LICENSE)** 开源。参考的同事方案 A（[xlhy0114/px4-sitl-visual-tracking-landing](https://github.com/xlhy0114/px4-sitl-visual-tracking-landing)，MIT）作为独立对照与落点量级参照；DRL 实践受 Ladosz et al. (RA-L 2024)、Shin et al. (RA-L 2026) 与 Romero et al. (T-RO 2026, **Actor–Critic MPC**) 启发；**AC-MPC 按论文2核心架构在本任务上独立实现**（神经代价图+可微视觉伺服MPC+PPO+MPVE，差异与未完成项见 ACMPC_PRACTICE 第5节）。本项目任务设定、代码、实验与文档均为“移动车 A → 多车 → 移动目标车 B”场景的独立实现。工具链：PX4-Autopilot、Gazebo Harmonic、MAVSDK-Python、Ultralytics YOLO11n、OpenCV KCF、OSQP、PyTorch、SciPy/NumPy、Pandas/Matplotlib、Pillow、imageio-ffmpeg。欢迎 Issue/PR 扩展变速/转弯目标、风扰鲁棒性、AC-MPC 完整消融与真实飞行验证。
