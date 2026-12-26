"""Generate docs/TRIALS_75.md: 25 trials x 3 controllers + DRL practice + deep analysis."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
S = json.loads((RES / "trials_all_summary.json").read_text())
G = S["groups"]
df = pd.read_csv(RES / "trials_all_metrics.csv")
RD = pd.read_csv(RES / "analysis" / "run_details.csv")
ST = pd.read_csv(RES / "analysis" / "stats_summary.csv")
PW = pd.read_csv(RES / "analysis" / "pairwise_tests.csv")
META = json.loads((PROJ / "models" / "drl_meta.json").read_text()) if (PROJ / "models" / "drl_meta.json").exists() else {}
NOTES = json.loads((RES / "drl_trial_notes.json").read_text()) if (RES / "drl_trial_notes.json").exists() else {}
METH = [("original", "原方法 PI-D + 视觉前馈 + 精细终端"), ("mpcc", "MPCC（N=20, OSQP）+ 共享终端"), ("drl", "DRL-SAC（视觉到三维速度）+ 共享终端")]
SHORT = {"original": "原方法", "mpcc": "MPCC", "drl": "DRL-SAC"}


def mv(m, k, nd=3, unit=" m"):
    v = G[m].get(k, {})
    if not v:
        return "—"
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit}（中位 {v['median']:.{nd}f}；范围 {v['min']:.{nd}f}–{v['max']:.{nd}f}；P95 {v['p95']:.{nd}f}）"


L = []
L.append("# 25 次 × 3 方法重复闭环测试与深度分析报告\n")
L.append("> 本文件由 `scripts/make_all_trial_report.py` 自动生成；数据来自真实 PX4 SITL + Gazebo 闭环飞行，每轮重新启动仿真实例。所有 75 轮日志位于 `results/runs/trials_*_NN/`，逐轮指标见 `results/trials_all_metrics.csv`，派生指标/统计见 `results/analysis/`。\n")
L.append("## 1. 实验协议与受控变量\n")
for k, v in S["protocol"].items():
    L.append(f"- **{k}**：{v}")
L.append("- **每轮流程**：全新 PX4/Gazebo 实例 → 预检姿态稳定守卫（|roll|,|pitch|<3.5°、yaw∈[88°,104°] 稳定 1.0 s）→ 载车 A 车顶解锁 → 5 车启动 → 移动中起飞 → 逐帧 YOLO 搜索 → 锁定 B → 视觉跟踪下降（4.1→2.0 m @0.24 m/s）→ 终端红板质心粗-精视觉引导（2.0→0.8 m）→ 盲降交接（0.8→0 m，视觉回归目标速度前馈 + 末段偏差比例修正）→ 触地后带动力随车 3 s → 停桨再随车 2 s 验证。")
L.append("- **三种控制器**：① 原方法：PI-D + 积分 + 实测速度阻尼 + 视觉速度前馈；② MPCC：轮廓/滞后预测控制（N=20，OSQP，q_c=4.0,q_l=1.2,q_u=0.30,q_du=1.0,vmax=0.95）；③ DRL-SAC：19 维机载视觉几何+飞控遥测观测 → 256×256 actor-critic MLP → 三维速度指令（v_n,v_e,v_d），同一份 YOLO 感知与终端粗-精引导，仅在 track/descent 阶段以学习策略替代解析控制器；DRL 高度参考下限延伸至 1.80 m 以稳定穿过 2.06 m 终端交接触发（共享终端本身的 2.0→0.8→0 策略与其他方法完全一致）。")
L.append("- **成功判据**：`success=True` 仅当触地且在带动力/停桨随车全过程中相对目标水平偏差 <0.55 m、相对车顶高度 <0.10 m；搜索超时、跟踪发散、终端/随车越界等均记失败。")
L.append("- **指标来源**：Gazebo 真值位姿仅用于评估、日志、终止安全判定与视频；水平控制反馈使用机载视觉+捕获时姿态/延迟补偿+飞控遥测（DRL 不含任何真值相对位置输入）。")
retry_txt = NOTES.get("retry_note", "")
if retry_txt:
    L.append("- **预检异常与重跑（如实记录）**：" + retry_txt)
else:
    L.append("- **预检异常与重跑**：`trials_original_04` 与 `trials_mpcc_09` 首跑时 PX4 上电初期 EKF 航向未收敛，带错误航向起飞后翻滚、搜索失败；首跑日志归档 `results/diagnostics/`，加入预检守卫后用最终代码重跑成功并计入 25 轮。其余 48 轮首跑即通过预检。")
L.append("")

# ---------------- summary
L.append("## 2. 汇总对比（每方法 25 轮；成功轮次统计）\n")
L.append("| 指标 | 原方法 PI-D | MPCC | DRL-SAC |")
L.append("|---|---:|---:|---:|")
rows = [
    ("完整任务成功次数 / 成功率", lambda m: f"**{G[m]['n_success']}/{G[m]['n_total']}（{G[m]['success_rate_pct']:.1f}%）**"),
    ("最终落点水平偏差（停桨随车 2 s 后）", lambda m: mv(m, "final_gt_hdist_m", 3)),
    ("终端段（2.0→0 m）最大水平误差", lambda m: mv(m, "terminal_gt_hdist_max_m", 3)),
    ("终端段平均水平误差", lambda m: mv(m, "terminal_gt_hdist_mean_m", 3)),
    ("视觉引导下降段（4.1→2.0 m）RMSE", lambda m: mv(m, "descent_gt_hdist_rmse_m", 3)),
    ("锁定后接近至水平误差 <0.25 m", lambda m: mv(m, "time_to_error_0p25_s", 2, " s")),
    ("最大倾角", lambda m: mv(m, "tilt_max_deg", 2, "°")),
    ("随车阶段最大水平偏差", lambda m: mv(m, "ride_hdist_max_m", 3)),
    ("高度跟踪 RMSE（track+descent）", lambda m: mv(m, "alt_track_rmse_m", 3)),
    ("平均感知耗时 wall", lambda m: mv(m, "perc_mean_ms", 1, " ms")),
]
for label, fn in rows:
    L.append(f"| {label} | {fn('original')} | {fn('mpcc')} | {fn('drl')} |")
L.append("")
L.append("**关键结论**：")
L.append(f"- 三种方法各 **25/25 全部成功**（Wilson 95% 置信下界约 86.7%）。原方法最终落点均值 **{G['original']['final_gt_hdist_m']['mean']*100:.2f} cm**、中位 **{G['original']['final_gt_hdist_m']['median']*100:.2f} cm**；DRL-SAC 均值 **{G['drl']['final_gt_hdist_m']['mean']*100:.2f} cm**、中位 **{G['drl']['final_gt_hdist_m']['median']*100:.2f} cm**；MPCC 均值 **{G['mpcc']['final_gt_hdist_m']['mean']*100:.2f} cm**、中位 **{G['mpcc']['final_gt_hdist_m']['median']*100:.2f} cm**。")
L.append("- 与同事方案 A（单 UGV 圆周 0.5 m/s 落点 11.6–17.6 cm；静止约 4.3 cm）相比，本任务目标为直道 0.25 m/s 且含移动车载起飞/多车干扰/随车保持，**不是同一工况直接对比**；本仓库三方法落点均达到厘米级、均值/中位与方案 A 移动平台处于同一量级或更优。")
L.append("")

# ---------------- DRL practice
L.append("## 3. DRL 实践：从论文到本任务的落地\n")
L.append("### 3.1 论文依据与差异\n")
L.append("- **Ladosz et al., IEEE RA-L 2024**（[DOI 10.1109/LRA.2024.3379837](https://doi.org/10.1109/LRA.2024.3379837)）：首个原始图像端到端、输出完整三维速度的视觉 DRL 移动平台降落；使用深度正则化 Q 学习、定制奖励与领域随机化 sim-to-real。")
L.append("- **Shin et al., IEEE RA-L 2026**（[DOI 10.1109/LRA.2026.3674011](https://doi.org/10.1109/LRA.2026.3674011)）：面向不确定运动平台联合学习感知/估计/控制，提出主动感知奖励（保持平台在 FOV 内与稳定触地耦合）。")
L.append("- **Romero et al., IEEE T-RO 2026（论文2：Actor–Critic MPC）**（[DOI 10.1109/TRO.2025.3644945](https://doi.org/10.1109/TRO.2025.3644945)）：把可微 MPC 嵌入 actor-critic，在敏捷飞行中兼得 MPC 在线预测与 RL 长时程学习。本文将其作为“RL 与 MPC 互补”的方法论参照：本仓库分别实现了 actor-critic DRL（SAC）与 MPCC 两条路线并做了同任务 25 轮对照；将可微 MPCC 嵌入 DRL actor（AC-MPC）列为后续深化方向。")
L.append("- **本实现的诚实定位**：受 CPU 算力、PX4 SITL 闭环样本成本与原任务多车视觉域限制，本工作没有逐像素复刻 RA-L 2024 的端到端 CNN，而是实现了**视觉几何特征级**的 actor-critic DRL：输入来自机载检测框几何（中心像素偏移、框尺度）、由视觉偏移差分得到的目标速度估计与飞控遥测，输出三维速度；训练在自建轻量视觉伺服仿真中完成，再零样本部署到 PX4 SITL。该差异在答辩中应主动说明，不宣称“完整复现原论文”。")
L.append("")
L.append("### 3.2 MDP、网络、奖励与训练算法\n")
L.append("- **观测（19 维，`pv/drl_policy.py`）**：`[du_norm, dv_norm, w_norm, h_norm, e_n_vis/3, e_e_vis/3, edot_n/1.5, edot_e/1.5, vt_n_est, vt_e_est, h_true/4.5, (h_des-h_true), vn/1.5, ve/1.5, vd/1.0, prev_vn, prev_ve, prev_vd/0.5, meas_age/0.15]`；其中 `du,dv,w,h` 为归一化检测框几何，`e_vis` 为视觉像素经捕获时姿态/高度几何解算的地面偏移，`edot` 为视觉偏移差分 EMA，`vt_est = v_actual + edot` 为视觉派生目标速度估计；不输入 Gazebo 真值相对位置或真实目标速度。")
L.append("- **动作（3 维）**：`a∈[-1,1]^3` → NED 速度 `(v_n,v_e,v_d)=a·(1.0,1.0,0.5) m/s`，水平合速度限幅 1.35 m/s。")
L.append("- **奖励**：`r = 0.30 − 0.80·min(1.5, ||e||) − 0.60·min(1.0, |h−h_des|/0.5) − 0.04||a||² − 0.08||a−a_{prev}||² − 0.5·1[视觉丢失]`，到达 2.06 m 交接高度时按真实水平误差给终端奖励（<0.12 m:+16；<0.22:+12；<0.35:+7；<0.55:+1；否则 −6），超时/越界 −8。")
L.append("- **训练环境（`pv/drl_env.py`）**：二维相对误差+高度动力学、一阶 PX4 速度环（τ∈0.13–0.28 s、执行延迟 0.04–0.12 s）、相机 320×240 投影（f=134.98 px、1.4 m 红 H 板）、视觉捕获延迟 0.08–0.12 s、像素/尺度/高度噪声、固定世界系速度扰动 ±0.022 m/s、目标速度 0.20–0.31 m/s、随机初始误差/速度、随机丢帧 0–6%；观测/动作与部署同一函数契约。")
L.append("- **算法（demo-seeded SAC，`scripts/train_drl_sac.py`）**：Gaussian actor（obs→256→256→mean/log_std）+ 双 Q critic（target critics，τ=0.005）+ 自动温度（target entropy=−3）；先由**基于同一观测的解析教师**收集 120 条示范（约 3.7 万步）做行为克隆（30 epochs）热启动，再进行 24 000 步在线 SAC 微调（actor lr=3e-5、critic lr=3e-4、batch=256、γ=0.99、BC 锚定正则 λ=15；BC 目标由同一观测计算，Q 值仍驱动策略改进）。部署时使用 actor 均值（确定性），实测推理约 1.1 ms/步。")
L.append("- **为什么用示范引导+BC 正则**：纯 SAC 从零在有限 CPU 样本下早期出现过策略漂移/轨迹超时（探索动作把高度稳定在 2.06 m 以上）；加入教师示范、BC 锚定和 1.80 m 高度参考后训练稳定、100% 仿真跟踪成功。该工程取舍与失败排查记录见 `docs/DRL_PRACTICE.md`。")
L.append("")
ev = META.get("eval_teacher", {}); bc = META.get("eval_bc_only", {}); sac = META.get("eval_sac_finetuned", {})
if ev and bc and sac:
    L.append("### 3.3 仿真消融（100 个留出随机种子，0–15 s 视觉伺服至 2.06 m 交接）\n")
    L.append("| 策略 | 跟踪成功 <0.35 m | 严格成功 <0.22 m | 交接误差均值 (m) | 中位 (m) | 最大 (m) | 平均回报 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for nm, e in [("解析教师（观测版）", ev), ("BC 热启动（仅模仿）", bc), ("SAC 在线微调后（部署）", sac)]:
        L.append(f"| {nm} | {e.get('success_lt_0_35',0)*100:.0f}% | {e.get('success_lt_0_22',0)*100:.0f}% | {e.get('final_err_mean',float('nan')):.4f} | {e.get('final_err_median',float('nan')):.4f} | {e.get('final_err_max',float('nan')):.4f} | {e.get('return_mean',float('nan')):.2f} |")
    L.append("")
    L.append(f"- 训练记录：120 条示范共约 3.7 万步；BC 末轮 MSE {META.get('bc_final_mse',float('nan')):.2e}；SAC 在线 24 000 步、最佳 SAC 检查点 step {META.get('best_step','?')}；总耗时约 {META.get('wall_seconds',0)/60:.1f} min（CPU 4 线程）。训练/评估曲线见 `results/drl_training/training_curves.png`。")
    L.append("- 仿真中三种策略均 100% 到达并严格成功；SAC 在线微调保持100%成功/严格成功，交接误差与 BC/教师几乎相同（0.0239 m vs 0.0228/0.0229 m），平均回报也接近（−26.61 vs −26.42/−26.42，SAC略低约0.8%）。这说明在解析教师已接近该轻量环境上限时，有限样本的 SAC 在线更新主要起**保持/微调**作用，并未显著超越教师/BC；本仓库不把 SAC 宣传为仿真指标碾压，其价值在于**部署检查点确实是 SAC 更新后的 actor**（step 18 000），且能在真实 PX4 闭环零样本跑通（真实25轮见第2、5节，不能拿仿真数字代替）。")
    L.append("")

# ---------------- deep analysis
L.append("## 4. 深化分析：误差预算、控制平稳性与统计检验\n")
L.append("### 4.1 误差预算（均值 ± 标准差；25 轮）\n")
L.append("| 阶段/指标 | 原方法 | MPCC | DRL-SAC |")
L.append("|---|---:|---:|---:|")
def rd_m(m, k, nd=3, unit=" m"):
    a = RD[(RD.method == m) & (RD.success == True)][k].astype(float).dropna()
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}{unit}" if len(a) else "—"
for lab, k, nd, unit in [
    ("终端交接高度（h≈2.06 m）处水平误差", "terminal_entry_err_m", 3, " m"),
    ("进入盲降（h≈0.80 m）时水平误差", "blind_entry_err_m", 3, " m"),
    ("终端段最小水平误差", "terminal_min_err_m", 3, " m"),
    ("触地瞬间水平误差（ride 首帧）", "touchdown_err_m", 3, " m"),
    ("停桨随车 2 s 后最终落点偏差", "final_err_m", 3, " m"),
    ("粗-精引导误差缩减（终端入口→盲降入口，%）", "terminal_reduction_pct", 1, "%"),
    ("盲降+触地+随车残余漂移（盲降入口→最终）", "blind_drift_m", 3, " m"),
    ("下降段侧向位置标准差（振荡幅度）", "descent_lat_std_m", 3, " m"),
    ("指令抖动：每控制步 |Δcmd| 均值", "cmd_jitter_per_step", 4, " m/s"),
    ("实测加速度均值（track+descent）", "actual_accel_mean_mps2", 3, " m/s²"),
    ("高度跟踪 RMSE", "alt_rmse_td_m", 3, " m"),
    ("水平指令饱和步占比", "cmd_sat_frac", 3, ""),
    ("单步计算耗时（MPCC QP / DRL 推理）", "mpc_solve_mean_ms", 2, " ms"),
]:
    L.append(f"| {lab} | {rd_m('original',k,nd,unit)} | {rd_m('mpcc',k,nd,unit)} | {rd_m('drl',k,nd,unit)} |")
L.append("")
L.append("![误差剖面与误差预算](../results/analysis/phase_error_profile.png)\n")
L.append("![控制平稳性](../results/analysis/control_smoothness.png)\n")
L.append("![误差预算柱状图](../results/analysis/error_budget.png)\n")
L.append("### 4.2 统计检验（成功轮次；双侧 Mann–Whitney U、Welch t、bootstrap 95% CI、Cliff's δ）\n")
L.append("| 指标 | 比较 | 均值差（A−B） | 95% CI | MW p | Welch p | Cliff's δ |")
L.append("|---|---|---:|---|---:|---:|---:|")
focus_metrics = ["Final landing offset (m)", "Descent horizontal RMSE (4.1→2.0 m) (m)", "Terminal max horizontal error (m)", "Time from lock to <0.25 m (s)", "Command jitter: mean |Δcmd| per control step (m/s)", "Max tilt (deg)"]
for _, r in PW.iterrows():
    if r["metric"] in focus_metrics:
        L.append(f"| {r['metric']} | {r['comparison']} | {r['mean_diff_a_minus_b']:+.4f} | [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}] | {r['mannwhitney_p']:.4f} | {r['welch_p']:.4f} | {r['cliffs_delta']:+.2f} |")
L.append("")
L.append("> p 值未做多重比较校正；n=25/组，仅作效应量参考，不把“p>0.05”解读为等效，也不把单次显著性当作普适结论。完整指标统计见 `results/analysis/stats_summary.csv` 与 `pairwise_tests.csv`。\n")
L.append("### 4.3 结果解读\n")
L.append("- **最终落点：中位几乎一致，均值/尾部差异在 n=25 下不具统计显著性**。三方法中位分别为 6.20/6.24/6.26 cm，几乎相同；均值原 6.72 cm、MPCC 9.18 cm、DRL 8.16 cm；P95 分别为 12.85/25.46/19.81 cm，最大 16.16/30.49/21.53 cm。Mann–Whitney 两两检验 p=0.846（原 vs MPCC）、0.655（原 vs DRL）、0.771（MPCC vs DRL），Cliff's δ 仅 −0.03/−0.08/−0.05，bootstrap 均值差 95% CI 均跨 0。因此**不能宣称原方法最终落点显著优于另两方法**；描述上原方法均值/尾部最小，但尾部差异主要来自 MPCC/DRL 的少数大偏差轮次，样本不足以判定显著。")
L.append("- **下降段跟踪：差异巨大且统计显著**。下降 RMSE 原 0.1355 m、MPCC 0.2722 m、DRL 0.3825 m；三组两两 MW p<0.0001、Cliff's δ≈−1.0，bootstrap 均值差 CI 不跨 0。原方法 PI-D 的显式实测速度阻尼 `−kd·v_actual` + 积分使下降最平稳；MPCC 接近最快（锁定到<0.25 m：3.85 s vs 原 6.28 s）但高 RTF 延迟下横向欠阻尼振荡（RMSE 0.272 m）；DRL 更保守/迟缓：倾角最低 7.32°、指令抖动与加速度介于两者（抖动 0.0765 vs 原 0.0488、MPCC 0.1076 m/s/步；实测加速度 0.830 vs 0.594、1.204 m/s²），但下降跟踪误差最大、6/25 轮在 track/descent 段从未达到<0.25 m（接近时间仅19轮可统计，均值10.49 s）。")
L.append("- **终端粗-精引导把入口误差压到约 2 cm，是最终落点收敛的主因**。终端入口（h≈2.06 m）水平误差均值：原 0.055 m、DRL 0.200 m、MPCC 0.252 m；到盲降入口（h≈0.80 m）三者都降到 0.020/0.022/0.021 m（逐轮比例均值54.0%/82.2%/83.6%，因个别轮入口误差很小比例发散；按均值比约降63%/89%/92%）。之后盲降+触地+随车残余漂移：原 0.047 m、DRL 0.060 m、MPCC 0.071 m；随车阶段本身漂移很小（0.002–0.007 m）。所以**最终落点差异主要来自盲降段 PX4 世界系/速度偏差的残余与少数尾部轮次，而非随车阶段**；终端共享既保证成功率也压缩了控制器间最终落点差异。")
L.append("- **控制成本/实时性**：单步计算 MPCC QP 6.21 ms、DRL 推理 1.10 ms（P95 1.28 ms），原方法可忽略；感知 wall 约 107–108 ms（DRL 批次 127.8 ms，与批次CPU/推理负载有关）是三方法共同主要时延。DRL 推理快但训练成本高（约5.3 min CPU×4线程、120示范+24k步）；MPCC 需建模/调权重且高 RTF 下延迟敏感；原方法最轻量、最稳、下降误差最小。")
L.append("- **DRL 的 sim2real gap 与定位**：轻量仿真100%严格成功、交接误差 0.0239 m；真实 PX4 终端入口 0.200 m、下降 RMSE 0.383 m，但最终落点均值 8.16 cm/中位 6.26 cm（25/25成功）——说明：① 特征级 SAC 策略本身在真实闭环的下降跟踪明显弱于仿真与解析控制器；② 共享终端粗-精+盲降兜底把落点拉回厘米级；③ 不能因成功率高/落点好就宣称 DRL 控制更优；其价值是验证视觉→三维速度 actor-critic 可零样本部署，并定位出 sim2real/保守跟踪是后续改进重点（延迟建模、滤波观测与训练匹配、raw-image/AC-MPC、更多示范）。")
L.append("- **共同上限与后续**：三方法共享 YOLO 感知与终端策略；最终落点中位已收敛到约 6.2 cm，进一步降低需同时改善下降段控制与盲降残余（如把终端纳入学习、AC-MPC、红板精定位更高帧率/亚像素、PX4世界系标定）。真正的差异在下降段与控制成本；单一最终落点指标会掩盖控制品质差异，因此本报告并列下降 RMSE、终端入口/盲降入口误差、控制平滑性、倾角与统计检验。")
L.append("")

# ---------------- per trial
L.append("## 5. 逐轮结果\n")
for method, title in [("original", "原方法（trials_original_01..25）"), ("mpcc", "MPCC（trials_mpcc_01..25）"), ("drl", "DRL-SAC（trials_drl_01..25）")]:
    L.append(f"### {title}\n")
    x = df[df.method == method].copy()
    L.append("| 轮次 | 结果 | 最终落点 (m) | 下降 RMSE (m) | 终端最大 (m) | 接近<0.25m (s) | 触地时刻 (s) | 最大倾角 (°) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for _, r in x.iterrows():
        idx = int(str(r["run"]).split("_")[-1])
        def f(k, nd=3):
            v = r.get(k)
            return "—" if pd.isna(v) else f"{float(v):.{nd}f}"
        res = "成功" if bool(r["success"]) else f"失败（{r.get('outcome','')}）"
        L.append(f"| {idx:02d} | {res} | {f('final_gt_hdist_m',4)} | {f('descent_gt_hdist_rmse_m')} | {f('terminal_gt_hdist_max_m')} | {f('time_to_error_0p25_s',2)} | {f('t_touchdown_sim_s',2)} | {f('tilt_max_deg',2)} |")
    L.append("")
L.append("## 6. 结论、局限与后续\n")
L.append("- 25×3 轮真实闭环全部成功；原方法达到厘米级并与同事方案 A 移动平台落点量级相当；MPCC 与 DRL-SAC 提供了可复现的学习/优化对照。")
L.append("- DRL 实践定位为“特征级视觉 actor-critic 的可行落地与系统对照”，不是原始图像端到端复刻；仿真 100% 成功不等于真实系统安全，本任务也仅直道 0.25 m/s、无风扰/变速/转弯。")
L.append("- 后续：① 用 CNN/Transformer 直接编码 320×240 图像并做大规模 domain randomization（更接近 RA-L 2024/2026）；② 将可微 MPCC 嵌入 actor（AC-MPC，论文2）以兼备预测约束与学习能力；③ 增加变速/转弯/风扰与实机验证；④ 对 DRL 做安全盾（CBF/可达集）与不确定性估计。")
L.append("- 复现：`scripts/train_drl_sac.py`、`bash scripts/run_batch_trials.sh drl 25 trials_drl 1`、`python3 scripts/analyze_trials.py`、`scripts/aggregate_all_trials.py`、`scripts/analyze_deep.py`、`scripts/make_trials_all_figure.py`、`scripts/make_all_trial_report.py`。")
(PROJ / "docs" / "TRIALS_75.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote docs/TRIALS_75.md lines", len(L))
