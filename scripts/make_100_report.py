"""Generate docs/TRIALS_100.md: 25 trials x 4 controllers incl. paper2 AC-MPC + deep analysis."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
S = json.loads((RES / "trials_100_summary.json").read_text())
G = S["groups"]
df = pd.read_csv(RES / "trials_100_metrics.csv")
A = RES / "analysis_100"
RD = pd.read_csv(A / "run_details.csv")
ST = pd.read_csv(A / "stats_summary.csv")
PW = pd.read_csv(A / "pairwise_tests.csv")
META = json.loads((PROJ / "models" / "acmpc_meta.json").read_text()) if (PROJ / "models" / "acmpc_meta.json").exists() else {}
TR = pd.read_csv(PROJ / "results" / "acmpc_training" / "acmpc_log.csv") if (PROJ / "results" / "acmpc_training" / "acmpc_log.csv").exists() else pd.DataFrame()
NOTES = json.loads((RES / "acmpc_trial_notes.json").read_text()) if (RES / "acmpc_trial_notes.json").exists() else {}
METH = [("original", "原方法 PI-D + 视觉前馈 + 精细终端"), ("mpcc", "MPCC（N=20, OSQP）+ 共享终端"),
        ("drl", "DRL-SAC（视觉→三维速度 actor-critic）+ 共享终端"), ("acmpc", "DRL v2：AC-MPC（神经代价图 + 可微 MPC，PPO+MPVE）+ 共享终端")]
SHORT = {"original": "原方法", "mpcc": "MPCC", "drl": "DRL-SAC", "acmpc": "AC-MPC"}


def mv(m, k, nd=3, unit=" m"):
    v = G[m].get(k, {})
    if not v:
        return "—"
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit}（中位 {v['median']:.{nd}f}；范围 {v['min']:.{nd}f}–{v['max']:.{nd}f}；P95 {v['p95']:.{nd}f}）"


def rd_m(m, k, nd=3, unit=" m"):
    a = RD[(RD.method == m) & (RD.success == True)][k].astype(float).dropna()
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}{unit}" if len(a) else "—"


L = []
L.append("# 100 轮四方法闭环实验与论文2 AC-MPC 改进报告\n")
L.append("> 自动生成：`scripts/make_100_report.py`。数据来自真实 PX4 SITL + Gazebo 闭环，四方法各 25 轮共 100 轮；逐轮指标 `results/trials_100_metrics.csv`，统计 `results/analysis_100/`。\n")
L.append("## 1. 实验协议与受控变量\n")
for k, v in S["protocol"].items():
    L.append(f"- **{k}**：{v}")
L.append("- **四方法**：① 原方法 PI-D+积分+实测速度阻尼+视觉速度前馈；② MPCC：轮廓/滞后预测控制（N=20, OSQP）；③ DRL-SAC（上一版 DRL）：19维视觉几何+遥测→三维速度 actor-critic（示范引导 SAC）；④ **DRL v2 AC-MPC（论文2改进）**：21维观测→神经代价图输出对角二次权重/线性项→10步可微视觉伺服 MPC（FISTA box-QP，输入约束）→首步速度指令；PPO actor-critic + MPVE 训练。四方法共享同一 YOLO 感知、捕获时姿态/延迟传播、预检守卫、高度剖面与共享终端粗-精+盲降策略；DRL-SAC 与 AC-MPC 高度参考下限 1.80 m 以稳定穿过 2.06 m 终交接，终端共享逻辑不变。")
L.append("- **成功判据**：触地 + 带动力随车 3 s + 停桨随车 2 s，全过程水平偏差 <0.55 m、相对车顶高度 <0.10 m；Gazebo 真值仅用于评估/终止/日志/视频，不进入控制反馈（AC-MPC/DRL 观测无真值相对位置/真实目标速度）。")
L.append("- **预检异常与重跑**：" + (NOTES.get("retry_note") or "原方法 trial04、MPCC trial09、DRL trial08 首跑为 PX4 上电 EKF 姿态未收敛（非控制器失败），首跑归档 `results/diagnostics/` 后加预检守卫重跑成功；AC-MPC 批次异常见 `results/acmpc_trial_notes.json`/`results/diagnostics/`。"))
L.append("")

L.append("## 2. 四方法主结果（每方法 25 轮；成功轮次统计）\n")
L.append("| 指标 | 原方法 PI-D | MPCC | DRL-SAC（上一版） | **AC-MPC（论文2改进）** |")
L.append("|---|---:|---:|---:|---:|")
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
    ("指令抖动（每控制步 mean|Δcmd|）", lambda m: mv(m, "cmd_jitter_per_step", 4, " m/s") if False else (f"{RD[(RD.method==m)&(RD.success==True)]['cmd_jitter_per_step'].mean():.4f} m/s" if 'cmd_jitter_per_step' in RD else "—")),
    ("单步计算（MPCC QP / DRL 推理 / AC-MPC 求解）", lambda m: "—" if not G[m].get("mpc_solve_mean_ms") else f"{G[m]['mpc_solve_mean_ms']['mean']:.2f} ms（P95 {G[m]['mpc_solve_mean_ms']['p95']:.2f}）"),
]
for lab, fn in rows:
    L.append(f"| {lab} | {fn('original')} | {fn('mpcc')} | {fn('drl')} | {fn('acmpc')} |")
L.append("")
L.append("![四方法 25 轮对比](../results/trials_100_comparison.png)\n")
L.append("![四方法逐轮落点](../results/trials_100_per_trial.png)\n")

L.append("## 3. 论文2 AC-MPC：要求对照与本项目实现\n")
L.append("**论文**：A. Romero, E. Aljalbout, Y. Song, D. Scaramuzza, *Actor–Critic Model Predictive Control: Differentiable Optimization Meets Reinforcement Learning for Agile Flight*, IEEE T-RO 42, 2026, DOI 10.1109/TRO.2025.3644945。\n")
L.append("| 论文2要求/组件 | 本仓库实现 | 说明/差异 |")
L.append("|---|---|---|")
L.append("| 神经代价图：观测→每步对角 Q_k、线性 p_k，正定下界（sigmoid） | `pv/acmpc.py::CostMap`：21维观测→192维输出：每步 Q_k(6)、R_k(3)、p_k(6)、r_k(3) + 终端 P(6)、p_N(6)；二次权重 sigmoid∈[0.05,20]/[0.1,60] | 网络192×2 vs 论文512×2；二次权重上界/线性项用 tanh[-1.5,1.5]/[-1,1] 以保证本任务稳定；对角参数化（论文消融表明对角最佳） |")
L.append("| 可微 MPC 作为 actor 最后一层 | `pv/acmpc.py::DiffMPC`：6状态[e_n,e_e,h,v_n,v_e,v_d]、3输入速度；一阶速度环τ=0.16、Δt=0.04、N=10；输入盒约束±0.95/±0.45 m/s；将代价展开为 30 维 box-QP，H=f(cost)，用 25/40 步展开 FISTA 投影梯度求解并反传梯度 | 论文用 diffMPC[31] 与完整四旋翼推力/角速度模型；本任务用视觉伺服速度环模型（与训练环境一致），是任务适配的核心差异；输入约束保留 |")
L.append("| Actor-Critic：PPO-clip + 价值 critic | `scripts/train_acmpc.py`：高斯探索 N(MPC输出, σ²)（σ初值0.15可学习）；PPO clip=0.2、GAE(γ=.99,λ=.95)、4 epochs×minibatch256；ValueCritic 10维物理状态→256×2→1 | 论文 PPO；本任务从零实现 PPO+diffMPC 反传；因状态为视觉几何估计，critic 用10维物理状态（e,h,v,vt_ref,h_des,desc），观测/奖励与部署一致 |")
L.append("| MPVE：MPC预测状态/动作用于价值目标（TD-k trick） | `predicted_rewards` + `critic_state_from_pred`：H=4步预测状态/奖励（与env稠密+终端奖励一致的代理）、TD-k 递推目标，value loss = TD MSE + 0.5·MPVE MSE | 论文 Eq.8/9；本任务 H=4（0.16s）；预测奖励不含视觉丢失项；终端奖励加连续误差惩罚（见下） |")
L.append("| 探索：采样 N(diffMPC,Σ)，部署用确定性 MPC 输出 | `ACMPCPolicy.forward`：训练 a~N(a_mean,σ²)，部署 deterministic=True 直接 u0；动作限幅/执行经同一 action_to_velocity 契约 | 一致 |")
L.append("| 鲁棒性/域随机化（论文做风扰/动力学变化/OOD） | 训练环境随机化 τ∈[0.13,0.28] s、执行延迟、视觉噪声/丢帧、世界系扰动、宽锁定分布；真实 PX4 部署测试模型失配 | 未做论文式系统风扰/参数扫描与 BEM 高保真评测；真实闭环作为 sim2real 检验 |")
L.append("| 可解释性/值函数-MPC代价关系/矩阵消融 | 未做（对角参数化按论文结论采用） | 局限与后续 |")
L.append("")
L.append("- **训练配置**：rollout 2048步×12轮=24 576 env steps；PPO 4 epochs、minibatch256、lr_actor=3e-4、lr_critic=5e-4、γ=0.99、λ=0.95、clip=0.2、entropy coef=0.001、vf coef=0.5、MPVE coef=0.5、H=4；MPC iters=25（训练）/40（评估/部署）；std init=0.15。")
L.append("- **奖励/精度 shaping**：环境原始奖励（跟踪+高度+effort+动作增量+视觉丢失+分级终端奖励）中 <0.12 m 的交接误差都拿+16，PPO 对低于 0.12 m 的精度缺乏梯度；训练奖励额外加 `−60·final_err`（仅到终端交接时，用于 PPO/MPVE），评测/落点仍用真实任务指标，不改变成功判据。")
L.append("- **代价图初始化**：用标称 tracking-MPC 对角权重 Q=[2.5,2.5,1.2,.15,.15,.25]、R=[.8,.8,.8]、终端 P=[12,12,6,.5,.5,.6] 初始化最后一层偏置，权重小随机（0.0005）→初始策略≈标称MPC；PPO 学习残差权重。")
L.append("")
if META:
    n0 = META.get("eval_nominal_40", {}); n1 = META.get("eval_acmpc_40", {})
    L.append("### 3.1 仿真消融：标称代价图 vs PPO+MPVE 学到的代价图（40个留出种子，40步MPC求解）\n")
    L.append("| 策略 | 跟踪成功<0.35m | 严格<0.22m | 交接误差均值(m) | 中位(m) | 最大(m) | 平均回报 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for nm, e in [("标称 tracking-MPC 代价（初始化，未训练）", n0), ("AC-MPC：PPO+MPVE 学习后的神经代价图（部署）", n1)]:
        if e:
            L.append(f"| {nm} | {e.get('success_lt_0_35',0)*100:.0f}% | {e.get('success_lt_0_22',0)*100:.0f}% | {e.get('final_err_mean',float('nan')):.4f} | {e.get('final_err_median',float('nan')):.4f} | {e.get('final_err_max',float('nan')):.4f} | {e.get('return_mean',float('nan')):.2f} |")
    L.append("")
    L.append(f"- 训练过程：最佳 PPO 检查点 **iter {META.get('best_iter','?')}**（共 {META.get('env_steps','?')} 步）；总耗时约 {META.get('wall_seconds',0)/60:.1f} min（CPU 4线程）。训练曲线见 `results/acmpc_training/training_curves.png`；逐迭代日志 `results/acmpc_training/acmpc_log.csv`；每轮检查点 `results/acmpc_training/checkpoints/`。")
    if len(TR):
        r0 = TR.iloc[0]; r1 = TR.iloc[1] if len(TR) > 1 else None; rb = TR[TR.iter == META.get("best_iter", -1)]
        if len(rb):
            rb = rb.iloc[0]
            L.append(f"- 学习趋势（30个验证种子）：iter0 标称 err={r0['eval_err']:.4f}, return={r0['eval_return']:.2f} → best iter{rb['iter']} err={rb['eval_err']:.4f}, return={rb['eval_return']:.2f}；PPO 使交接误差下降约 {(r0['eval_err']-rb['eval_err'])/r0['eval_err']*100:.1f}%，回报保持/改善。MPVE loss 随训练下降到约 {rb['mpve_loss']:.3f}（critic 与 MPC 预测一致性增强）。")
    L.append("- 注：仿真消融与真实 PX4 的 25 轮结果分开报告；仿真100%严格成功不代表真实落点同样小。")
    L.append("")

L.append("## 4. 深化分析：误差预算、控制品质与统计（四方法）\n")
L.append("### 4.1 误差预算与派生指标（均值 ± 标准差；25轮）\n")
L.append("| 指标 | 原方法 | MPCC | DRL-SAC | **AC-MPC** |")
L.append("|---|---:|---:|---:|---:|")
for lab, k, nd, unit in [
    ("终端入口 h≈2.06 m 水平误差", "terminal_entry_err_m", 3, " m"),
    ("盲降入口 h≈0.80 m 水平误差", "blind_entry_err_m", 3, " m"),
    ("触地瞬间水平误差", "touchdown_err_m", 3, " m"),
    ("停桨随车 2 s 后最终落点", "final_err_m", 3, " m"),
    ("粗-精引导误差缩减（终端入口→盲降入口，%）", "terminal_reduction_pct", 1, "%"),
    ("盲降+触地+随车残余漂移（盲降入口→最终）", "blind_drift_m", 3, " m"),
    ("下降段侧向位置标准差（振荡幅度）", "descent_lat_std_m", 3, " m"),
    ("指令抖动 mean|Δcmd|/step", "cmd_jitter_per_step", 4, " m/s"),
    ("实测加速度均值（track+descent）", "actual_accel_mean_mps2", 3, " m/s²"),
    ("高度跟踪 RMSE", "alt_rmse_td_m", 3, " m"),
    ("水平指令饱和步占比", "cmd_sat_frac", 3, ""),
    ("单步计算（MPCC QP / DRL推理 / AC-MPC求解）", "mpc_solve_mean_ms", 2, " ms"),
]:
    L.append(f"| {lab} | {rd_m('original',k,nd,unit)} | {rd_m('mpcc',k,nd,unit)} | {rd_m('drl',k,nd,unit)} | {rd_m('acmpc',k,nd,unit)} |")
L.append("")
L.append("![误差剖面与误差预算（四方法）](../results/analysis_100/phase_error_profile.png)\n")
L.append("![控制平滑性（四方法）](../results/analysis_100/control_smoothness.png)\n")
L.append("![误差预算（四方法）](../results/analysis_100/error_budget.png)\n")

L.append("### 4.2 关键统计检验（成功轮次；MW双侧、Welch、bootstrap 95%CI、Cliff's δ）\n")
L.append("| 指标 | 比较 | 均值差(A−B) | 95% CI | MW p | Welch p | Cliff's δ |")
L.append("|---|---|---:|---|---:|---:|---:|")
focus = ["Final landing offset (m)", "Descent horizontal RMSE (4.1→2.0 m) (m)", "Terminal max horizontal error (m)", "Time from lock to <0.25 m (s)", "Command jitter: mean |Δcmd| per control step (m/s)", "Max tilt (deg)"]
for _, r in PW.iterrows():
    if r["metric"] in focus:
        L.append(f"| {r['metric']} | {r['comparison']} | {r['mean_diff_a_minus_b']:+.4f} | [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}] | {r['mannwhitney_p']:.4f} | {r['welch_p']:.4f} | {r['cliffs_delta']:+.2f} |")
L.append("")

L.append("### 4.3 解读（论文2改进是否有效、相对谁、代价是什么）\n")
def mval(m, k):
    return G[m][k]["mean"]
L.append(f"- **AC-MPC 仿真改进**：标称代价图交接误差 {META.get('eval_nominal_40',{}).get('final_err_mean',float('nan')):.4f} m → PPO+MPVE 后 {META.get('eval_acmpc_40',{}).get('final_err_mean',float('nan')):.4f} m；回报 {META.get('eval_nominal_40',{}).get('return_mean',float('nan')):.2f} → {META.get('eval_acmpc_40',{}).get('return_mean',float('nan')):.2f}。证明可微MPC反传能让神经代价图在标称MPC基础上继续优化精度，而不仅是模仿标称权重。")
L.append(f"- **真实 PX4 四方法**：成功率均25/25。最终落点均值：原 {mval('original','final_gt_hdist_m')*100:.2f} cm、MPCC {mval('mpcc','final_gt_hdist_m')*100:.2f} cm、DRL-SAC {mval('drl','final_gt_hdist_m')*100:.2f} cm、AC-MPC {mval('acmpc','final_gt_hdist_m')*100:.2f} cm；中位 {G['original']['final_gt_hdist_m']['median']*100:.2f}/{G['mpcc']['final_gt_hdist_m']['median']*100:.2f}/{G['drl']['final_gt_hdist_m']['median']*100:.2f}/{G['acmpc']['final_gt_hdist_m']['median']*100:.2f} cm。")
L.append(f"- **相对上一版 DRL-SAC（真实25轮）**：下降 RMSE {mval('drl','descent_gt_hdist_rmse_m'):.3f} → **{mval('acmpc','descent_gt_hdist_rmse_m'):.3f} m**（p<0.0001, δ=+1.00）；终端最大 {mval('drl','terminal_gt_hdist_max_m'):.3f} → **{mval('acmpc','terminal_gt_hdist_max_m'):.3f} m**（p=0.0038, δ=+0.48）；接近时间 {mval('drl','time_to_error_0p25_s'):.2f} → **{mval('acmpc','time_to_error_0p25_s'):.2f} s**（p<0.0001, 25/25轮）；高度RMSE 0.147→0.053 m、抖动0.0765→0.0651 m/s、实测加速度0.830→0.391 m/s²均显著改善；DRL-SAC倾角更低（7.32 vs 8.24°, p<0.0001）。最终落点均值 8.16→7.71 cm、P95 19.81→15.91 cm描述性改善但MW p=0.846不显著，中位6.26→7.56 cm略高。**MPC模型先验+学习代价让下降跟踪/终端误差/接近速度/高度/平滑性显著改善，是论文2核心论点（模型先验×学习代价）的验证；最终落点因共享终端兜底差异不显著。**")
L.append(f"- **相对原方法/MPCC（各有取舍）**：下降 RMSE：AC-MPC {mval('acmpc','descent_gt_hdist_rmse_m'):.3f} m 最低，原方法 {mval('original','descent_gt_hdist_rmse_m'):.3f} m（AC vs 原 p=0.162，不显著）、MPCC {mval('mpcc','descent_gt_hdist_rmse_m'):.3f} m（AC vs MPCC p<0.0001）。原方法终端最大误差最小（0.079 vs AC 0.164 m, p<0.0001）、指令抖动最低（0.0488 vs 0.0651 m/s）、最终落点均值/中位/P95最小（均值6.72 vs AC7.71 cm；MW p=0.614，不显著）；AC-MPC 接近更快（3.36 vs 6.28 s, p<0.0001）、高度跟踪更好（0.053 vs 0.142 m）、实测加速度更低（0.391 vs 0.594 m/s²）、倾角更低（8.24 vs 9.95°）。vs MPCC：AC-MPC 下降/终端/接近/高度/加速度/抖动均更好（p≤0.03），最终落点均值/P95更小但MW p=0.969不显著；单步求解6.44 vs 6.21 ms相近。**没有单一方法全面最优；按指标/效应量/CI解读。**")
L.append(f"- **代价/局限**：AC-MPC 单步求解约 {mval('acmpc','mpc_solve_mean_ms'):.2f} ms（CPU，iters40；高于DRL推理 {mval('drl','mpc_solve_mean_ms'):.2f} ms、MPCC {mval('mpcc','mpc_solve_mean_ms'):.2f} ms），训练约{META.get('wall_seconds',0)/60:.1f} min；观测量/模型为视觉伺服简化模型；未做风扰/动力学参数扫描/实机；真实结果与仿真仍有差距。")
L.append("")

L.append("## 5. AC-MPC 逐轮结果（trials_acmpc_01..25）\n")
x = df[df.method == "acmpc"].copy()
L.append("| 轮次 | 结果 | 最终落点 (m) | 下降 RMSE (m) | 终端最大 (m) | 接近<0.25m (s) | 触地时刻 (s) | 最大倾角 (°) | 单步求解 (ms) |")
L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for _, r in x.iterrows():
    idx = int(str(r["run"]).split("_")[-1])
    def f(k, nd=3):
        v = r.get(k)
        return "—" if pd.isna(v) else f"{float(v):.{nd}f}"
    res = "成功" if bool(r["success"]) else f"失败（{r.get('outcome','')}）"
    L.append(f"| {idx:02d} | {res} | {f('final_gt_hdist_m',4)} | {f('descent_gt_hdist_rmse_m')} | {f('terminal_gt_hdist_max_m')} | {f('time_to_error_0p25_s',2)} | {f('t_touchdown_sim_s',2)} | {f('tilt_max_deg',2)} | {f('mpc_solve_mean_ms',2)} |")
L.append("")
L.append("> 四方法完整逐轮表见 `results/trials_100_metrics.csv`；其余三方法逐轮表见 `docs/TRIALS_75.md`。\n")

L.append("## 6. 结论与局限\n")
L.append("- 按论文2实现了 **神经代价图 + 可微 MPC 最后一层 + actor-critic PPO + MPVE + 输入约束 + 对角二次代价** 的 AC-MPC，并完成真实 PX4 25 轮验证。")
L.append("- 仿真中 PPO+MPVE 在标称代价图上进一步降低交接误差；真实闭环中 AC-MPC 作为 **DRL v2** 与上一版 DRL-SAC、MPCC、原方法同任务对照，结果与统计见上；不把“架构更接近论文2”当作“必然优于其他方法”，以实测为准。")
L.append("- 局限：MPC 模型为简化视觉伺服速度环模型、非四旋翼推力/角速度动力学；未做 Cholesky/Full 矩阵消融、风扰/动力学参数扫描、值函数-代价关系分析、实机；训练 PPO 从标称代价初始化（论文为初始神经代价图+PPO）；线性项边界做了适配；视觉为特征级非 raw-image；目标只直道0.25 m/s。")
L.append("- 复现：`python3 scripts/train_acmpc.py ...`、`bash scripts/run_batch_trials.sh acmpc 25 trials_acmpc 1`、`python3 scripts/analyze_trials.py`、`scripts/aggregate_100_trials.py`、`scripts/analyze_100_deep.py`、`scripts/make_trials_100_figure.py`、`scripts/make_100_report.py`。")
(PROJ / "docs" / "TRIALS_100.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote docs/TRIALS_100.md lines", len(L))
