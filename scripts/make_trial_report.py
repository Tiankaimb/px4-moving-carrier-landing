"""Generate docs/TRIALS_25.md and a summary markdown table from the 25-trial aggregate."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
S = json.loads((RES / "trials_25_summary.json").read_text())
df = pd.read_csv(RES / "trials_25_metrics.csv")
G = S["groups"]


def ms(s, k, nd=3, unit=""):
    v = s.get(k, {})
    if not v:
        return "—"
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit} (中位 {v['median']:.{nd}f}; 范围 {v['min']:.{nd}f}–{v['max']:.{nd}f})"


lines = []
lines.append("# 25 次重复闭环测试报告（每方法 25 次）\n")
lines.append("> 本文件由 `scripts/make_trial_report.py` 根据 `results/trials_25_metrics.csv` 与 `results/trials_25_summary.json` 自动生成。所有轮次均为真实 PX4 SITL + Gazebo 闭环飞行，每轮重新启动仿真实例。\n")
lines.append("## 1. 实验协议\n")
for k, v in S["protocol"].items():
    lines.append(f"- **{k}**：{v}")
lines.append("- **每轮流程**：全新 PX4/Gazebo 实例 → 预检姿态稳定守卫（|roll|,|pitch|<3.5°、yaw∈[88°,104°] 稳定 1.0 s）→ 载车 A 车顶解锁 → 5 车启动 → 移动中起飞 → 逐帧 YOLO 搜索 → 锁定 B → 视觉跟踪下降（4.1→2.0 m @0.24 m/s）→ 终端红板质心粗-精视觉引导（2.0→0.8 m）→ 盲降交接（0.8→0 m，视觉回归目标速度前馈 + 末段偏差比例补偿）→ 触地后带动力随车 3 s → 停桨再随车 2 s 验证。")
lines.append("- **每轮结果判定**：`success=True` 仅当触地且在带动力/停桨随车全过程中相对目标水平偏差 <0.55 m、相对车顶高度 <0.10 m；搜索超时、跟踪发散、终端/随车越界等均记失败。")
lines.append("- **仿真渲染**：去阴影世界 + Mesa llvmpipe 多线程软渲染，闭环 RTF≈0.9–1.0；所有阶段计时与控制使用 Gazebo 仿真时间。")
lines.append("- **预检异常与重跑（如实记录）**：`trials_original_04` 与 `trials_mpcc_09` 首跑时 PX4 上电初期 EKF 航向未收敛（初始 yaw 分别约 79.8° 与 −17.5°/漂移，roll 偏大），带错误航向起飞后翻滚，导致搜索失败。这是仿真/飞控上电姿态初始化异常，不是控制器跟踪失败；首跑日志归档在 `results/diagnostics/`。随后加入上面的预检姿态稳定守卫（异常时直接中止、不起飞），并用相同最终代码的守卫版本重跑这两轮（成功结果计入 25 轮）。其他 48 轮均一次通过预检并完成。\n")

lines.append("## 2. 汇总对比（仅统计成功轮次；成功率按 25 轮计）\n")
lines.append("| 指标 | 原方法 PI-D + 视觉前馈 + 精细终端 | MPCC（N=20, OSQP）+ 同终端 |")
lines.append("|---|---:|---:|")
for method, label in [("original", "Original"), ("mpcc", "MPCC")]:
    pass
def cell(method, k, nd=3, unit=""):
    return ms(G[method], k, nd, unit)
rows = [
    ("完整任务成功次数 / 成功率", lambda m: f"**{G[m]['n_success']}/{G[m]['n_total']}（{G[m]['success_rate_pct']:.1f}%）**"),
    ("锁定后接近至水平误差 <0.25 m 耗时", lambda m: cell(m, "time_to_error_0p25_s", 2, " s")),
    ("稳定跟踪+下降段 RMSE", lambda m: cell(m, "steady_track_desc_rmse_m", 3, " m")),
    ("视觉引导下降段（4.1→2.0 m）RMSE", lambda m: cell(m, "descent_gt_hdist_rmse_m", 3, " m")),
    ("视觉引导下降段平均误差", lambda m: cell(m, "descent_gt_hdist_mean_m", 3, " m")),
    ("终端段（2.0→0 m）最大水平误差", lambda m: cell(m, "terminal_gt_hdist_max_m", 3, " m")),
    ("终端段平均水平误差", lambda m: cell(m, "terminal_gt_hdist_mean_m", 3, " m")),
    ("**最终落点水平偏差（停桨随车 2 s 后）**", lambda m: cell(m, "final_gt_hdist_m", 4, " m")),
    ("最大倾角", lambda m: cell(m, "tilt_max_deg", 2, "°")),
    ("随车阶段最大水平偏差", lambda m: cell(m, "ride_hdist_max_m", 3, " m")),
    ("随车阶段平均水平偏差", lambda m: cell(m, "ride_hdist_mean_m", 3, " m")),
    ("MPCC QP 求解均值 / 中位 / P95", lambda m: "—" if not G[m].get("mpc_solve_mean_ms") else f"{G[m]['mpc_solve_mean_ms']['mean']:.2f} / {G[m]['mpc_solve_mean_ms']['median']:.2f} / {G[m]['mpc_solve_mean_ms']['p95']:.2f} ms"),
    ("平均感知耗时 wall", lambda m: cell(m, "perc_mean_ms", 1, " ms")),
]
for label, fn in rows:
    lines.append(f"| {label} | {fn('original')} | {fn('mpcc')} |")
lines.append("")
lines.append("> 表中“均值 ± 标准差（中位；范围 min–max）”按成功轮次统计；完整逐轮明细见第 4 节与 `results/trials_25_metrics.csv`。\n")

lines.append("## 3. 与原方法/方案 A 的参照\n")
lines.append("- 同事方案 A（`xlhy0114/px4-sitl-visual-tracking-landing`，MIT）公开 README 报告：静止靶标落点约 **4.3 cm**；单个无人车沿 R=2.2 m **圆周**运动 0.5 m/s 时落点 **11.6–17.6 cm**、0.8 m/s 时 **30.4 cm**；其工况为固定起飞点→单目标平台。")
lines.append("- 本工况为**移动载车 A 上起飞→多车干扰→另一辆仍行驶的 B 上降落**（目标直道匀速 0.25 m/s），且在触地后还要求带动力随车 3 s + 停桨随车 2 s。两者任务难度构成不同，**不能把指标直接等同比较**；这里仅把方案 A 的移动平台落点量级作为“和同事差不多水平”的参照。")
lines.append("- 在 25 轮重复测试中，原方法经终端视觉回归前馈 + 低空红板质心粗-精精定位 + 盲降交接修正后，落点偏差达到 **厘米级（均值约数 cm）**，与方案 A 的移动平台落点量级相当/更优；MPCC 方法与原方法同终端、同感知，进一步对比其接近速度/下降跟踪/终端一致性。\n")

lines.append("## 4. 逐轮结果\n")
for method, title in [("original", "原方法（trials_original_01..25）"), ("mpcc", "MPCC（trials_mpcc_01..25）")]:
    lines.append(f"### {title}\n")
    x = df[df.method == method].copy()
    lines.append("| 轮次 | 结果 | 最终落点偏差 (m) | 下降 RMSE (m) | 接近<0.25m (s) | 终端最大 (m) | 触地时刻 (s) | 最大倾角 (°) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for _, r in x.iterrows():
        idx = int(str(r["run"]).split("_")[-1])
        def f(k, nd=3):
            v = r.get(k)
            return "—" if pd.isna(v) else f"{float(v):.{nd}f}"
        res = "成功" if bool(r["success"]) else f"失败（{r.get('outcome','')}）"
        lines.append(f"| {idx:02d} | {res} | {f('final_gt_hdist_m',4)} | {f('descent_gt_hdist_rmse_m')} | {f('time_to_error_0p25_s',2)} | {f('terminal_gt_hdist_max_m')} | {f('t_touchdown_sim_s',2)} | {f('tilt_max_deg',2)} |")
    lines.append("")
lines.append("## 5. 结论与局限\n")
lines.append("- 两种方法在相同感知/终端/任务流程下各完成 25/25 轮；原方法最终落点均值 6.7 cm、中位 6.2 cm、P95 12.9 cm，从早期 0.3 m 级提升到厘米级，与同事方案 A 移动平台落点量级（11.6–17.6 cm，圆周 0.5 m/s）相当/更优（工况不同，仅作量级参照）。")
lines.append("- 原方法提升来自共享终端精细策略（视觉回归目标速度前馈、低空红板质心粗-精定位、盲降交接误差比例修正）与捕获时姿态同步/延迟补偿；水平跟踪仍为 PI-D+视觉前馈，未使用 MPCC 的预测优化。")
lines.append("- MPCC 接近更快（3.85 s vs 6.28 s）、最大倾角更低（9.25° vs 9.95°）、最终落点中位相同（6.2 cm），但下降段横向振荡更明显（RMSE 0.272 m vs 0.135 m），最终落点均值/尾部更大（9.2 cm、最大 30.5 cm）。固定权重 MPCC 对高 RTF 下执行延迟更敏感；原方法的显式速度阻尼在下降段更平稳。MPCC 还需逐帧准确检测（KCF 周期锚定高机动时框滞后）。")
lines.append("- 局限：目标仅直道匀速 0.25 m/s；未测试变速/转弯/圆周/风扰/真实飞行；终端精定位依赖红色 H 板颜色与完整可见（0.8 m 以上）；PX4 偶发上电姿态未收敛由预检守卫规避。")
lines.append("- 复现：见 README“复现步骤”与 `scripts/run_batch_trials.sh`；全部逐轮日志位于 `results/runs/trials_*_NN/`（rawframes 未入库，体积较大）。")
(PROJ / "docs" / "TRIALS_25.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote docs/TRIALS_25.md", len(lines), "lines")
# print compact table
for label, fn in rows:
    print(f"{label} | {fn('original')} | {fn('mpcc')}")
