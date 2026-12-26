"""Fill @@AC_...@@ tokens in docs/ACMPC_PRACTICE.md from 100-run summary/analysis."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
S = json.loads((RES / "trials_100_summary.json").read_text())["groups"]
RD = pd.read_csv(RES / "analysis_100" / "run_details.csv")
PW = pd.read_csv(RES / "analysis_100" / "pairwise_tests.csv")
PAIR = {r["metric"] + "|" + r["comparison"]: r for _, r in PW.iterrows()}


def full(m, k, nd=3):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f} m（中位 {v['median']:.{nd}f}；范围 {v['min']:.{nd}f}–{v['max']:.{nd}f}；P95 {v['p95']:.{nd}f}）"


def short(m, k, nd=3):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f} m（中位 {v['median']:.{nd}f}，{v['min']:.{nd}f}–{v['max']:.{nd}f}）"


def a(m, k, nd=3, unit=""):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit}（中位 {v['median']:.{nd}f}，范围 {v['min']:.{nd}f}–{v['max']:.{nd}f}）"


def rd_m(m, k, nd=4, unit=""):
    x = RD[(RD.method == m) & (RD.success == True)][k].astype(float).dropna()
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}{unit}"


def pget(metric, comp, field="mannwhitney_p"):
    r = PAIR.get(metric + "|" + comp); return float(r[field]) if r is not None else float("nan")


def fmtp(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


rep = {
    "AC_SUCCESS": f"{S['acmpc']['n_success']}/{S['acmpc']['n_total']}（{S['acmpc']['success_rate_pct']:.1f}%）",
    "AC_FINAL": full("acmpc", "final_gt_hdist_m"),
    "AC_DESCENT": full("acmpc", "descent_gt_hdist_rmse_m"),
    "AC_TERMMAX": full("acmpc", "terminal_gt_hdist_max_m"),
    "AC_APPROACH": a("acmpc", "time_to_error_0p25_s", 2, " s"),
    "AC_TILT": a("acmpc", "tilt_max_deg", 2, "°"),
    "AC_RIDE": full("acmpc", "ride_hdist_max_m"),
    "AC_JITTER": rd_m("acmpc", "cmd_jitter_per_step", 4, " m/s"),
    "AC_INFER": a("acmpc", "mpc_solve_mean_ms", 2, " ms"),
}
# improvement narrative vs DRL-SAC
o, m, d, ac = S["original"], S["mpcc"], S["drl"], S["acmpc"]
lines = []
lines.append(f"- 最终落点：DRL-SAC 均值 {d['final_gt_hdist_m']['mean']*100:.2f} cm/中位 {d['final_gt_hdist_m']['median']*100:.2f} cm → AC-MPC 均值 **{ac['final_gt_hdist_m']['mean']*100:.2f} cm/中位 {ac['final_gt_hdist_m']['median']*100:.2f} cm**，P95 {d['final_gt_hdist_m']['p95']*100:.2f}→{ac['final_gt_hdist_m']['p95']*100:.2f} cm；MW p={fmtp(pget('Final landing offset (m)','drl vs acmpc'))}，Cliff δ={pget('Final landing offset (m)','drl vs acmpc','cliffs_delta'):+.2f}。")
lines.append(f"- 下降段跟踪：RMSE {d['descent_gt_hdist_rmse_m']['mean']:.3f} → **{ac['descent_gt_hdist_rmse_m']['mean']:.3f} m**；MW p={fmtp(pget('Descent horizontal RMSE (4.1→2.0 m) (m)','drl vs acmpc'))}，Cliff δ={pget('Descent horizontal RMSE (4.1→2.0 m) (m)','drl vs acmpc','cliffs_delta'):+.2f}；接近至<0.25 m：{d['time_to_error_0p25_s']['mean']:.2f} → **{ac['time_to_error_0p25_s']['mean']:.2f} s**（n={d['time_to_error_0p25_s']['n']}→{ac['time_to_error_0p25_s']['n']}）。")
lines.append(f"- 终端段最大水平误差：{d['terminal_gt_hdist_max_m']['mean']:.3f} → **{ac['terminal_gt_hdist_max_m']['mean']:.3f} m**；终端入口误差（h≈2.06m）{rd_m('drl','terminal_entry_err_m',3,' m')} → {rd_m('acmpc','terminal_entry_err_m',3,' m')}；盲降入口（h≈0.80m）{rd_m('drl','blind_entry_err_m',3,' m')} → {rd_m('acmpc','blind_entry_err_m',3,' m')}。")
lines.append(f"- 控制/代价：最大倾角 {d['tilt_max_deg']['mean']:.2f}→{ac['tilt_max_deg']['mean']:.2f}°；指令抖动 {rd_m('drl','cmd_jitter_per_step',4,' m/s')}→{rd_m('acmpc','cmd_jitter_per_step',4,' m/s')}；单步求解/推理 {d['mpc_solve_mean_ms']['mean']:.2f}→{ac['mpc_solve_mean_ms']['mean']:.2f} ms（AC-MPC 每步解25/40次FISTA box-QP，高于纯MLP推理，但仍远小于感知~100ms；实时性可接受）。")
rep["AC_IMPROVE"] = "\n".join(lines)
# vs original/MPCC
lines = []
lines.append(f"- 最终落点：原方法 {o['final_gt_hdist_m']['mean']*100:.2f} cm、MPCC {m['final_gt_hdist_m']['mean']*100:.2f} cm、AC-MPC **{ac['final_gt_hdist_m']['mean']*100:.2f} cm**；三者中位 {o['final_gt_hdist_m']['median']*100:.2f}/{m['final_gt_hdist_m']['median']*100:.2f}/{ac['final_gt_hdist_m']['median']*100:.2f} cm。AC-MPC vs 原方法 MW p={fmtp(pget('Final landing offset (m)','original vs acmpc'))}（δ={pget('Final landing offset (m)','original vs acmpc','cliffs_delta'):+.2f}）；vs MPCC p={fmtp(pget('Final landing offset (m)','mpcc vs acmpc'))}（δ={pget('Final landing offset (m)','mpcc vs acmpc','cliffs_delta'):+.2f}）。")
lines.append(f"- 下降 RMSE：原方法 {o['descent_gt_hdist_rmse_m']['mean']:.3f} m、MPCC {m['descent_gt_hdist_rmse_m']['mean']:.3f} m、AC-MPC {ac['descent_gt_hdist_rmse_m']['mean']:.3f} m；AC-MPC vs 原方法 p={fmtp(pget('Descent horizontal RMSE (4.1→2.0 m) (m)','original vs acmpc'))}、vs MPCC p={fmtp(pget('Descent horizontal RMSE (4.1→2.0 m) (m)','mpcc vs acmpc'))}。")
lines.append(f"- 终端最大水平误差：原 {o['terminal_gt_hdist_max_m']['mean']:.3f}、MPCC {m['terminal_gt_hdist_max_m']['mean']:.3f}、AC-MPC {ac['terminal_gt_hdist_max_m']['mean']:.3f} m；接近至<0.25m：原 {o['time_to_error_0p25_s']['mean']:.2f}、MPCC {m['time_to_error_0p25_s']['mean']:.2f}、AC-MPC {ac['time_to_error_0p25_s']['mean']:.2f} s；倾角：原 {o['tilt_max_deg']['mean']:.2f}、MPCC {m['tilt_max_deg']['mean']:.2f}、AC-MPC {ac['tilt_max_deg']['mean']:.2f}°；单步计算：MPCC {m['mpc_solve_mean_ms']['mean']:.2f}、AC-MPC {ac['mpc_solve_mean_ms']['mean']:.2f} ms。")
lines.append("- **结论**：以实际25轮为准：AC-MPC 相对上一版 DRL-SAC 在下降跟踪/终端误差/接近时间上的改进见上；相对原方法/MPCC 的最终落点与下降RMSE/统计显著性按上面数据解读——若最终落点差异不显著，不宣称统计显著超越；若某项显著优于其他方法，如实写明并给出效应量CI。AC-MPC 的模型先验+学习代价机制是论文2核心，但整机性能仍受共享终端、模型失配、PX4执行延迟与sim2real影响。")
rep["AC_VS"] = "\n".join(lines)
rep["AC_VIDEO_RUN"] = "trials_acmpc_23"
rep["AC_FINAL_SHORT"] = short("acmpc", "final_gt_hdist_m")
rep["AC_MEANCM"] = f"{ac['final_gt_hdist_m']['mean']*100:.2f}"
rep["AC_MEDCM"] = f"{ac['final_gt_hdist_m']['median']*100:.2f}"
rep["AC_P95CM"] = f"{ac['final_gt_hdist_m']['p95']*100:.2f}"
rep["AC_DESC_SHORT"] = f"{ac['descent_gt_hdist_rmse_m']['mean']:.3f} m"
rep["AC_APP_SHORT"] = f"{ac['time_to_error_0p25_s']['mean']:.2f} s"
rep["AC_TILT_SHORT"] = f"{ac['tilt_max_deg']['mean']:.2f}°"
rep["AC_JITTER_SHORT"] = f"{RD[(RD.method=='acmpc')&(RD.success==True)]['cmd_jitter_per_step'].mean():.4f} m/s"
rep["AC_SOLVE_SHORT"] = f"{ac['mpc_solve_mean_ms']['mean']:.2f} ms"
rep["AC_IMPROVE_SUMMARY"] = (f"最终落点均值 {d['final_gt_hdist_m']['mean']*100:.2f}→{ac['final_gt_hdist_m']['mean']*100:.2f} cm、"
                             f"下降 RMSE {d['descent_gt_hdist_rmse_m']['mean']:.3f}→{ac['descent_gt_hdist_rmse_m']['mean']:.3f} m、"
                             f"终端最大 {d['terminal_gt_hdist_max_m']['mean']:.3f}→{ac['terminal_gt_hdist_max_m']['mean']:.3f} m、"
                             f"接近时间 {d['time_to_error_0p25_s']['mean']:.2f}→{ac['time_to_error_0p25_s']['mean']:.2f} s、"
                             f"单步求解 {d['mpc_solve_mean_ms']['mean']:.2f}→{ac['mpc_solve_mean_ms']['mean']:.2f} ms")
rep["AC_VS_SUMMARY"] = (f"最终落点 原 {o['final_gt_hdist_m']['mean']*100:.2f} / MPCC {m['final_gt_hdist_m']['mean']*100:.2f} / AC-MPC {ac['final_gt_hdist_m']['mean']*100:.2f} cm；"
                        f"下降 RMSE 原 {o['descent_gt_hdist_rmse_m']['mean']:.3f} / MPCC {m['descent_gt_hdist_rmse_m']['mean']:.3f} / AC-MPC {ac['descent_gt_hdist_rmse_m']['mean']:.3f} m；"
                        f"接近 原 {o['time_to_error_0p25_s']['mean']:.2f} / MPCC {m['time_to_error_0p25_s']['mean']:.2f} / AC-MPC {ac['time_to_error_0p25_s']['mean']:.2f} s")
for tag, comp in [("OA", "original vs acmpc"), ("MA", "mpcc vs acmpc"), ("DA", "drl vs acmpc")]:
    for key, met in [("FINAL", "Final landing offset (m)"), ("DESC", "Descent horizontal RMSE (4.1→2.0 m) (m)"),
                     ("TERM", "Terminal max horizontal error (m)"), ("APP", "Time from lock to <0.25 m (s)"),
                     ("TILT", "Max tilt (deg)")]:
        p = pget(met, comp); dlt = pget(met, comp, "cliffs_delta")
        rep[f"P_{tag}_{key}"] = fmtp(p) if np.isfinite(p) else "—"
        rep[f"CD_{tag}_{key}"] = f"{dlt:+.2f}" if np.isfinite(dlt) else "—"
for fn in ["ACMPC_PRACTICE.md", "DEFENSE_KNOWLEDGE.md", "DEFENSE_HANDBOOK.md"]:
    p = PROJ / "docs" / fn; t = p.read_text(encoding="utf-8")
    for k, v in rep.items(): t = t.replace("@@" + k + "@@", v)
    p.write_text(t, encoding="utf-8")
    print(fn, "placeholders left:", sorted(set(re.findall(r"@@[A-Z0-9_]+@@", t))))
p = PROJ / "README.md"; t = p.read_text(encoding="utf-8")
for k, v in rep.items(): t = t.replace("@@" + k + "@@", v)
p.write_text(t, encoding="utf-8")
print("README.md placeholders left:", sorted(set(re.findall(r"@@[A-Z0-9_]+@@", t))))
print("AC_FINAL:", rep["AC_FINAL"]); print("AC_DESCENT:", rep["AC_DESCENT"])
print("AC_IMPROVE:\n", rep["AC_IMPROVE"]); print("AC_VS:\n", rep["AC_VS"])
