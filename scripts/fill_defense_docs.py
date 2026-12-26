"""Fill @@TOKENS@@ in docs/DEFENSE_KNOWLEDGE.md and docs/DEFENSE_HANDBOOK.md from results."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
S = json.loads((RES / "trials_all_summary.json").read_text())["groups"]
RD = pd.read_csv(RES / "analysis" / "run_details.csv")
PW = pd.read_csv(RES / "analysis" / "pairwise_tests.csv")
META = json.loads((PROJ / "models" / "drl_meta.json").read_text())
PAIR = {r["metric"] + "|" + r["comparison"]: r for _, r in PW.iterrows()}


def full(m, k, nd=3):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f} m（中位 {v['median']:.{nd}f}；范围 {v['min']:.{nd}f}–{v['max']:.{nd}f}；P95 {v['p95']:.{nd}f}）"


def short(m, k, nd=3):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f} m（中位 {v['median']:.{nd}f}，{v['min']:.{nd}f}–{v['max']:.{nd}f}）"


def mean_sd(m, k, nd=3, unit=""):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit}"


def desc(m):
    v = S[m]["descent_gt_hdist_rmse_m"]
    return f"{v['mean']:.3f} ± {v['std']:.3f} m（中位 {v['median']:.3f}；范围 {v['min']:.3f}–{v['max']:.3f}）"


def termmax(m):
    v = S[m]["terminal_gt_hdist_max_m"]
    return f"{v['mean']:.3f} ± {v['std']:.3f} m（中位 {v['median']:.3f}；范围 {v['min']:.3f}–{v['max']:.3f}）"


def appr(m):
    v = S[m]["time_to_error_0p25_s"]
    return f"{v['mean']:.2f} ± {v['std']:.2f} s（中位 {v['median']:.2f}；范围 {v['min']:.2f}–{v['max']:.2f}）"


def tilt(m):
    v = S[m]["tilt_max_deg"]
    return f"{v['mean']:.2f} ± {v['std']:.2f}°（中位 {v['median']:.2f}；范围 {v['min']:.2f}–{v['max']:.2f}）"


def ride(m):
    v = S[m]["ride_hdist_max_m"]
    return f"{v['mean']:.3f} ± {v['std']:.3f} m（中位 {v['median']:.3f}；范围 {v['min']:.3f}–{v['max']:.3f}）"


def derived(m, k, nd=4, unit=""):
    a = RD[(RD.method == m) & (RD.success == True)][k].astype(float).dropna()
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}{unit}" if len(a) else "—"


def pget(metric, comp, field="mannwhitney_p"):
    r = PAIR.get(metric + "|" + comp)
    return r[field] if r is not None else float("nan")


rep = {}
for m, tag in [("original", "O"), ("mpcc", "M"), ("drl", "D")]:
    g = S[m]
    rep[f"{tag}_SUCCESS"] = f"{g['n_success']}/{g['n_total']}（{g['success_rate_pct']:.1f}%）"
    rep[f"{tag}_STEADY"] = full(m, "steady_track_desc_rmse_m", 3)
    rep[f"{tag}_PERC"] = mean_sd(m, "perc_mean_ms", 1, " ms")
    rep[f"{tag}_FINAL"] = full(m, "final_gt_hdist_m", 3)
    rep[f"{tag}_FINAL_SHORT"] = short(m, "final_gt_hdist_m", 3)
    rep[f"{tag}_DESCENT"] = desc(m)
    rep[f"{tag}_TERMMAX"] = termmax(m)
    rep[f"{tag}_APPROACH"] = appr(m)
    rep[f"{tag}_TILT"] = tilt(m)
    rep[f"{tag}_RIDE"] = ride(m)
    rep[f"{tag}_DESC_SHORT"] = f"{S[m]['descent_gt_hdist_rmse_m']['mean']:.3f} m"
    rep[f"{tag}_APP_SHORT"] = f"{S[m]['time_to_error_0p25_s']['mean']:.2f} s"
    rep[f"{tag}_JITTER"] = derived(m, "cmd_jitter_per_step", 4, " m/s")
    rep[f"{tag}_JITTER_SHORT"] = f"{RD[(RD.method==m)&(RD.success==True)]['cmd_jitter_per_step'].mean():.4f} m/s"
o = S["original"]["final_gt_hdist_m"]
rep["O_MEANCM"] = f"{o['mean']*100:.1f}"
rep["O_MEDCM"] = f"{o['median']*100:.1f}"
rep["O_RANGE"] = f"{o['min']*100:.2f}–{o['max']*100:.2f} cm"
rep["O_P95"] = f"{o['p95']*100:.2f} cm"
d = S["drl"]["final_gt_hdist_m"]
rep["D_HEADLINE"] = f"{S['drl']['n_success']}/25 成功，最终落点均值 {d['mean']*100:.2f} cm、中位 {d['median']*100:.2f} cm、范围 {d['min']*100:.2f}–{d['max']*100:.2f} cm"
rep["D_SUMMARY"] = f"25/25 成功；最终落点均值 {d['mean']*100:.2f} cm、中位 {d['median']*100:.2f} cm、P95 {d['p95']*100:.2f} cm、范围 {d['min']*100:.2f}–{d['max']*100:.2f} cm；下降段 RMSE {S['drl']['descent_gt_hdist_rmse_m']['mean']:.3f} m；接近至<0.25 m 用时 {S['drl']['time_to_error_0p25_s']['mean']:.2f} s"
# compute metrics for DRL QA
drl_rd = RD[(RD.method == "drl") & (RD.success == True)]
jitter = drl_rd["cmd_jitter_per_step"].mean()
infer_mean = S["drl"].get("mpc_solve_mean_ms", {}).get("mean", float("nan"))
infer_p95 = S["drl"].get("mpc_solve_mean_ms", {}).get("p95", float("nan"))
rep["D_DRL_QA"] = (f"真实 PX4 25/25 成功；最终落点均值 {d['mean']*100:.2f} cm、中位 {d['median']*100:.2f} cm、P95 {d['p95']*100:.2f} cm；"
                   f"下降 RMSE {S['drl']['descent_gt_hdist_rmse_m']['mean']:.3f} m；接近至<0.25 m {S['drl']['time_to_error_0p25_s']['mean']:.2f} s；"
                   f"指令抖动 {jitter:.4f} m/s；推理 {infer_mean:.2f} ms/步（P95 {infer_p95:.2f} ms）。")
rep["D_INFER"] = f"{infer_mean:.2f} ± {S['drl']['mpc_solve_mean_ms']['std']:.2f} ms（中位 {S['drl']['mpc_solve_mean_ms']['median']:.2f}；P95 {infer_p95:.2f}）"
rep["D_INFER_SHORT"] = f"{infer_mean:.2f}"
ms = S["mpcc"].get("mpc_solve_mean_ms", {})
rep["M_SOLVE"] = f"{ms.get('mean', float('nan')):.2f} / {ms.get('p95', float('nan')):.2f} ms"
for nm, key in [("T", "eval_teacher"), ("BC", "eval_bc_only"), ("D", "eval_sac_finetuned")]:
    e = META.get(key, {})
    rep[f"{nm}_SIMERR"] = f"{e.get('final_err_mean', float('nan')):.4f}"
    rep[f"{nm}_SIMMED"] = f"{e.get('final_err_median', float('nan')):.4f}"
    rep[f"{nm}_SIMMAX"] = f"{e.get('final_err_max', float('nan')):.4f}"
    rep[f"{nm}_SIMRET"] = f"{e.get('return_mean', float('nan')):.2f}"
rep["D_SIMERR_SHORT"] = f"{META.get('eval_sac_finetuned', {}).get('final_err_mean', float('nan')):.3f} m"
# pairwise tokens
pf = {"OM": "original vs mpcc", "OD": "original vs drl", "MD": "mpcc vs drl"}
for tag, comp in pf.items():
    for met, key in [("Final landing offset (m)", "FINAL"), ("Descent horizontal RMSE (4.1→2.0 m) (m)", "DESC"), ("Time from lock to <0.25 m (s)", "APP")]:
        p = pget(met, comp, "mannwhitney_p"); cd = pget(met, comp, "cliffs_delta")
        if np.isfinite(p):
            rep[f"P_{tag}_{key}"] = f"{p:.4f}"
            rep[f"CD_{tag}_{key}"] = f"{cd:+.2f}"

for fn in ["DEFENSE_KNOWLEDGE.md", "DEFENSE_HANDBOOK.md", "DRL_PRACTICE.md"]:
    p = PROJ / "docs" / fn
    t = p.read_text(encoding="utf-8")
    for k, v in rep.items():
        t = t.replace("@@" + k + "@@", v)
    p.write_text(t, encoding="utf-8")
    left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", t)))
    print(fn, "placeholders left:", left)
p = PROJ / "README.md"
t = p.read_text(encoding="utf-8")
for k, v in rep.items():
    t = t.replace("@@" + k + "@@", v)
p.write_text(t, encoding="utf-8")
print("README.md placeholders left:", sorted(set(re.findall(r"@@[A-Z0-9_]+@@", t))))
print("tokens:", len(rep))
for k in ["O_FINAL_SHORT", "M_FINAL_SHORT", "D_FINAL_SHORT", "D_HEADLINE", "D_INFER_SHORT", "O_JITTER", "D_JITTER", "P_OD_FINAL", "P_OM_DESC", "P_MD_DESC"]:
    print(k, "=", rep.get(k))
