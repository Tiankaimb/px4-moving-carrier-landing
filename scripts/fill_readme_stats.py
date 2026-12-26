"""Fill the @@...@@ placeholders in README.md from results/trials_25_summary.json."""
import json
import re
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
S = json.loads((RES / "trials_25_summary.json").read_text())["groups"]


def fmt(m, k, nd=3, unit=" m"):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit}（中位 {v['median']:.{nd}f}；{v['min']:.{nd}f}–{v['max']:.{nd}f}）"


def fmt1(m, k, nd=2, unit=" s"):
    v = S[m][k]
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}{unit}（中位 {v['median']:.{nd}f}；{v['min']:.{nd}f}–{v['max']:.{nd}f}）"


def succ(m):
    s = S[m]
    return f"{s['n_success']}/{s['n_total']}（{s['success_rate_pct']:.1f}%）"


rep = {
    "O_SUCCESS": succ("original"), "M_SUCCESS": succ("mpcc"),
    "O_APPROACH": fmt1("original", "time_to_error_0p25_s"), "M_APPROACH": fmt1("mpcc", "time_to_error_0p25_s"),
    "O_STEADY": fmt("original", "steady_track_desc_rmse_m"), "M_STEADY": fmt("mpcc", "steady_track_desc_rmse_m"),
    "O_DESCENT": fmt("original", "descent_gt_hdist_rmse_m"), "M_DESCENT": fmt("mpcc", "descent_gt_hdist_rmse_m"),
    "O_TERMMAX": fmt("original", "terminal_gt_hdist_max_m"), "M_TERMMAX": fmt("mpcc", "terminal_gt_hdist_max_m"),
    "O_FINAL": fmt("original", "final_gt_hdist_m", 3), "M_FINAL": fmt("mpcc", "final_gt_hdist_m", 3),
    "O_TILT": fmt("original", "tilt_max_deg", 2, "°"), "M_TILT": fmt("mpcc", "tilt_max_deg", 2, "°"),
    "O_RIDE": fmt("original", "ride_hdist_max_m"), "M_RIDE": fmt("mpcc", "ride_hdist_max_m"),
    "O_PERC": fmt("original", "perc_mean_ms", 1, " ms"), "M_PERC": fmt("mpcc", "perc_mean_ms", 1, " ms"),
}
ms = S["mpcc"].get("mpc_solve_mean_ms", {})
if ms:
    rep["M_SOLVE"] = f"{ms['mean']:.2f} / {ms['p95']:.2f} ms（中位 {ms['median']:.2f} ms）"
else:
    rep["M_SOLVE"] = "—"
p = PROJ / "README.md"
t = p.read_text(encoding="utf-8")
for k, v in rep.items():
    t = t.replace("@@" + k + "@@", v)
p.write_text(t, encoding="utf-8")
left = re.findall(r"@@[A-Z0-9_]+@@", t)
print("README placeholders left:", left)
for k, v in rep.items():
    print(k, v)
