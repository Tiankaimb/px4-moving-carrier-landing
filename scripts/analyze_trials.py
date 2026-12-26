"""Analyze all trial runs matching prefixes (default: trials_original_*, trials_mpcc_*)
and merge their metrics into results/mission_metrics.json."""
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))
from analyze_mission import analyze  # noqa: E402

RUNS = PROJ / "results" / "runs"
mpath = PROJ / "results" / "mission_metrics.json"
merged = json.loads(mpath.read_text()) if mpath.exists() else {}
prefixes = tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("trials_original_", "trials_mpcc_", "trials_drl_", "trials_acmpc_", "try4", "orig_", "mpcc5", "mpcc6")
for d in sorted(RUNS.iterdir()):
    if not d.is_dir() or not (d / "log.csv").exists() or not (d / "summary_raw.json").exists():
        continue
    if not d.name.startswith(prefixes):
        continue
    try:
        m, _ = analyze(d.name)
        merged[d.name] = m
        print(f"ok {d.name:20s} outcome={m.get('outcome')} success={m.get('success')} final={m.get('final_gt_hdist_m')}")
    except Exception as e:
        print(f"skip {d.name}: {e}")
mpath.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
print("wrote", mpath, "runs", len(merged))
