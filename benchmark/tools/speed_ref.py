"""Measure a policy's speed reference times T_ref from its `base` results.

  python benchmark/tools/speed_ref.py results/<policy> > speed_ref_<policy>.json

T_ref of a task is the mean rollout time of the successful `base` episodes, in physics time (250 steps per second).
The speed instructions use it ("This task normally takes about T_ref seconds ...") and so does the scorer:

  SPEED_REF_JSON=speed_ref_<policy>.json bash policies/<policy>/run.sh text_speed_fast_ref <task>
  python benchmark/tools/score.py results/<policy> --speed_ref speed_ref_<policy>.json

The values we measured for the four reference policies are in conditions.SPEED_REF.
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as S

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("results", help="results directory of one policy (holds a base/ unit)")
a = ap.parse_args()

times = {}
for unit_dir in glob.glob(os.path.join(a.results, "base")) + glob.glob(os.path.join(a.results, "base+*")):
    if glob.glob(os.path.join(unit_dir, "stseed-*")):
        for task, ok, rec in S.client_episodes(unit_dir):
            trace = S.load_trace(rec["trace"]) if ok else None
            end = [x["t"] for x in trace or [] if x.get("end")]
            if end: times.setdefault(task, []).append(end[-1] * S.DT)
    else:
        for task, ok, e in S.vlm_episodes(unit_dir):
            if ok and e.get("sim_s"): times.setdefault(task, []).append(e["sim_s"])

if not times:
    raise SystemExit(f"no successful base episodes under {a.results}")
ref = {t: round(sum(v) / len(v)) for t, v in sorted(times.items())}
for t, v in sorted(times.items()):
    print(f"{t}: T_ref {ref[t]} s from {len(v)} successful episodes", file=sys.stderr)
print(json.dumps(ref, indent=1))
