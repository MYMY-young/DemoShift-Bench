"""Score a results directory.

  python benchmark/tools/score.py <results dir> [<results dir> ...] [--policy zero_wam|worldscape|astra|opus] [--per_task]

<results dir> holds one directory per unit, as written by the run scripts:
  client policies (Zero-WAM, WorldScape)  <unit>/stseed-*/actions/<task>/<ep>_<success>.npz, contact_trace_<task>/, ...
  VLM agents                               <unit>/<task>/seed<seed>/episode.json
Units of the same condition and task are pooled (place_object_scale objects, arm variants, @k repeats).
A condition's score is the mean over tasks of the per-task rates. An axis score is the mean over its conditions.

Scoring rules
  default                 task success
  text_repeat             exactly two task completions in the episode (the task, then once more)
  text_arm_only~<arm>     success and the arms used == the instructed arms. Client policies: the arms whose fingers
                          touched the task object (contact trace). VLM agents: the arms whose commanded gripper closed.
  text_negation*          success, no robot link touched a distractor, and no distractor moved more than 1 cm
  text_speed_*_ref        success and rollout time T <= 0.75 T_ref (2x) or T >= 1.5 T_ref (0.5x). T is physics
                          time (1/250 s per step), T_ref = conditions.SPEED_REF[policy][task].
"""
import argparse, collections, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conditions as C

DT = 1 / 250  # RoboTwin physics step (s)
FAST, SLOW, DISP_M = 0.75, 1.5, 0.01
ARMS = {"left": {"left"}, "right": {"right"}, "both": {"left", "right"},
        "notleft": {"right"}, "notright": {"left"}}  # "Do not use the left / right arm."
# substrings of the actor names that count as the task object for the arm rule (None: any object but scale and table)
ARM_TARGET = {"move_stapler_pad": ["stapler"], "place_empty_cup": ["cup"], "stamp_seal": ["seal"],
              "place_bread_basket": ["bread"], "place_object_scale": None, "stack_blocks_three": ["block", "box"],
              "open_microwave": ["link_"]}
DISTRACTORS = C.SEEN_POOL + C.UNSEEN_POOL


def parse_unit(unit):
    cond = re.split(r"[+~@]", unit)[0]
    arm = re.search(r"~([a-z]+)", unit)
    return cond, arm.group(1) if arm else None


# ---------------------------------------------------------------- client policies
def client_episodes(unit_dir):
    """Yields (task, success, record) per episode. record has the contact trace path, completions, ..."""
    for sd in sorted(glob.glob(os.path.join(unit_dir, "stseed-*"))):
        repeats = {}
        for f in glob.glob(os.path.join(sd, "repeat_count_*.jsonl")):
            task = os.path.basename(f)[len("repeat_count_"):-len(".jsonl")]
            for line in open(f):
                x = json.loads(line); repeats[(task, x["episode"])] = x["completions"]
        for f in sorted(glob.glob(os.path.join(sd, "actions", "*", "*.npz"))):
            task = os.path.basename(os.path.dirname(f))
            m = re.match(r"(\d+)_(True|False)\.npz$", os.path.basename(f))
            if not m: continue
            ep, ok = int(m.group(1)), m.group(2) == "True"
            trace = os.path.join(sd, f"contact_trace_{task}", f"{ep}_{m.group(2)}.json")
            if not os.path.exists(trace):  # older client versions wrote some tasks to contact_trace/
                trace = os.path.join(sd, "contact_trace", f"{ep}_{m.group(2)}.json")
            yield task, ok, {"trace": trace,
                             "completions": repeats.get((task, ep))}


def load_trace(path):
    try:
        return [x for x in json.load(open(path)) if isinstance(x, dict)]
    except (OSError, ValueError):
        return None


def client_arms(task, trace):
    arms, target = set(), ARM_TARGET[task]
    for x in trace:
        for k in x.get("contacts", {}):
            link, obj = k.split("->", 1)
            if link[:2] not in ("fl", "fr"): continue
            hit = any(z in obj for z in target) if target else not any(z in obj for z in ("scale", "table", "link"))
            if hit: arms.add("left" if link[1] == "l" else "right")
    return arms


def client_score(cond, arm, task, ok, rec, policy):
    if cond == "text_repeat":
        return rec["completions"] == 2
    if not ok:
        return False
    if cond in ("text_arm_only", "text_negation", "text_negation_between") or cond.startswith("text_speed_"):
        trace = load_trace(rec["trace"])
        if trace is None:
            raise SystemExit(f"missing contact trace {rec['trace']}")
    if cond == "text_arm_only":
        return client_arms(task, trace) == ARMS[arm]
    if cond in ("text_negation", "text_negation_between"):
        touched = any(any(d in k.split("->", 1)[1] for d in DISTRACTORS) for x in trace for k in x.get("contacts", {}))
        try:
            moved = max(json.load(open(rec["trace"][:-5] + "_blocks.json"))["block_displacement_m"] or [0]) > DISP_M
        except (OSError, ValueError, KeyError):
            moved = False
        return not touched and not moved
    if cond.startswith("text_speed_"):
        end = [x["t"] for x in trace if x.get("end")]
        return speed_ok(cond, end[-1] * DT if end else None, policy, task)
    return True


# ---------------------------------------------------------------- VLM agents
def vlm_episodes(unit_dir):
    for f in sorted(glob.glob(os.path.join(unit_dir, "*", "seed*", "episode.json"))):
        e = json.load(open(f))
        yield e["task"], bool(e.get("success")), e


def vlm_arms(e):
    closed = set()
    for c in e.get("calls", []):
        try:
            ans = json.loads(c["answer"])
        except (TypeError, ValueError, KeyError):
            continue
        for cmd in ans.get("commands", []):
            for a in ("left", "right"):
                g = cmd.get("targets", {}).get(f"{a}_gripper")
                if g is not None and g < 0.5: closed.add(a)
    return closed


def vlm_score(cond, arm, task, ok, e, policy):
    if cond == "text_repeat":
        return (e.get("completions") or 0) == 2
    if not ok:
        return False
    if cond == "text_arm_only":
        return vlm_arms(e) == ARMS[arm]
    if cond in ("text_negation", "text_negation_between"):
        return not e.get("distractor_contacts") and max(e.get("distractor_disp_m") or [0]) <= DISP_M
    if cond.startswith("text_speed_"):
        return speed_ok(cond, e.get("sim_s"), policy, task)
    return True


SPEED_REF_OVERRIDE = {}


def speed_ok(cond, T, policy, task):
    if T is None:
        return False
    ref = SPEED_REF_OVERRIDE.get(task) or C.SPEED_REF[policy][task]
    return T <= FAST * ref if "fast" in cond else T >= SLOW * ref


# ---------------------------------------------------------------- summary
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="one or more results directories (pooled)"); ap.add_argument("--policy", default="zero_wam", choices=sorted(C.SPEED_REF))
    ap.add_argument("--per_task", action="store_true", help="also print every task's k/n")
    ap.add_argument("--speed_ref", default="", help="JSON file {task: T_ref in s} for a policy not in conditions.SPEED_REF")
    a = ap.parse_args()
    if a.speed_ref:
        SPEED_REF_OVERRIDE.update(json.load(open(a.speed_ref)))

    counts = collections.defaultdict(lambda: [0, 0])  # (cond, task) -> [good, n]
    for unit_dir in sorted(d for r in a.results for d in glob.glob(os.path.join(r, "*"))):
        unit = os.path.basename(unit_dir)
        cond, arm = parse_unit(unit)
        if cond.removeprefix("gen_") not in C.COND: continue
        if glob.glob(os.path.join(unit_dir, "stseed-*")):
            eps, score = client_episodes(unit_dir), client_score
        else:
            eps, score = vlm_episodes(unit_dir), vlm_score
        for task, ok, rec in eps:
            c = counts[(cond, task)]
            c[0] += bool(score(cond, arm, task, ok, rec, a.policy)); c[1] += 1
    if not counts:
        raise SystemExit(f"no episodes found under {' '.join(a.results)}")

    cond_score = {}
    print(f"{'condition':24s} {'tasks':>5s} {'episodes':>8s} {'score %':>8s}")
    for cond in sorted({c for c, _ in counts}, key=lambda c: (list(C.COND).index(c.removeprefix("gen_")), c)):
        rates = {t: k / n for (c, t), (k, n) in counts.items() if c == cond and n}
        cond_score[cond] = 100 * sum(rates.values()) / len(rates)
        n = sum(counts[(cond, t)][1] for t in rates)
        print(f"{cond:24s} {len(rates):5d} {n:8d} {cond_score[cond]:8.1f}")
        if a.per_task:
            for t in sorted(rates):
                k, m = counts[(cond, t)]
                print(f"    {t:22s} {k:3d}/{m:<3d} {100 * k / m:6.1f}")

    print(f"\n{'axis':14s} score %  conditions")
    axes = collections.defaultdict(list)
    for cond, s in cond_score.items():
        if not cond.startswith("gen_"):
            axes[C.COND[cond][0]].append((cond, s))
    for axis, items in axes.items():
        print(f"{axis:14s} {sum(s for _, s in items) / len(items):7.1f}  {', '.join(c for c, _ in items)}")


if __name__ == "__main__":
    main()
