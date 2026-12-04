"""Check the benchmark scenes in RoboTwin, or draw new distractor layouts.

Run in the RoboTwin environment with ROBOTWIN_ROOT pointing at the patched RoboTwin checkout.

  python scenes.py verify <unit> <task> [--n 5] [--expert]
      Builds the first n seeds of the unit (all with --n 0). Seeds with a scene file are compared with the object
      poses stored in it. --expert also runs RoboTwin's scripted expert in every scene.
      `verify base <task> --expert` is a quick test of the installation.
  python scenes.py sample <condition> <task> <out_dir> [--seeds 100000,100001] [--n 5]
      Draws distractors for a distractor condition and writes <out_dir>/<seed>.json in the format of scenes/.
"""
import argparse, contextlib, importlib, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_env, conditions as C

RT = os.environ.get("ROBOTWIN_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "RoboTwin")
assert RT and os.path.isdir(os.path.join(RT, "envs")), "run setup/install.sh, or set ROBOTWIN_ROOT to a patched RoboTwin checkout"
sys.path.insert(0, RT); os.chdir(RT)
import numpy as np, yaml
from envs import CONFIGS_PATH

SCENE_VARS = ("ZW_SCENE", "ZW_SCENE_DIR", "ZW_CLUTTER", "ZW_CLUTTER_N", "ZW_CLUTTER_STRICT", "ZW_CLUTTER_BETWEEN",
              "ZW_MIN_SEP", "ZW_INSTANCE")


def task_args(task):
    args = yaml.safe_load(open(f"{RT}/task_config/demo_clean.yml")); args["task_name"] = task
    emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")))
    robot = emb[args["embodiment"][0]]["file_path"]
    cfg = yaml.safe_load(open(os.path.join(robot, "config.yml")))
    args.update(left_robot_file=robot, right_robot_file=robot, dual_arm_embodied=True, left_embodiment_config=cfg,
                right_embodiment_config=cfg, render_freq=0, eval_mode=True)
    return args


def snapshot(env):
    """Names and poses of everything on the table."""
    r = lambda v: [round(float(x), 5) for x in v]
    objs = []
    for e in env.scene.get_all_actors():
        if e.get_name() in ("", "table", "wall", "ground"): continue
        p = e.get_pose(); objs.append({"name": e.get_name(), "p": r(p.p), "q": r(p.q)})
    for art in env.scene.get_all_articulations():
        if art in (env.robot.left_entity, env.robot.right_entity): continue
        p = art.get_root_pose()
        objs.append({"name": art.get_name(), "articulation": True, "p": r(p.p), "q": r(p.q), "qpos": r(art.get_qpos())})
    return {"objects": objs}


def build(task, seed, env_vars, expert=False):
    """Set up the task for one seed under the given scene variables. Returns (snapshot, placed distractors, expert)."""
    for k in SCENE_VARS: os.environ.pop(k, None)
    os.environ.update({k: v for k, v in env_vars.items() if v})
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    ok = None
    with contextlib.redirect_stdout(io.StringIO()):
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **task_args(task))
        snap, placed = snapshot(env), list(getattr(env, "record_cluttered_objects", []))
        if expert:
            try:
                env.play_once(); ok = bool(env.plan_success and env.check_success())
            except Exception:
                ok = False
        try: env.close_env()
        except Exception: pass
    return snap, placed, ok


def same(a, b, tol=2e-3):
    if [o["name"] for o in a["objects"]] != [o["name"] for o in b["objects"]]: return False
    return all(np.allclose(x["p"], y["p"], atol=tol) for x, y in zip(a["objects"], b["objects"]))


def verify(a):
    unit = bench_env.unit(a.unit, a.task)
    seeds = [int(s) for s in unit["ZW_SEED_LIST"].split(",")]
    bad = 0
    for seed in seeds[:a.n or None]:
        env_vars = {k: unit[k] for k in ("ZW_MIN_SEP", "ZW_INSTANCE")}
        stored = None
        if unit["ZW_SCENE_DIR"]:
            env_vars["ZW_SCENE"] = os.path.join(unit["ZW_SCENE_DIR"], f"{seed}.json")
            stored = json.load(open(env_vars["ZW_SCENE"]))
        snap, placed, ok = build(a.task, seed, env_vars, expert=a.expert)
        msg = f"{a.unit} {a.task} seed {seed}: {len(snap['objects'])} objects"
        if stored:
            match = same(stored["scene"], snap) and len(placed) == len(stored["modifiers"]["distractors"])
            bad += not match
            msg += f", {len(placed)} distractors, matches scene file: {match}"
        if a.expert:
            msg += f", expert success: {ok}"
        print(msg, flush=True)
    print(f"checked {len(seeds[:a.n or None])} seeds, {bad} differ from their scene file")
    return bad


def sample(a):
    _, _, tasks, mods, _ = C.COND[a.condition]
    assert mods.get("distractors") and a.task in tasks, f"{a.condition} has no sampled distractors for {a.task}"
    draw = {"ZW_CLUTTER": mods["pool"], "ZW_CLUTTER_N": str(mods["n"]), "ZW_CLUTTER_STRICT": "1"}
    sep = {}
    if mods.get("between"):
        sep = {"ZW_MIN_SEP": str(C.BETWEEN_SEP[a.task])}
        draw.update(sep, ZW_CLUTTER_BETWEEN=C.BETWEEN_PAIR[a.task])
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else \
        json.load(open(os.path.join(HERE, "..", "seeds.json")))[a.task]["seeds"][:a.n or None]
    os.makedirs(a.out, exist_ok=True)
    for seed in seeds:
        path = os.path.join(a.out, f"{seed}.json")
        try:
            _, placed, _ = build(a.task, seed, draw)
        except Exception as e:  # the wider layout does not fit for this seed
            print(f"{a.task} seed {seed}: skipped ({type(e).__name__})", flush=True); continue
        spec = {"task": a.task, "seed": seed, "condition": a.condition, "modifiers": {"distractors": placed}}
        with open(path, "w") as f: json.dump(spec, f, indent=1)
        # replay the file: settled poses, and whether the scripted expert still solves the scene
        snap, _, ok = build(a.task, seed, {**sep, "ZW_SCENE": path}, expert=True)
        spec.update(scene=snap)
        with open(path, "w") as f: json.dump(spec, f, indent=1)
        n_between = sum(1 for d in placed if d.get("between"))
        print(f"{a.task} seed {seed}: {len(placed)} distractors ({n_between} on the path), expert success: {ok}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("unit"); v.add_argument("task")
    v.add_argument("--n", type=int, default=5); v.add_argument("--expert", action="store_true")
    s = sub.add_parser("sample"); s.add_argument("condition"); s.add_argument("task"); s.add_argument("out")
    s.add_argument("--seeds", default=""); s.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    sys.exit(1 if (verify(a) if a.cmd == "verify" else sample(a)) else 0)
