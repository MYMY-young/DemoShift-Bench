"""Settings of one evaluation unit (a condition on a task), printed as shell exports.

  eval "$(python bench_env.py <condition> <task>)"
  POLICY=opus python bench_env.py text_speed_fast_ref stamp_seal   # speed instructions use the policy's reference time
  python bench_env.py --list [conditions] [tasks]                  # all units, one "<unit> <task>" per line

Condition names are the keys of conditions.COND, optionally with
  gen_<cond>      Zero-WAM's generated demonstration instead of our human recording (reference and scene conditions)
  <cond>+<obj>    place_object_scale only: the seeds whose object is <obj> (bell / stapler / mouse) with that object's demo
  <cond>~<arm>    text_arm_only only: the seeds whose arm instruction is <arm> (text_arm_mix.json)
  <cond>@<k>      k-th repeat of a unit (same settings, results stored under the suffixed name)

Exports
  ZW_SEED_LIST    evaluation seeds, in order
  ZW_SCENE_DIR    directory of per-seed scene files (distractor poses), empty if the scene is unchanged
  ZW_MIN_SEP      minimum object-target distance of the "between" layouts
  ZW_INSTANCE     1 = add look-alike instances of the task object
  ZW_STEP_SCALE   factor on RoboTwin's step limit
  ZW_NO_EARLY_STOP 1 = run every episode to the step limit and count task completions (repeat instruction)
  ZW_TRACE_OBJ    task actors whose contacts are logged
  ZW_ROBOT_TEXT   instruction given to the robot next to the demonstration ("" = none)
  ZW_VGS          Zero-WAM video_guidance_scale (-1 = official setting without robot text, 1 = use ZW_ROBOT_TEXT)
  DEMO_SET        demonstration latent set for Zero-WAM (policies/zero_wam/make_latents.py)
  DEMO_VIDEO      demonstration video in demos/human/ ("" for generated demonstrations)
  DEMO_CAPTION    caption of that demonstration
  DEMO_CAPTION_QWEN  caption Qwen3-VL wrote from that video (demos/captions_qwen.json), for text-only policies

Environment
  POLICY          zero_wam (default), worldscape, astra or opus: selects the reference times of the speed instructions
  SPEED_REF_JSON  {task: T_ref in s} for a POLICY not in conditions.SPEED_REF (benchmark/tools/speed_ref.py)
  EPISODES        N = keep only the first N seeds of each task's seed list (the objects and arms of those seeds). The
                  reference results use all 50 for Zero-WAM, 30 for WorldScape and 10 for the VLM agents.
"""
import json, os, re, shlex, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conditions as C

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
load = lambda name: json.load(open(os.path.join(ROOT, name)))
QWEN = json.load(open(os.path.join(ROOT, "..", "demos", "captions_qwen.json")))


def unit(cond, task, policy="zero_wam", episodes=0):
    cond = re.sub(r"@\d+$", "", cond)
    obj, arm = (re.search(sep + r"(\w+)", cond) for sep in (r"\+", "~"))
    obj, arm = obj and obj.group(1), arm and arm.group(1)
    cond = re.split(r"[+~]", cond)[0]
    generated = cond.startswith("gen_")
    if generated: cond = cond[len("gen_"):]
    axis, desc, tasks, mods, variant = C.COND[cond]
    assert task in tasks, f"{cond} is not defined for {task}"
    assert obj is None or (task == "place_object_scale" and obj in C.SCALE_OBJECTS), (obj, task)
    assert obj is None or not mods.get("instance"), f"{cond} always uses the bell"
    assert (arm is not None) == (cond == "text_arm_only"), "text_arm_only needs ~<arm>, other conditions take none"
    text = C.robot_text(cond, task, obj, arm, policy)
    assert not generated or (variant == "original" and not text), f"gen_ is not defined for {cond}"

    seeds = load("seeds.json")[task]["seeds"]
    env = {"ZW_CLUTTER": "", "ZW_CLUTTER_N": "", "ZW_CLUTTER_BETWEEN": "", "ZW_SCENE_DIR": "", "ZW_MIN_SEP": ""}
    if mods.get("distractors"):  # distractor poses are replayed from the scene files
        env["ZW_SCENE_DIR"] = os.path.join(ROOT, "scenes", mods["distractors"], task)
    if mods.get("between"):
        between = load("between_seeds.json")[task]
        env["ZW_MIN_SEP"] = str(C.BETWEEN_SEP[task])
        seeds = between["by_object"][obj] if obj else between["seeds"]
    elif obj:
        seeds = load("scale_seed_objects.json")["by_object"][obj]
    if mods.get("instance") and task == "open_microwave":  # two microwaves side by side: own seed list
        seeds = load("microwave_instance_seeds.json")["seeds"]
    if mods.get("between"): first = set(load("between_seeds.json")[task]["seeds"][:episodes or None])
    elif mods.get("instance") and task == "open_microwave": first = set(seeds[:episodes or None])
    else: first = set(load("seeds.json")[task]["seeds"][:episodes or None])
    seeds = [s for s in seeds if s in first]
    if arm:
        mix = load("text_arm_mix.json")[task]
        assert arm in C.ARM_TEXT, arm
        seeds = [s for s in seeds if mix.get(str(s)) == arm]
    env["ZW_SEED_LIST"] = ",".join(map(str, seeds))
    env["ZW_INSTANCE"] = "1" if mods.get("instance") else ""
    env["ZW_STEP_SCALE"] = "2" if cond == "text_speed_slow_ref" else ""
    env["ZW_NO_EARLY_STOP"] = "1" if cond == "text_repeat" else ""
    env["ZW_TRACE_OBJ"] = C.TARGET[task]
    env["ZW_ROBOT_TEXT"], env["ZW_VGS"] = text, "1" if text else "-1"

    sfx = f"_{obj}" if obj and obj != "bell" else ""
    if generated:
        env["DEMO_SET"], env["DEMO_VIDEO"], env["DEMO_CAPTION"] = "generated", "", ""
    elif variant == "other_task":
        other = C.OTHER_TASK[task]
        env["DEMO_SET"], env["DEMO_VIDEO"] = "human_other_task", f"{C.DEMO_PREFIX[other]}_original.mp4"
        env["DEMO_CAPTION"] = C.caption(other)
    else:
        env["DEMO_SET"] = ("human" if variant == "original" else f"human_{cond}") + sfx
        env["DEMO_VIDEO"] = f"{C.DEMO_PREFIX[task]}{sfx}_{variant}.mp4"
        env["DEMO_CAPTION"] = C.caption(task, obj)
    env["DEMO_CAPTION_QWEN"] = QWEN.get(env["DEMO_VIDEO"], "")
    return env


def units(conds=None, tasks=None, episodes=0):
    """Every (unit, task) of the benchmark: place_object_scale is split by object, text_arm_only by instructed arm."""
    for cond, (_, _, cond_tasks, mods, _) in C.COND.items():
        if conds and cond not in conds: continue
        for task in cond_tasks:
            if tasks and task not in tasks: continue
            for arm in (C.ARM_TEXT if cond == "text_arm_only" else [None]):
                # with instance distractors the object on the scale is always the bell
                split = task == "place_object_scale" and not mods.get("instance")
                for obj in (C.SCALE_OBJECTS if split else [None]):
                    name = cond + (f"~{arm}" if arm else "") + (f"+{obj}" if obj else "")
                    if unit(name, task, episodes=episodes)["ZW_SEED_LIST"]: yield name, task


if __name__ == "__main__":
    episodes = int(os.environ.get("EPISODES") or 0)
    if sys.argv[1] == "--list":  # [conditions] [tasks], comma separated
        pick = [x.split(",") if x not in ("", "all") else None for x in (sys.argv[2:] + ["", ""])[:2]]
        for name, task in units(*pick, episodes=episodes): print(name, task)
    else:
        for k, v in unit(sys.argv[1], sys.argv[2], os.environ.get("POLICY", "zero_wam"), episodes).items():
            print(f"export {k}={shlex.quote(v)}")
