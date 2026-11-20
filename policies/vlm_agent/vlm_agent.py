"""A vision-language model as a direct end-effector policy on RoboTwin.

The model is queried through its command-line client (Codex CLI or Claude Code CLI) once per step. Each query holds
  * frames of the demonstration video (2 fps) and its caption,
  * the current head-camera image and both wrist-camera images (RGB only: no depth, object poses or scene metadata),
  * the measured state of both arms, the camera calibration, the table height and the reach of the arms,
  * the last --mem steps with their head image, answer and feedback, and one-line summaries of the older ones.
The model answers with up to three move_eef commands: absolute world-frame targets of the grasp point over 7 named
dimensions per arm (x, y, z, pitch_deg, roll_deg, yaw_deg, gripper). Unnamed dimensions keep their measured value. Both
arms named in one command move together and are planned, or refused, as a pair. After each command the model is told
whether the target was refused or reached and how far the arm stopped from it. Every query is stateless.

Run through policies/vlm_agent/run.sh, which sets the scene variables of the unit:

  python vlm_agent.py --task move_stapler_pad --demo <video.mp4> --caption "..." --out <dir> [--seeds 100000,100001]

Each episode writes <out>/seed<seed>/episode.json, rollout_<ok|fail>.mp4 and the images of every query.
"""
import argparse, base64, json, os, re, subprocess, sys, tempfile, time, traceback
RT = os.environ.get("ROBOTWIN_ROOT")
assert RT and os.path.isdir(os.path.join(RT, "envs")), "set ROBOTWIN_ROOT to the patched RoboTwin checkout"
sys.path.insert(0, RT); os.chdir(RT)
import numpy as np, yaml, cv2, imageio, av, transforms3d as t3d
from envs import CONFIGS_PATH
from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--demo", default="none"); ap.add_argument("--caption", default="")
ap.add_argument("--instruction", default="Do the task shown in the demonstration in the current scene.")
ap.add_argument("--seeds", default=os.environ.get("ZW_SEED_LIST", ""), help="comma-separated seeds (default: the unit's seeds)")
ap.add_argument("--max_calls", type=int, default=15)
ap.add_argument("--mem", type=int, default=2, help="previous calls kept with image + full answer")
ap.add_argument("--backend", default="codex", choices=["codex", "claude"])
ap.add_argument("--model", default="gpt-6-astra"); ap.add_argument("--effort", default="high")
ap.add_argument("--ignore_done", action="store_true", help="a done answer does not end the episode; only task success or the call budget do")
ap.add_argument("--no_early_stop", action="store_true", help="repeat instruction: run to the call budget and count completions")
ap.add_argument("--tell_time", action="store_true", help="speed instruction: state the elapsed robot time in every query")
a = ap.parse_args()
a.out = os.path.abspath(a.out); os.makedirs(a.out, exist_ok=True)
TMP = tempfile.gettempdir()  # the clients run outside any project directory
CODEX, CLAUDE = os.environ.get("CODEX_BIN", "codex"), os.environ.get("CLAUDE_BIN", "claude")
INST = f"{a.out}/system_prompt.txt"
open(INST, "w").write("You are a robot control policy. Look at the images and answer with only the requested JSON object.\n")
# Codex: no tools, no web search, read-only sandbox
_feat = subprocess.run([CODEX, "features", "list"], capture_output=True, text=True).stdout.splitlines() if a.backend == "codex" else []
LEAN = ["-c", f"model_instructions_file={INST}", "-c", "web_search=disabled"] + \
       sum([["--disable", l.split()[0]] for l in _feat if l.split() and l.split()[-1] == "true"], [])

BIAS = 0.12        # planner (end-effector) frame sits 0.12 m behind the grasp point along its x axis
TABLE_Z = 0.741
DEMO_FPS = 2.0
DOWN = t3d.quaternions.quat2mat(GRASP_DIRECTION_DIC["top_down"])  # straight-down grasp; jaws close along world x
ARMS = ("left", "right"); DIMS = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg", "gripper")
ANGLE_BOUNDS = {"pitch_deg": (-180, 180), "roll_deg": (-90, 90), "yaw_deg": (-180, 180)}


# ---------------------------------------------------------------- pose conventions
def pose_to_dims(ee, grip):
    """RoboTwin end-effector pose -> grasp point and angles from a straight-down grasp (R = Rx(pitch) Ry(roll) Rz(yaw) DOWN)."""
    R = t3d.quaternions.quat2mat(ee[3:7])
    p = np.asarray(ee[:3]) + R[:, 0] * BIAS
    pitch, roll, yaw = np.rad2deg(t3d.euler.mat2euler(R @ DOWN.T, "rxyz"))
    return dict(x=p[0], y=p[1], z=p[2], pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw, gripper=float(grip))


def dims_to_ee(d):
    R = t3d.euler.euler2mat(*np.deg2rad([d["pitch_deg"], d["roll_deg"], d["yaw_deg"]]), "rxyz") @ DOWN
    p = np.array([d["x"], d["y"], d["z"]]) - R[:, 0] * BIAS
    return p.tolist() + t3d.quaternions.mat2quat(R).tolist()


def state(env):
    ep = env.get_obs()["endpose"]
    return {arm: pose_to_dims(ep[f"{arm}_endpose"], ep[f"{arm}_gripper"]) for arm in ARMS}


def fmt_state(st):
    return "; ".join(f"{arm}: " + ", ".join(f"{k}={st[arm][k]:.3f}" if k in ("x", "y", "z") else
                                            f"{k}={st[arm][k]:.0f}" if k.endswith("deg") else f"{k}={st[arm][k]:.2f}"
                                            for k in DIMS) for arm in ARMS)


# ---------------------------------------------------------------- task / env setup
args = yaml.safe_load(open(f"{RT}/task_config/demo_clean.yml")); args["task_name"] = a.task
emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"))); rf = emb[args["embodiment"][0]]["file_path"]
cfg = yaml.safe_load(open(os.path.join(rf, "config.yml")))
args.update(left_robot_file=rf, right_robot_file=rf, dual_arm_embodied=True, left_embodiment_config=cfg,
            right_embodiment_config=cfg, render_freq=0, eval_mode=True)
CLS = getattr(__import__(f"envs.{a.task}", fromlist=[a.task]), a.task)
seeds = [int(x) for x in a.seeds.split(",") if x]
assert seeds, "no seeds: pass --seeds or set ZW_SEED_LIST (bench_env.py)"


def demo_frames(path, fps=DEMO_FPS, width=320):
    c = av.open(path); rate = float(c.streams.video[0].average_rate or 12)
    fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    idx = sorted(set(np.arange(0, len(fr), rate / fps).round().astype(int).tolist() + [len(fr) - 1]))
    h = int(round(fr[0].shape[0] * width / fr[0].shape[1]))
    return [cv2.resize(fr[i], (width, h), interpolation=cv2.INTER_AREA) for i in idx if i < len(fr)], len(fr) / rate


def head_image(obs):
    rgb = obs["observation"]["head_camera"]["rgb"]
    return cv2.resize(rgb, (rgb.shape[1] * 2, rgb.shape[0] * 2), interpolation=cv2.INTER_CUBIC)


def wrist_pair(obs):
    return np.concatenate([obs["observation"]["left_camera"]["rgb"], obs["observation"]["right_camera"]["rgb"]], 1)


def camera_note(obs):
    """Head camera calibration for the 2x image the model sees (pinhole, OpenCV convention)."""
    cam = obs["observation"]["head_camera"]; K = np.asarray(cam["intrinsic_cv"]) * 2; E = np.asarray(cam["extrinsic_cv"])[:3]
    Rcw, t = E[:, :3], E[:, 3]; pos = -Rcw.T @ t; fwd = Rcw.T @ np.array([0, 0, 1.0]); down = Rcw.T @ np.array([0, 1.0, 0])
    return (f"head camera at world {np.round(pos, 3).tolist()}, optical axis {np.round(fwd, 2).tolist()}, image-down "
            f"direction {np.round(down, 2).tolist()}; intrinsics fx={K[0, 0]:.0f} fy={K[1, 1]:.0f} cx={K[0, 2]:.0f} cy={K[1, 2]:.0f} "
            f"(pixel = K [R|t] world, extrinsic [R|t] = {np.round(E, 3).tolist()})")


def project(xyz, obs):
    cam = obs["observation"]["head_camera"]; K = np.asarray(cam["intrinsic_cv"]); E = np.asarray(cam["extrinsic_cv"])[:3]
    p = E @ np.append(xyz, 1.0); u = K @ (p / p[2]); return [int(round(u[0] * 2)), int(round(u[1] * 2))]


PROMPT = """You control a two-armed robot (AgileX ALOHA, arms prefixed left_ and right_, each with a parallel-jaw gripper) in a simulator.
{demo_part}Instruction: {instruction}

World frame: metres, +x to the right (the left arm is on the -x side), +y away from the robot, +z up. The table surface is at z = {tz:.3f}. Measured reach for a straight-down grasp at z 0.80-0.90: the left arm reaches x <= +0.20 at y = -0.25, x <= +0.15 at y = -0.15, x <= +0.05 at y = -0.05 and x <= -0.10 at y = +0.05; the right arm mirrors it (x >= -0.15, -0.10, -0.05, +0.10 at the same y). Straight-down grasps beyond y = +0.10 are out of reach (pitching the gripper forward reaches further). Both arms reach the same point only near x = 0, in a band that is wider closer to the robot (more negative y).
Cameras: Image {cur_idx} is the current head camera view ({W}x{H}); Image {wrist_idx} shows the two wrist cameras (left arm | right arm). {cam}
{mem_part}Measured state now (grasp point = the point between the jaws where an object is held): {state}. In the head image the left grasp point appears near pixel {lpx} and the right near {rpx}.
Earlier steps: {history}

Answer with ONLY a JSON object, no other text:
{{"plan": "<one short sentence>", "commands": [{{"targets": {{"<arm>_<dim>": value, ...}}}}, ...], "done": false}}
Each command is one move_eef: absolute world-frame grasp-point targets. Dimensions per arm: x, y, z (metres), pitch_deg, roll_deg, yaw_deg, gripper (0 = closed, 1 = open), e.g. "left_z": 0.80. Name only the dimensions you intend to change; every unnamed dimension holds its measured value, so lowering one hand 2 cm is a single entry. Orientation angles are degrees measured from a straight-down grasp: at pitch=roll=yaw=0 the gripper points at world -z; pitch_deg turns about world +x (+90 = horizontal pointing at world +y), roll_deg about world +y (range -90..90), yaw_deg about world +z (the jaw rotation of a straight-down grasp; 0 = jaws close along world x). Naming dimensions of both arms moves them simultaneously, and the pair is planned as a unit: if either target is unreachable neither arm moves. A gripper value named with a pose moves the jaw only after the arm has arrived.
To grasp an object on the table, name its own position: no tool offset is yours to add. Scale every motion to how close it is to touching something: full-size moves in free space, a few millimetres per command once within about a centimetre of an object or the table, re-checking the cameras between calls. Large rotations are more reliable in two or three steps; travel first, then turn. Give 1 to 3 commands, executed in order. Set "done": true with no commands when the task is complete."""


def ask_claude(prompt, images, log_dir, call_id):
    """Claude Code CLI: one user message (the images inline as base64 PNG, then the prompt), the same system prompt,
    all tools / MCP / settings / session files off."""
    blocks = []
    for j, im in enumerate(images):
        p = f"{log_dir}/call{call_id:02d}_img{j}.png"; imageio.imwrite(p, im)
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(open(p, "rb").read()).decode()}})
    blocks.append({"type": "text", "text": prompt})
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n"
    cmd = [CLAUDE, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--model", a.model,
           "--effort", a.effort, "--system-prompt", open(INST).read(), "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--no-session-persistence", "--max-turns", "1"]
    t0 = time.time()
    for attempt in range(40):  # usage-limit waits use attempts too
        try: r = subprocess.run(cmd, input=msg, capture_output=True, text=True, timeout=600, cwd=TMP)
        except subprocess.TimeoutExpired: r = subprocess.CompletedProcess(cmd, -1, "", "timeout")
        text, usage = "", {}; rl_status, rl_reset = None, None
        for line in r.stdout.splitlines():
            try: ev = json.loads(line)
            except Exception: continue
            if ev.get("type") == "rate_limit_event":
                rl = ev.get("rate_limit_info", {}); rl_status, rl_reset = rl.get("status"), rl.get("resetsAt")
            if ev.get("type") == "result":
                text = ev.get("result") or ""; usage = ev.get("usage", {}); usage["total_cost_usd"] = ev.get("total_cost_usd")
                if ev.get("is_error"): text = ""
        if text: break
        if rl_status not in (None, "allowed", "allowed_warning") and rl_reset:   # usage limit: wait for the window, never score it
            wait_s = max(60, int(rl_reset - time.time()) + 120)
            print(f"[agent] claude usage limit ({rl_status}), sleeping {wait_s}s until reset", flush=True)
            time.sleep(wait_s); rl_status = None; continue
        wait = min(60 * 2 ** attempt, 1800)
        print(f"[agent] no answer (claude rc={r.returncode}): {(r.stderr or r.stdout)[-300:]!r}; retry in {wait}s", flush=True)
        time.sleep(wait)
    return text, usage, time.time() - t0, r.returncode, r.stderr[-500:]


def ask(prompt, images, log_dir, call_id):
    if a.backend == "claude": return ask_claude(prompt, images, log_dir, call_id)
    paths = []
    for j, im in enumerate(images):
        p = f"{log_dir}/call{call_id:02d}_img{j}.png"; imageio.imwrite(p, im); paths.append(p)
    cmd = [CODEX, "exec", "--json", "--skip-git-repo-check", "-s", "read-only", "-m", a.model,
           "-c", f"model_reasoning_effort={a.effort}"] + LEAN
    for p in paths: cmd += ["-i", p]
    cmd += ["-"]
    t0 = time.time()
    for attempt in range(8):  # no answer (usage limit, network): back off and retry instead of scoring a failure
        try: r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600, cwd=TMP)
        except subprocess.TimeoutExpired: r = subprocess.CompletedProcess(cmd, -1, "", "timeout")
        text, usage = "", {}
        for line in r.stdout.splitlines():
            try: ev = json.loads(line)
            except Exception: continue
            item = ev.get("item") or {}
            if item.get("type") == "agent_message": text = item.get("text", text)
            if ev.get("type") == "turn.completed": usage = ev.get("usage", {})
        if text: break
        wait = min(60 * 2 ** attempt, 1800)
        print(f"[agent] no answer (rc={r.returncode}): {(r.stderr or r.stdout)[-300:]!r}; retry in {wait}s", flush=True)
        time.sleep(wait)
    return text, usage, time.time() - t0, r.returncode, r.stderr[-500:]


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None


TARGET = {"move_stapler_pad": "stapler", "open_microwave": "microwave", "place_bread_basket": "bread", "place_empty_cup": "cup",
          "place_object_scale": "object", "stack_blocks_three": "block1", "stamp_seal": "seal"}


class RepeatCounter:
    """Completions under the repeat instruction, as in the benchmark client: rising edges of the success check. After a
    completion the next one counts only once the object is back within 3 cm (xy) of its start position with the check
    false (articulated objects: joint back below 10% of its range)."""
    def __init__(self, env, check):
        self.env, self.check, self.count, self.prev, self.armed = env, check, 0, False, True
        obj = getattr(env, TARGET.get(env.task_name, ""), None)
        obj = obj[0] if isinstance(obj, (list, tuple)) else obj
        self.art = obj if obj is not None and hasattr(obj, "get_qpos") else None
        self.obj = obj if obj is not None and self.art is None else None
        self.xy0 = self._xy()

    def _xy(self):
        try: return np.array(self.obj.get_pose().p[:2], dtype=float) if self.obj is not None else None
        except Exception: return None

    def _back(self):
        try:
            if self.art is not None:
                lim = self.art.get_qlimits()[0]; return float(self.art.get_qpos()[0]) <= lim[0] + 0.1 * (lim[1] - lim[0])
            xy = self._xy(); return xy is not None and self.xy0 is not None and float(np.linalg.norm(xy - self.xy0)) < 0.03
        except Exception: return False

    def step(self):
        s = bool(self.check())
        if not self.armed: self.armed = (not s) and self._back()
        if s and not self.prev and self.armed: self.count += 1; self.armed = False
        self.prev = s


COUNTER = None


def move_eef(env, targets):
    """Execute one move_eef command. Returns the feedback line."""
    st = state(env); goal = {arm: dict(st[arm]) for arm in ARMS}; named = set()
    for k, v in (targets or {}).items():
        m = re.fullmatch(r"(left|right)_(x|y|z|pitch_deg|roll_deg|yaw_deg|gripper)", str(k))
        if not m: return f"refused: unknown dimension {k!r}"
        arm, dim = m.groups(); v = float(v)
        if dim in ANGLE_BOUNDS and not ANGLE_BOUNDS[dim][0] <= v <= ANGLE_BOUNDS[dim][1]:
            return f"refused: {k}={v} outside {ANGLE_BOUNDS[dim]}"
        if dim == "gripper" and not 0 <= v <= 1: return f"refused: {k}={v} outside [0, 1]"
        goal[arm][dim] = v; named.add(arm)
    pose_arms = [arm for arm in named if any(abs(goal[arm][d] - st[arm][d]) > 1e-6 for d in DIMS[:6])]
    ee = {arm: dims_to_ee(goal[arm]) for arm in ARMS}
    for arm in pose_arms:  # the pair is planned as a unit: any refusal leaves both arms still
        plan = (env.robot.left_plan_path if arm == "left" else env.robot.right_plan_path)(ee[arm])
        if plan["status"] != "Success":
            return f"refused: {arm} target unreachable for the planner; no arm moved"
    cur = env.get_obs()["endpose"]
    keep = {arm: list(cur[f"{arm}_endpose"]) for arm in ARMS}
    grip_now = {arm: float(cur[f"{arm}_gripper"]) for arm in ARMS}
    if pose_arms:
        act = sum([(ee[arm] if arm in pose_arms else keep[arm]) + [grip_now[arm]] for arm in ARMS], [])
        env.take_action(np.array(act), action_type="ee")
        if COUNTER: COUNTER.step()
    if not env.eval_success and any(abs(goal[arm]["gripper"] - grip_now[arm]) > 0.3 for arm in named):
        cur = env.get_obs()["endpose"]
        act = sum([list(cur[f"{arm}_endpose"]) + [goal[arm]["gripper"] if arm in named else float(cur[f"{arm}_gripper"])] for arm in ARMS], [])
        env.take_action(np.array(act), action_type="ee")
        if COUNTER: COUNTER.step()
    after = state(env); notes = []
    for arm in pose_arms:
        err = float(np.linalg.norm([after[arm][d] - goal[arm][d] for d in ("x", "y", "z")]))
        notes.append(f"{arm} reached ({after[arm]['x']:.3f}, {after[arm]['y']:.3f}, {after[arm]['z']:.3f})"
                     + (f", stopped {err * 100:.1f} cm from the target (blocked)" if err > 0.01 else ""))
    return "ok" + (": " + "; ".join(notes) if notes else "")


class SceneLog:
    """Wraps scene.step: counts physics steps (1/250 s each) and records which distractors the robot touches."""
    def __init__(self, scene, robot, distractors):
        self._sc, self._rob, self._dis, self.steps, self.touched = scene, robot, distractors, 0, set()
    def __getattr__(self, n): return getattr(self._sc, n)
    def step(self):
        self._sc.step(); self.steps += 1
        if not self._dis: return
        for ct in self._sc.get_contacts():
            e0, e1 = ct.bodies[0].entity, ct.bodies[1].entity
            if e0 in self._rob and e1 in self._dis: self.touched.add(e1.get_name())
            elif e1 in self._rob and e0 in self._dis: self.touched.add(e0.get_name())


demo_imgs, demo_secs = demo_frames(a.demo) if a.demo != "none" else ([], 0.0)
results = []
for seed in seeds:
    ep_dir = f"{a.out}/seed{seed}"; os.makedirs(ep_dir, exist_ok=True)
    env = CLS(); frames = []; calls = []; history = []; mem = []; ok = False; err = ""; dis, dis0 = [], []; log = None
    try:
        if os.environ.get("ZW_SCENE_DIR"):  # replay the stored distractor layout of this seed
            os.environ["ZW_SCENE"] = os.path.join(os.environ["ZW_SCENE_DIR"], f"{seed}.json"); os.environ.pop("ZW_CLUTTER", None)
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        dis = list(getattr(env, "_zw_clutter_objs", []) or []); dis0 = [np.array(o.get_pose().p) for o in dis]
        robot_links = {l.entity for arm in (env.robot.left_entity, env.robot.right_entity) for l in arm.get_links()}
        log = env.scene = SceneLog(env.scene, robot_links, {getattr(o, "actor", o) for o in dis})
        COUNTER = None
        if a.no_early_stop:
            orig_check = env.check_success; COUNTER = RepeatCounter(env, orig_check); env.check_success = lambda *x, **k: False
        for c in range(a.max_calls):
            obs = env.get_obs(); frames.append(obs["observation"]["head_camera"]["rgb"])
            cur, wr = head_image(obs), wrist_pair(obs); st = state(env)
            nd = len(demo_imgs); recent = mem[-a.mem:]
            images = demo_imgs + [m["img"] for m in recent] + [cur, wr]
            demo_part = (f"Images 1-{nd} are frames of a demonstration of the task, in time order, sampled every {1 / DEMO_FPS:.1f} s "
                         f"(the demonstration lasts {demo_secs:.1f} s)." + (f' Demonstration caption: "{a.caption}".' if a.caption else "") + "\n"
                         if nd else "")
            mem_part = "".join(f"Image {nd + 1 + j} is the head view at call {m['call']}; your answer then was {m['answer']} and the result: {m['fb']}.\n"
                               for j, m in enumerate(recent))
            instruction = a.instruction + (f" Robot time elapsed so far: {log.steps / 250:.1f} s." if a.tell_time else "")
            prompt = PROMPT.format(demo_part=demo_part, instruction=instruction, tz=TABLE_Z, cur_idx=len(images) - 1, wrist_idx=len(images),
                                   W=cur.shape[1], H=cur.shape[0], cam=camera_note(obs), mem_part=mem_part, state=fmt_state(st),
                                   lpx=project([st["left"][k] for k in "xyz"], obs), rpx=project([st["right"][k] for k in "xyz"], obs),
                                   history="; ".join(history[:-a.mem][-6:]) or "none")
            text, usage, secs, rc, stderr = ask(prompt, images, ep_dir, c)
            ans = parse(text)
            calls.append({"call": c, "sim_s_before": round(log.steps / 250, 2), "secs": round(secs, 1), "rc": rc, "usage": usage,
                          "answer": text[:2000], "stderr": stderr if rc else ""})
            if not ans:
                history.append(f"call {c}: (unparseable answer)"); mem.append(dict(call=c, img=cur, answer="(unparseable)", fb="nothing executed")); continue
            if ans.get("done") and not a.ignore_done: break
            fbs = []
            for cmd in (ans.get("commands") or [])[:3]:
                try: fb = move_eef(env, cmd.get("targets") if isinstance(cmd, dict) else None)
                except Exception as e: fb = f"refused: bad command ({str(e)[:60]})"
                fbs.append(fb); frames.append(env.get_obs()["observation"]["head_camera"]["rgb"])
                if env.eval_success: break
            fb = " | ".join(fbs) or ("no commands executed; the episode continues" if ans.get("done") else "no commands")
            history.append(f"call {c}: {str(ans.get('plan', ''))[:120]} [{fb[:160]}]")
            mem.append(dict(call=c, img=cur, answer=json.dumps(ans.get("commands"))[:600], fb=fb[:400]))
            if env.eval_success: break
        ok = bool(COUNTER.count >= 1) if COUNTER else bool(env.eval_success or env.check_success())
    except Exception:
        err = traceback.format_exc().splitlines()[-1]; traceback.print_exc()
    try: disp = [round(float(np.linalg.norm(np.array(o.get_pose().p) - p0)), 4) for o, p0 in zip(dis, dis0)]
    except Exception: disp = None
    try: env.close_env()
    except Exception: pass
    if frames: imageio.mimsave(f"{ep_dir}/rollout_{'ok' if ok else 'fail'}.mp4", frames, fps=4)
    steps = log.steps if log else 0
    json.dump({"task": a.task, "seed": seed, "success": ok, "completions": COUNTER.count if COUNTER else None, "calls": calls,
               "history": history, "error": err, "distractor_disp_m": disp, "distractor_contacts": sorted(log.touched) if log else [],
               "instruction": a.instruction, "caption": a.caption, "sim_steps": steps, "sim_s": round(steps / 250, 2)},
              open(f"{ep_dir}/episode.json", "w"), indent=1)
    results.append(ok)
    tok = sum(x["usage"].get("input_tokens", 0) for x in calls)
    print(f"[agent] {a.task} seed {seed}: success={ok} calls={len(calls)} secs={sum(x['secs'] for x in calls):.0f} in_tokens={tok}"
          + (f" completions={COUNTER.count}" if COUNTER else "") + f" {err}", flush=True)
print(f"[agent] {a.task} demo={os.path.basename(a.demo)}: {sum(results)}/{len(results)}", flush=True)
