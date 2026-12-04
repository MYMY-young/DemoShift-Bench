"""Run DemoShift-Bench for one policy and print its scores.

  python eval.py --policy zero_wam --task place_empty_cup --condition base --episodes 1   # quick check
  python eval.py --policy zero_wam                                                         # the whole benchmark
  python eval.py --policy policies/my_policy/my_policy.py:MyPolicy                                           # your own policy
  python eval.py --policy astra                                                            # a VLM agent

--policy is zero_wam, astra, opus, or path/to/file.py:ClassName for your own policy (see policies/my_policy/).
The script starts the policy server, runs every selected condition, stops the server and scores the results.
Results go to results/<name>/.
"""
import argparse, os, re, signal, socket, subprocess, sys, time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(line_buffering=True)
TOOLS = os.path.join(REPO, "benchmark", "tools")


def env_with_paths():
    """Environment with the default third_party/ locations (setup/paths.sh)."""
    out = subprocess.run(["bash", "-c", f'source "{REPO}/setup/paths.sh" && env -0'], capture_output=True, text=True,
                         check=True).stdout
    return dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def wait_for(log, pattern, proc, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            sys.exit(f"server exited, see {log}")
        if os.path.exists(log) and re.search(pattern, open(log, errors="ignore").read()):
            return
        time.sleep(5)
    sys.exit(f"server did not start in {timeout} s, see {log}")


def units(task, condition):
    """(unit, task) pairs from bench_env.py --list, filtered by task and condition name."""
    out = subprocess.run([sys.executable, os.path.join(TOOLS, "bench_env.py"), "--list"], capture_output=True,
                         text=True, check=True).stdout.split("\n")
    pairs = [tuple(l.split()) for l in out if l.strip()]
    keep = []
    for u, t in pairs:
        if task and t != task: continue
        if condition and re.split(r"[+~@]", u)[0] != condition: continue
        keep.append((u, t))
    if not keep:
        sys.exit("no unit matches --task/--condition (see python benchmark/tools/bench_env.py --list)")
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="zero_wam, astra, opus, or file.py:ClassName")
    ap.add_argument("--task", help="one task, e.g. place_empty_cup (default: all seven)")
    ap.add_argument("--condition", help="one condition, e.g. base or vp_topview (default: all)")
    ap.add_argument("--episodes", type=int, help="first N seeds per task (default: all 50)")
    ap.add_argument("--gpu", default="0", help="GPU for the policy server and the simulator")
    ap.add_argument("--name", help="results/<name> (default: from --policy)")
    ap.add_argument("--action", default="qpos", choices=["qpos", "ee"], help="action space of your own policy")
    a = ap.parse_args()

    env = env_with_paths()
    env["CUDA_VISIBLE_DEVICES"] = a.gpu
    if a.episodes: env["EPISODES"] = str(a.episodes)
    custom = ":" in a.policy
    name = a.name or (os.path.splitext(os.path.basename(a.policy.split(":")[0]))[0] if custom else a.policy)
    results = os.path.join(REPO, "results", name); env["RESULTS"] = results
    os.makedirs(os.path.join(results, "logs"), exist_ok=True)
    todo = units(a.task, a.condition)

    server, log = None, os.path.join(results, "logs", "server.log")
    port = str(free_port()); env["PORT"] = port
    if a.policy == "zero_wam":
        latents = os.path.join(REPO, "latents"); env["LATENT_ROOT"] = latents
        if not os.path.isdir(os.path.join(latents, "human")):
            print("[eval] encoding the demonstrations once (policies/zero_wam/make_latents.py)")
            subprocess.run([sys.executable, os.path.join(REPO, "policies/zero_wam/make_latents.py"), "--zero_wam",
                            env["ZERO_WAM_ROOT"], "--model", os.path.join(env["ZERO_WAM_ROOT"],
                            "checkpoints/zero-wam-posttrain-robotwin"), "--out", latents], env=env, check=True)
        senv = dict(env, MODEL_PATH=os.path.join(env["ZERO_WAM_ROOT"], "checkpoints/zero-wam-posttrain-robotwin"),
                    MASTER_PORT=str(free_port()), SAVE_ROOT=os.path.join(results, "server_vis"))
        server = subprocess.Popen(["bash", "evaluation/robotwin/launch_server.sh"], cwd=env["ZERO_WAM_ROOT"],
                                  env=senv, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        script = "policies/zero_wam/run.sh"
    elif a.policy in ("astra", "opus"):
        env["AGENT"] = a.policy
        script = "policies/vlm_agent/run.sh"
    elif custom:
        env.update(NAME=name, ACTION=a.action)
        server = subprocess.Popen([sys.executable, os.path.join(REPO, "policies/my_policy/server.py"),
                                   "--policy", a.policy, "--port", port], env=env, stdout=open(log, "w"),
                                  stderr=subprocess.STDOUT, start_new_session=True)
        script = "policies/my_policy/run.sh"
    else:
        sys.exit("--policy must be zero_wam, astra, opus, or file.py:ClassName")
    if server:
        print(f"[eval] starting the {name} server on port {port} (log: {log})")
        wait_for(log, r"server listening|\[my_policy server\]", server)

    try:
        # a new policy needs its speed reference times (from its base results) before the speed conditions
        speed = [p for p in todo if p[0].startswith("text_speed")]
        rest = [p for p in todo if not p[0].startswith("text_speed")]
        for i, (u, t) in enumerate(rest + speed):
            if custom and u.startswith("text_speed") and "SPEED_REF_JSON" not in env:
                ref = os.path.join(results, "speed_ref.json")
                r = subprocess.run([sys.executable, os.path.join(TOOLS, "speed_ref.py"), results], capture_output=True,
                                   text=True)
                if r.returncode: sys.exit("speed conditions need successful base episodes first:\n" + r.stdout + r.stderr)
                open(ref, "w").write(r.stdout); env["SPEED_REF_JSON"] = ref
                print(f"[eval] speed reference times: {ref}")
            print(f"[eval] ({i + 1}/{len(todo)}) {u} {t}")
            subprocess.run(["bash", os.path.join(REPO, script), u, t], env=env, cwd=REPO,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        if server:
            os.killpg(server.pid, signal.SIGTERM)

    cmd = [sys.executable, os.path.join(TOOLS, "score.py"), results]
    if a.policy in ("astra", "opus"): cmd += ["--policy", a.policy]
    if "SPEED_REF_JSON" in env: cmd += ["--speed_ref", env["SPEED_REF_JSON"]]
    print(f"[eval] results in {results} (per-unit logs in {results}/logs)\n")
    subprocess.run(cmd, cwd=REPO)


if __name__ == "__main__":
    main()
