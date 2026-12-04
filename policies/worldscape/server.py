"""WorldScape Policy 2.0 server for the benchmark client (end-effector action checkpoints).

Run in the WorldScape environment:

  python policies/worldscape/server.py --wsp_root <WorldScape-Policy checkout> --zero_wam <Zero-WAM checkout> \
      --ckpt <checkpoint dir> [--port 29700]

The server wraps WorldScape's RoboTwin bridge (experiments/robotwin/wsp2_policy/deploy_policy.py: same checkpoint
loading, adapter, observation history and memory-reset schedule) behind the msgpack websocket protocol of the
benchmark client (ZW_BACKEND=wsp, ZW_WSP_ACTION=ee). The 20-D end-effector state is built from the client's raw
link-6 poses and gripper values (obs["ee_raw"]). predict returns [replan_steps, 16] end-effector targets.

Requests are dicts: {op: reset, instruction, demo: path or ""}, {op: predict, obs: [RoboTwin observations sampled
since the last prediction]}, {op: commit, finished: bool}.

A demonstration video can be passed as the persistent visual prompt (50 uniformly sampled frames). The bridge resets
the policy memory every `memory_reset_chunks` chunks, which also clears the visual prompt, so the demo is sent again
on the first prediction after every reset. The reference results use text only (demo "").
"""
import argparse, os, sys, time, traceback
from collections import deque
from dataclasses import replace

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--port", type=int, default=29700)
ap.add_argument("--wsp_root", default=os.environ.get("WSP_ROOT"), help="WorldScape-Policy checkout")
ap.add_argument("--zero_wam", default=os.environ.get("ZERO_WAM_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "Zero-WAM"), help="Zero-WAM checkout (message packing)")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--demo_hw", default="240,320")
a = ap.parse_args()
os.environ["WSP_ACTION_SPACE"] = "eef"
assert a.wsp_root and a.zero_wam, "--wsp_root and --zero_wam are required"
sys.path[:0] = [a.wsp_root, os.path.join(a.wsp_root, "src"),
                os.path.join(a.wsp_root, "experiments", "robotwin", "wsp2_policy"),
                os.path.join(a.zero_wam, "evaluation", "robotwin")]

import torch, yaml, av, cv2
import websockets.sync.server
from msgpack_numpy import Packer, unpackb
import deploy_policy as dp
from skipjack.ft.eef_eval import pose_to_eef10


def eef_state(o):
    r = o["ee_raw"]
    return np.concatenate([pose_to_eef10(r["left"][:3], r["left"][3:7], r["left_gripper"]),
                           pose_to_eef10(r["right"][:3], r["right"][3:7], r["right_gripper"])])

if os.environ.get("WSP_QWEN"):  # checkpoints that store a Qwen3-VL path: point it at a local copy
    import functools
    dp.build_wan22_policy_from_checkpoint = functools.partial(dp.build_wan22_policy_from_checkpoint,
                                                              vlm_pretrained_path=os.environ["WSP_QWEN"],
                                                              vlm_attn_implementation=os.environ.get("WSP_VLM_ATTN", "flash_attention_2"))

cfg = yaml.safe_load(open(os.path.join(a.wsp_root, "experiments", "robotwin", "wsp2_policy", "deploy_policy.yml")))
cfg = {k: v for k, v in cfg.items() if v is not None}
cfg.update(ckpt_setting=a.ckpt, seed=a.seed, device="cuda", log_inference=False)
cfg.pop("mode", None)  # use the checkpoint's own mode
if os.environ.get("WSP_MODE"): cfg["mode"] = os.environ["WSP_MODE"]
P = dp.WSP2RoboTwinPolicy(cfg)
DEMO_H, DEMO_W = map(int, a.demo_hw.split(","))


def load_demo(path, n=50):
    """Uniformly sample n frames, centre-crop to the head camera's aspect, resize; -> [1, n, 1, 3, H, W] in [0, 1]."""
    frames = [f.to_ndarray(format="rgb24") for f in av.open(path).decode(video=0)]
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    out = []
    for i in idx:
        f = frames[i]; h, w = f.shape[:2]; tw = int(round(h * DEMO_W / DEMO_H))
        if tw <= w:
            x0 = (w - tw) // 2; f = f[:, x0:x0 + tw]
        else:
            th = int(round(w * DEMO_H / DEMO_W)); y0 = (h - th) // 2; f = f[y0:y0 + th]
        out.append(cv2.resize(f, (DEMO_W, DEMO_H), interpolation=cv2.INTER_AREA))
    v = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255.0  # n,3,H,W
    return v[None, :, None].to(P.device)


class Session:
    def __init__(self):
        self.demo = None; self.demo_pending = False; self.instruction = ""

    def reset(self, instruction, demo):
        P.reset()
        self.instruction = instruction
        self.demo = load_demo(demo) if demo else None
        self.demo_pending = self.demo is not None
        return {"ok": True, "mode": P.mode.value, "demo_frames": 0 if self.demo is None else int(self.demo.shape[1])}

    def predict(self, obs_list):
        # mirror WSP2RoboTwinPolicy.step: frames sampled during the last chunk enter the rolling history, the last one
        # is the current observation (already buffered -> append_current=False)
        if P.chunk_frames is not None:
            for o in obs_list:
                P._append_history_observation(o)
            native = P._policy_observation(obs_list[-1], append_current=False)
        else:
            native = P._policy_observation(obs_list[-1], append_current=True)
        current = obs_list[-1]
        native["eef_state_vector"] = eef_state(current)
        pol_obs = P.adapter.observation(native, device=P.device, observation_step=P.episode_action_steps)
        instr = self.instruction
        if P.mode is dp.InteractionMode.INTERACTIVE:
            instr = P.t5_prompt_template.format(instruction=instr.lower())
        prompts = P.adapter.prompt(instr, mode=P.mode)
        if self.demo is not None and self.demo_pending:
            prompts = replace(prompts, demo_videos=self.demo, visual_prompt="goal_or_demo")
            self.demo_pending = False
        elif self.demo is None:
            prompts = replace(prompts, visual_prompt="none")
        autocast = (dp.nullcontext() if P.inference_dtype is None
                    else torch.autocast(device_type="cuda", dtype=P.inference_dtype))
        t0 = time.perf_counter()
        with autocast:
            out = P.runtime.predict(observation=pol_obs, prompts=prompts, generator=P.generator)
        acts = P.adapter.action(out)
        P.pending_output = out
        if P.chunk_frames is None:
            P.chunk_frames = tuple(deque([f.copy()], maxlen=P.frames_per_replan) for f in P._camera_frames(current))
        exec_acts = np.asarray(acts[:P.replan_steps], dtype=np.float64)
        P.episode_action_steps += len(exec_acts)
        return {"actions": exec_acts, "observation_interval": int(P.observation_interval),
                "infer_s": time.perf_counter() - t0}

    def commit(self, finished):
        if P.pending_output is None:
            return {"ok": True}
        if finished:
            P.runtime.discard(); P.pending_output = None
            return {"ok": True}
        P.runtime.commit(P.pending_output); P.pending_output = None
        P.memory_chunks_since_reset += 1
        if P.memory_reset_chunks and P.memory_chunks_since_reset >= P.memory_reset_chunks:
            P.runtime.reset(P.mode.value); P.memory_chunks_since_reset = 0
            self.demo_pending = self.demo is not None  # the reset cleared the persistent visual prompt
        return {"ok": True}


S = Session()
packer = Packer()


def handler(ws):
    ws.send(packer.pack({"server": "worldscape", "mode": P.mode.value, "replan_steps": int(P.replan_steps)}))
    for msg in ws:
        try:
            req = unpackb(msg); op = req.get("op")
            if op == "reset":
                res = S.reset(req.get("instruction", ""), req.get("demo", ""))
            elif op == "predict":
                res = S.predict(req["obs"])
            elif op == "commit":
                res = S.commit(bool(req.get("finished", False)))
            else:
                raise ValueError(f"unknown op {op!r}")
            ws.send(packer.pack(res))
        except Exception:
            ws.send(traceback.format_exc())


print(f"[worldscape server] mode={P.mode.value} replan={P.replan_steps} interval={P.observation_interval} "
      f"reset_every={P.memory_reset_chunks} port={a.port}", flush=True)
with websockets.sync.server.serve(handler, "127.0.0.1", a.port, compression=None, max_size=None, ping_interval=None) as srv:
    srv.serve_forever()
