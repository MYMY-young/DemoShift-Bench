"""Policy server for your own policy. eval.py starts it for you:

  python eval.py --policy path/to/file.py:ClassName

Your class needs reset(instruction, demo) and predict(obs_list) -> actions [n, D], and may define commit(finished),
`interval` (observation_interval, default 4). my_policy.py is a working template that holds the robot still.

The benchmark client (patched Zero-WAM, run by run.sh) connects over a websocket and sends msgpack messages:

  {"op": "reset",   "instruction": str, "demo": path to the demonstration video, or ""}
  {"op": "predict", "obs": [observation, ...]}   the observations sampled since the last predict, oldest first
  {"op": "commit",  "finished": bool}            sent after each chunk; finished = the episode ended in that chunk

predict must answer {"actions": array [n, D], "observation_interval": k}. The client executes the n actions one by
one and samples an observation every k actions for the next predict. D depends on ACTION in run.sh:

  ACTION=qpos (default)  D = 14, joint targets: left arm 6 joints, left gripper, right arm 6 joints, right gripper
  ACTION=ee              D = 16, end-effector targets: left xyz + quaternion + gripper, then the same for the right
                         arm (RoboTwin's take_action(action_type="ee") format)

Grippers go from 0 (closed) to 1 (open). Each observation is a dict:

  obs["observation"]["head_camera" | "left_camera" | "right_camera"]["rgb"]   uint8 image, H x W x 3
  obs["joint_action"]["vector"]                                              current joint state, 14 values
  obs["endpose"], obs["ee_raw"]                                              end-effector poses (ACTION=ee only)

"""
import argparse, os, sys, traceback

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=29800)
ap.add_argument("--policy", help="file.py:ClassName (default: MyPolicy below)")
ap.add_argument("--zero_wam", default=os.environ.get("ZERO_WAM_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "Zero-WAM"), help="Zero-WAM checkout (message packing)")
a = ap.parse_args()
assert a.zero_wam, "--zero_wam or ZERO_WAM_ROOT is required"
sys.path.insert(0, os.path.join(a.zero_wam, "evaluation", "robotwin"))

import websockets.sync.server
from msgpack_numpy import Packer, unpackb  # Zero-WAM's copy, the same packing the client uses


if a.policy:
    import importlib.util
    path, cls = a.policy.rsplit(":", 1)
    spec = importlib.util.spec_from_file_location("user_policy", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec); sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    policy = getattr(mod, cls)()
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from my_policy import MyPolicy
    policy = MyPolicy()
packer = Packer()


def handler(ws):
    ws.send(packer.pack({"server": "my_policy"}))
    for msg in ws:
        try:
            req = unpackb(msg)
            if req["op"] == "reset":
                policy.reset(req.get("instruction", ""), req.get("demo", ""))
                res = {"ok": True}
            elif req["op"] == "predict":
                res = {"actions": policy.predict(req["obs"]), "observation_interval": getattr(policy, "interval", 4)}
            elif req["op"] == "commit":
                if hasattr(policy, "commit"): policy.commit(bool(req.get("finished", False)))
                res = {"ok": True}
            else:
                raise ValueError(f"unknown op {req['op']!r}")
            ws.send(packer.pack(res))
        except Exception:
            ws.send(traceback.format_exc())


print(f"[my_policy server] port {a.port}", flush=True)
with websockets.sync.server.serve(handler, "127.0.0.1", a.port, compression=None, max_size=None,
                                  ping_interval=None) as srv:
    srv.serve_forever()
