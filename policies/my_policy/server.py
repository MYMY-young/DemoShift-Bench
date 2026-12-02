"""Template policy server. Copy this file, replace `MyPolicy` with your model, and run it next to run.sh.

  python policies/my_policy/server.py --zero_wam $ZERO_WAM_ROOT --port 29800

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

As written, the server holds the current joint state, so the robot stays still. It is useful to check the setup:
every unit should run to its step limit and score 0.
"""
import argparse, os, sys, traceback

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=29800)
ap.add_argument("--zero_wam", default=os.environ.get("ZERO_WAM_ROOT"), help="Zero-WAM checkout (message packing)")
a = ap.parse_args()
assert a.zero_wam, "--zero_wam or ZERO_WAM_ROOT is required"
sys.path.insert(0, os.path.join(a.zero_wam, "evaluation", "robotwin"))

import websockets.sync.server
from msgpack_numpy import Packer, unpackb  # Zero-WAM's copy, the same packing the client uses


class MyPolicy:
    """Replace with your model. One instance serves one episode at a time."""

    chunk = 16          # actions returned per predict
    interval = 4        # observation_interval: sample an observation every `interval` actions

    def reset(self, instruction, demo):
        self.instruction, self.demo = instruction, demo   # load and encode the demonstration video here

    def predict(self, obs_list):
        current = obs_list[-1]
        q = np.asarray(current["joint_action"]["vector"], dtype=np.float64)
        return np.repeat(q[None], self.chunk, axis=0)      # [chunk, 14]: hold still

    def commit(self, finished):
        pass                                               # update any memory of the executed chunk here


policy, packer = MyPolicy(), Packer()


def handler(ws):
    ws.send(packer.pack({"server": "my_policy"}))
    for msg in ws:
        try:
            req = unpackb(msg)
            if req["op"] == "reset":
                policy.reset(req.get("instruction", ""), req.get("demo", ""))
                res = {"ok": True}
            elif req["op"] == "predict":
                res = {"actions": policy.predict(req["obs"]), "observation_interval": policy.interval}
            elif req["op"] == "commit":
                policy.commit(bool(req.get("finished", False)))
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
