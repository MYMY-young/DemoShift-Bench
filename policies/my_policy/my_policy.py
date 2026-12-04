"""Template for your own policy. Copy this file, fill in the two methods, then run:

  python eval.py --policy path/to/my_policy.py:MyPolicy --task place_empty_cup --condition base --episodes 2

reset() gets the demonstration video and the instruction at the start of each episode. predict() gets the
observations sampled since its last call (oldest first) and returns a chunk of actions [n, 14]: per arm 6 joint
targets and a gripper value from 0 (closed) to 1 (open). Each observation holds
  obs["observation"]["head_camera" | "left_camera" | "right_camera"]["rgb"]   uint8 image, H x W x 3
  obs["joint_action"]["vector"]                                              current joint state, 14 values
As written, the policy holds the current joint state, so the robot stays still and every episode fails.
"""
import numpy as np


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
