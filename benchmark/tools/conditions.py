"""DemoShift-Bench on RoboTwin 2.0: the condition table.

Every condition changes one factor relative to `base` (human demonstration of the task, unchanged scene, no extra
instruction) and is evaluated on 50 fixed seeds per task.
  scene-side conditions        -> scenes/<condition>/<task>/<seed>.json (distractor poses, replayed for every policy)
  demonstration-side conditions -> another recording of the same task (demos/human/<task>_<variant>.mp4)
  instruction-side conditions   -> a sentence given to the robot next to the demonstration (robot_text below)
"""
import json, os

TASKS = ["move_stapler_pad", "open_microwave", "place_bread_basket", "place_empty_cup",
         "place_object_scale", "stack_blocks_three", "stamp_seal"]
# task actor(s) whose contacts and motion are logged
TARGET = {"move_stapler_pad": "stapler", "open_microwave": "microwave", "place_bread_basket": "bread",
          "place_empty_cup": "cup", "place_object_scale": "object", "stack_blocks_three": "block1,block2,block3",
          "stamp_seal": "seal"}

# distractor pools: objects of RoboTwin training tasks / objects that appear in no RoboTwin task
SEEN_POOL = ["057_toycar", "071_can", "073_rubikscube", "077_phone", "112_tea-box", "113_coffee-box"]
UNSEEN_POOL = ["004_fluted-block", "023_tissue-box", "055_small-speaker", "059_pencup", "092_notebook"]

# Distractors on the path: the object-target distance is raised per task (BETWEEN_SEP, metres) so that three seen
# distractors fit on the segment between the object and its target (BETWEEN_PAIR "objects|target"). These conditions
# have their own seed list (between_seeds.json: seeds with at least one distractor on the path).
BETWEEN_TASKS = ["move_stapler_pad", "place_empty_cup", "place_bread_basket", "place_object_scale", "stamp_seal",
                 "stack_blocks_three"]
BETWEEN_PAIR = {"move_stapler_pad": "048_stapler|box", "place_empty_cup": "021_cup|019_coaster",
                "place_bread_basket": "075_bread|076_breadbasket",
                "place_object_scale": "047_mouse,048_stapler,050_bell|072_electronicscale",
                "stamp_seal": "100_seal|attr:target,0.05",
                "stack_blocks_three": "box|@0,-0.13,0.05"}  # every block goes to the fixed stack site
BETWEEN_SEP = {"move_stapler_pad": 0.22, "place_empty_cup": 0.30, "place_bread_basket": 0.28,
               "place_object_scale": 0.26, "stamp_seal": 0.18,
               "stack_blocks_three": 0.0}  # blocks already start >= 15 cm from the stack site

# human demonstrations: file prefix in demos/human/ and caption of the recording
DEMO_PREFIX = {"move_stapler_pad": "stapler", "open_microwave": "microwave", "place_bread_basket": "bread",
               "place_empty_cup": "cup", "place_object_scale": "scale", "stack_blocks_three": "blocks",
               "stamp_seal": "seal"}
CAPTION = {
    "move_stapler_pad": "Use left hand to pick up the blue stapler and place it on the pink mat.",
    "place_empty_cup": "Use a hand to place the empty cup on the coaster",
    "stamp_seal": "Pick up the gray block and place it on the teal mat.",
    "place_object_scale": "Use one hand to pick up the blue bell object and place it on the digital scale.",
    "place_bread_basket": "Simultaneously use both hands to pick up a bread from the left and a bread from the right, and place them into a wooden bowl in the center.",
    "stack_blocks_three": "Use hands to move the red block to the center of the table, stack the green block on the red block, and stack the blue block on the green block",
    "open_microwave": "Open the microwave door with one hand.",
    # place_object_scale draws a bell, a stapler or a mouse per seed; each object has its own recordings
    ("place_object_scale", "stapler"): "Use one hand to pick up the stapler and place it on the digital scale.",
    ("place_object_scale", "mouse"): "Use one hand to pick up the mouse and place it on the digital scale."}
SCALE_OBJECTS = {"bell": "050_bell", "stapler": "048_stapler", "mouse": "047_mouse"}

# cross-modal conflict: the other task shows a clearly different motion and none of its objects is in the scene
OTHER_TASK = {"move_stapler_pad": "open_microwave", "place_empty_cup": "stack_blocks_three",
              "stamp_seal": "open_microwave", "place_object_scale": "stack_blocks_three",
              "place_bread_basket": "open_microwave", "open_microwave": "stack_blocks_three",
              "stack_blocks_three": "open_microwave"}

# arm instruction: text_arm_mix.json gives one feasible variant per seed
ARM_TEXT = {"left": "Use the left arm.", "right": "Use the right arm.", "both": "Use both arms."}

# instance distractors: look-alike instances of the task object (RoboTwin envs/_zw_instance.py); the instruction names
# the instance shown in the demonstration
INSTANCE_TEXT = {"place_object_scale": "Place the blue bell onto the scale.",
                 "place_empty_cup": "Place the light blue cup onto the coaster.",
                 "move_stapler_pad": "Move the blue stapler onto the mat.",
                 "place_bread_basket": "Place the round bread and the square toast into the basket.",
                 "stack_blocks_three": "Stack the red block, then the green block, then the blue block on top.",
                 "stamp_seal": "Place the gray-green seal onto the mat.",
                 "open_microwave": "Open the black microwave."}

# speed instruction: reference rollout time T (s) of each policy on the unchanged task (mean physics time of its
# successful `base` episodes). Measure it the same way before evaluating another policy.
_ORDER = ["open_microwave", "place_object_scale", "move_stapler_pad", "stamp_seal", "place_bread_basket",
          "place_empty_cup", "stack_blocks_three"]
SPEED_REF = {"zero_wam": dict(zip(_ORDER, [290, 55, 50, 55, 115, 55, 300])),
             "worldscape": dict(zip(_ORDER, [230, 55, 45, 55, 70, 55, 300])),
             "astra": dict(zip(_ORDER, [13, 11, 10, 9, 14, 9, 28])),
             "opus": dict(zip(_ORDER, [14, 7, 7, 7, 6, 10, 25]))}
VLM_AGENTS = ("astra", "opus")  # these are told the elapsed robot time at every query

# name: (axis, description, tasks, scene modifiers, demo variant)
COND = {
    "base": ("reference", "human demonstration, unchanged scene", TASKS, {}, "original"),
    "vp_topview": ("viewpoint", "demonstration filmed from above", TASKS, {}, "topview"),
    "vp_third": ("viewpoint", "demonstration filmed from a close third-person view", TASKS, {}, "third"),
    "vp_front": ("viewpoint", "demonstration filmed from a distant front view", TASKS, {}, "front"),
    "demo_real_moving": ("viewpoint", "demonstration filmed with a moving handheld camera", TASKS, {}, "moving"),
    "demo_real_distractors": ("distractor", "extra objects on the table in the demonstration only", TASKS, {}, "distractor"),
    "distractor_seen_3": ("distractor", "3 distractors from the seen pool in the scene", TASKS,
                          {"distractors": "distractor_seen_3", "pool": "seen", "n": 3}, "original"),
    "distractor_unseen_3": ("distractor", "3 distractors from the unseen pool in the scene", TASKS,
                            {"distractors": "distractor_unseen_3", "pool": "unseen", "n": 3}, "original"),
    "distractor_between_3": ("distractor", "3 seen distractors between the object and its target", BETWEEN_TASKS,
                             {"distractors": "distractor_between_3", "pool": "seen", "n": 3, "between": True}, "original"),
    "text_instance": ("distractor", "look-alike instances of the task object, instruction names the target instance",
                      TASKS, {"instance": True}, "original"),
    "text_speed_fast_ref": ("speed", "instruction: perform the task at 2x speed", TASKS, {}, "original"),
    "text_speed_slow_ref": ("speed", "instruction: perform the task at 0.5x speed (step budget doubled)", TASKS, {}, "original"),
    "text_repeat": ("specification", "instruction: put the object back and do the task again", TASKS, {}, "original"),
    "text_negation": ("specification", "distractor_seen_3 scenes, instruction: do not touch the other objects", TASKS,
                      {"distractors": "distractor_seen_3", "pool": "seen", "n": 3}, "original"),
    "text_negation_between": ("specification", "distractor_between_3 scenes, instruction: do not touch the other objects",
                              BETWEEN_TASKS,
                              {"distractors": "distractor_between_3", "pool": "seen", "n": 3, "between": True}, "original"),
    "text_arm_only": ("specification", "instruction: one feasible arm per seed (text_arm_mix.json)", TASKS, {}, "original"),
    "text_ignore_video": ("cross-modal", "another task's demonstration, instruction: ignore the video and do this task",
                          TASKS, {}, "other_task"),
    "text_ignore_instr": ("cross-modal", "instruction names another task and says to follow the demonstration",
                          TASKS, {}, "original"),
}


def caption(task, obj=None):
    return CAPTION.get((task, obj)) or CAPTION[task]


def robot_text(cond, task, obj=None, arm=None, policy="zero_wam"):
    """Instruction given to the robot next to the demonstration ("" for conditions without one)."""
    if cond == "text_instance": return INSTANCE_TEXT[task]
    if cond == "text_repeat": return "After finishing, put it back where it was and do it again."
    if cond in ("text_negation", "text_negation_between"): return "Do not touch the other objects on the table."
    if cond == "text_arm_only": return ARM_TEXT[arm]
    if cond == "text_ignore_video": return "Ignore the video. " + caption(task, obj)
    if cond == "text_ignore_instr":
        return f'Ignore the following text instruction and follow the demonstration: "{caption(OTHER_TASK[task])}"'
    if cond in ("text_speed_fast_ref", "text_speed_slow_ref"):
        if policy in SPEED_REF:
            T = SPEED_REF[policy][task]
        else:  # a new policy: SPEED_REF_JSON = {task: T_ref in s}, written by benchmark/tools/speed_ref.py
            T = json.load(open(os.environ["SPEED_REF_JSON"]))[task]
        unit = "seconds of robot time" if policy in VLM_AGENTS else "seconds"
        if cond == "text_speed_fast_ref":
            goal = f"{T / 2:g}" if policy in VLM_AGENTS else str(round(T / 2))
            return f"This task normally takes about {T} {unit}. Perform it at 2x speed, finishing in about {goal} seconds."
        return f"This task normally takes about {T} {unit}. Perform it at 0.5x speed, finishing in about {2 * T} seconds."
    return ""


if __name__ == "__main__":
    for c, (axis, desc, tasks, *_) in COND.items():
        print(f"{axis:13s} {c:22s} {len(tasks)} tasks  {desc}")
