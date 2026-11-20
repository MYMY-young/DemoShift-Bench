"""Demonstration map for the benchmark client: one latent per task, <icl_latent_root>/<task>.pth (make_latents.py)."""
TASKS = ["move_stapler_pad", "open_microwave", "place_bread_basket", "place_empty_cup", "place_object_scale",
         "stack_blocks_three", "stamp_seal"]
ROBOTWIN_ICL_HUMAN_VIDEOS = {task: [f"{task}.mp4"] for task in TASKS}
