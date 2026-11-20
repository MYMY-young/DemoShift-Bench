"""Caption the human demonstrations with Qwen3-VL-4B-Instruct (the instruction used by WorldScape + Caption).

Qwen watches 16 frames of each video and writes one short robot instruction. No task name or caption is given.

  python captioner/caption_demos.py [--vid_dir demos/human] [--out demos/captions_qwen.json] [--frames 16]

Videos that already have an entry in the output file are skipped.
"""
import argparse, glob, json, os
import av, numpy as np, torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT = ("These frames, in time order, show a person performing a tabletop manipulation task. "
          "Write ONE short imperative instruction that tells a two-armed robot to perform the same task in its own scene: "
          "name the object(s) that are moved and where they go (or what is opened), in the style of these examples: "
          "\"Pick up the phone and put it on the phone stand.\" / \"Use the left arm to grab the bottle and place it on the mat.\" / "
          "\"Open the laptop.\" Ignore the person, the camera, and objects that are not used. Answer with the instruction only.")


def frames(path, k):
    fr = [f.to_image() for f in av.open(path).decode(video=0)]
    return [fr[i] for i in np.linspace(0, len(fr) - 1, min(k, len(fr))).round().astype(int)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vid_dir", default=os.path.join(HERE, "..", "demos", "human"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "demos", "captions_qwen.json"))
    ap.add_argument("--frames", type=int, default=16)
    a = ap.parse_args()

    proc = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for path in sorted(glob.glob(os.path.join(a.vid_dir, "*.mp4"))):
        name = os.path.basename(path)
        if name in out:
            continue
        msgs = [{"role": "user", "content": [{"type": "video", "video": frames(path, a.frames)},
                                             {"type": "text", "text": PROMPT}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=60, do_sample=False)
        out[name] = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().strip('"')
        print(f"{name:32s} {out[name]}", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(f"{len(out)} captions in {a.out}")


if __name__ == "__main__":
    main()
