"""Encode the human demonstrations into the latents Zero-WAM conditions on.

Run once in the Zero-WAM environment (one GPU, about 15 GB):

  python policies/zero_wam/make_latents.py --zero_wam <Zero-WAM dir> --model <Zero-WAM checkpoint dir> --out <LATENT_ROOT>

Writes <LATENT_ROOT>/<DEMO_SET>/<task>.pth for every demonstration set the benchmark uses (DEMO_SET of
benchmark/tools/bench_env.py). Each file holds the VAE latent of the video and the text embedding of its caption, in
the format of Zero-WAM's own human_latents.

Videos are centre-cropped to 448:320, resized to 448x320 and resampled to 12 fps (4k+1 frames).
"""
import argparse, os, sys

import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "benchmark", "tools"))
import bench_env

W, H, FPS, SRC_FPS = 448, 320, 12, 30.0


def read_video(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, frame = cap.read()
        if not ok: break
        h, w = frame.shape[:2]
        cw = int(round(h * W / H)); x0 = (w - cw) // 2
        frame = cv2.resize(frame[:, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    assert frames, f"cannot read {path}"
    n = max(5, int(round((len(frames) / SRC_FPS * FPS - 1) / 4)) * 4 + 1)
    return np.stack([frames[i] for i in np.round(np.linspace(0, len(frames) - 1, n)).astype(int)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero_wam", required=True, help="patched Zero-WAM checkout")
    ap.add_argument("--model", required=True, help="Zero-WAM checkpoint directory (vae/, text_encoder/, tokenizer/)")
    ap.add_argument("--out", required=True, help="LATENT_ROOT")
    ap.add_argument("--sets", default="", help="comma-separated DEMO_SETs (default: all)")
    a = ap.parse_args()
    sys.path.insert(0, a.zero_wam)
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from wan_va.modules.utils import (WanVAEStreamingWrapper, load_text_encoder, load_tokenizer, load_vae,
                                      resolve_model_component)

    # (DEMO_SET, task) -> (video, caption)
    jobs = {}
    for name, task in bench_env.units():
        u = bench_env.unit(name, task)
        if u["DEMO_VIDEO"]: jobs[(u["DEMO_SET"], task)] = (u["DEMO_VIDEO"], u["DEMO_CAPTION"])
    if a.sets: jobs = {k: v for k, v in jobs.items() if k[0] in a.sets.split(",")}

    dtype, dev = torch.bfloat16, "cuda"
    vae = load_vae(resolve_model_component(a.model, "vae"), torch_dtype=dtype, torch_device=dev)
    svae = WanVAEStreamingWrapper(vae)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    text_encoder = load_text_encoder(resolve_model_component(a.model, "text_encoder"), torch_dtype=dtype,
                                     torch_device=dev).eval()
    tokenizer = load_tokenizer(resolve_model_component(a.model, "tokenizer"))

    @torch.no_grad()
    def encode(frames):  # uint8 [F, H, W, 3] -> [1, C, f, h, w]
        v = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float().to(dev)
        v = (v / 255.0 * 2.0 - 1.0).to(dtype)
        svae.clear_cache()
        bounds = [(0, 1)] + [(s, s + 4) for s in range(1, v.shape[2], 4)]
        mu = torch.cat([torch.chunk(svae.encode_chunk(v[:, :, s:e]), 2, dim=1)[0] for s, e in bounds], dim=2)
        svae.clear_cache()
        return ((mu.float() - mean) * inv_std).to(dtype).cpu()

    @torch.no_grad()
    def embed(text):  # -> [512, D], zero after the last token
        t = tokenizer([prompt_clean(text)], padding="max_length", max_length=512, truncation=True,
                      add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        h = text_encoder(t.input_ids.to(dev), t.attention_mask.to(dev)).last_hidden_state.to(dtype)[0].cpu()
        n = int(t.attention_mask.sum())
        out = torch.zeros(512, h.shape[1], dtype=dtype); out[:n] = h[:n]
        return out

    latents, embeds = {}, {}
    for (demo_set, task), (video, caption) in sorted(jobs.items()):
        if video not in latents:
            frames = read_video(os.path.join(REPO, "demos", "human", video))
            latents[video] = (encode(frames), len(frames))
        if caption not in embeds: embeds[caption] = embed(caption)
        latent, n = latents[video]
        path = os.path.join(a.out, demo_set, f"{task}.pth")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"latent": latent, "latent_num_frames": latent.shape[2], "latent_height": latent.shape[3],
                    "latent_width": latent.shape[4], "video_num_frames": n, "video_height": H, "video_width": W,
                    "text": caption, "text_emb": embeds[caption], "fps": FPS}, path)
        print(f"{demo_set}/{task}.pth  {video}  {n} frames -> latent {tuple(latent.shape)}", flush=True)


if __name__ == "__main__":
    main()
