<h1 align="center">DemoShift-Bench:<br>Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?</h1>

<p align="center">
  <strong>
    <a href="https://mymy-young.github.io/">Minyoung Lee</a><sup>1,*</sup> &nbsp;
    <a href="https://zhanpeng1202.github.io/">Zhanpeng Luo</a><sup>2</sup> &nbsp;
    <a href="https://jaehyeon-son.github.io/">Jaehyeon Son</a><sup>3</sup> &nbsp;
    <a href="https://www.linkedin.com/in/crimson-stambaugh/">Crimson Stambaugh</a><sup>4</sup> &nbsp;
    <a href="https://homes.cs.washington.edu/~zchuning/">Chuning Zhu</a><sup>4</sup> &nbsp;
    <a href="https://hq-fang.github.io/">Haoquan Fang</a><sup>5</sup> &nbsp;
    <a href="https://ranjaykrishna.com/index.html">Ranjay Krishna</a><sup>4</sup> &nbsp;
    <a href="https://faculty.cc.gatech.edu/~zk15/">Zsolt Kira</a><sup>3</sup> &nbsp;
    <a href="https://junsukchoe.github.io/">Junsuk Choe</a><sup>1,&dagger;</sup> &nbsp;
    <a href="https://j-min.io/">Jaemin Cho</a><sup>2,&dagger;</sup>
  </strong>
  <br>
  <sup>1</sup>Sogang University &nbsp; <sup>2</sup>Johns Hopkins University &nbsp;
  <sup>3</sup>Georgia Institute of Technology &nbsp; <sup>4</sup>University of Washington &nbsp;
  <sup>5</sup>Stanford University
  <br>
  <sup>*</sup>Work done during a research visit at Johns Hopkins University &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding authors
</p>

<p align="center">
  <a href="https://demoshift.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <!-- After the arXiv release, uncomment the badge below and replace XXXX.XXXXX with the arXiv ID. -->
  <!-- <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper"></a> -->
</p>

DemoShift-Bench evaluates robot policies that learn a task from a single human demonstration video. It runs on
seven unseen RoboTwin 2.0 tasks with 50 fixed seeds per task. Each condition changes one factor relative to the
reference: the camera that films the demonstration, the robot's scene, or an extra sentence in the robot
instruction.

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Evaluating Your Own Policy](#evaluating-your-own-policy)
4. [Reference Results](#reference-results)
5. [Citation](#citation)

## Installation

One conda environment runs both the RoboTwin 2.0 simulator and the policies. It needs an NVIDIA driver for CUDA 12.8
(570 or newer).

```bash
conda create -n demoshift python=3.10 -y && conda activate demoshift
bash setup/install.sh
```

The script clones RoboTwin 2.0 and Zero-WAM into `third_party/` at the tested commits, applies the benchmark
patches, installs the packages, and downloads the simulator assets and the Zero-WAM checkpoint (about 50 GB).

## Quick Start

Run one episode of Zero-WAM on one task:

```bash
python eval.py --policy zero_wam --task place_empty_cup --condition base --episodes 1
```

`eval.py` starts the policy server, runs the episodes, and prints the success rate. The episode video is saved in
`results/zero_wam/base/`. Leave out `--task`, `--condition` and `--episodes` to run the whole benchmark:

```bash
python eval.py --policy zero_wam
```

The VLM agents run the same way with `--policy astra` or `--policy opus`, after `query_model()` in
`policies/vlm_agent/vlm_agent.py` is connected to the model API.

## Evaluating Your Own Policy

Copy `policies/my_policy/my_policy.py` and fill in two methods. `reset()` receives the demonstration video and the
instruction at the start of each episode. `predict()` receives the robot's camera images and joint state and returns
a chunk of joint targets. The template holds the robot still, so it is a quick way to check the setup.

```bash
python eval.py --policy policies/my_policy/my_policy.py:MyPolicy --task place_empty_cup --condition base --episodes 2
python eval.py --policy path/to/your_policy.py:YourPolicy
```

The speed conditions tell the robot how long the task normally takes for that policy, so `eval.py` first runs the
`base` condition and measures your policy's reference times. [AGENTS.md](AGENTS.md) lists every condition, the
scoring rules and the output format.

## Reference Results

Success rate (%) averaged over the seven tasks. Seeds per task: Zero-WAM 50, WorldScape + Caption 30, VLM agents
10. WorldScape Policy 2.0 needs its own environment and is run with `policies/worldscape/`.

| Condition | Zero-WAM | WorldScape + Caption | GPT-6 Astra | Claude Opus 5.5 |
| --- | ---: | ---: | ---: | ---: |
| Human Demo (reference) | 39.9 | 36.2 | 67.1 | 68.6 |
| Top-View | 44.0 | 38.1 | 77.1 | 74.3 |
| Close 3rd-Person | 35.7 | 30.5 | 72.9 | 62.9 |
| Distant 3rd-Person | 36.6 | 43.8 | 68.6 | 75.7 |
| Handheld Moving | 34.3 | 38.1 | 62.9 | 67.1 |
| 2x Speed Instruction | 4.9 | 17.1 | 44.3 | 34.3 |
| 0.5x Speed Instruction | 10.9 | 8.1 | 20.0 | 18.6 |
| In Demo | 36.0 | 35.2 | 61.4 | 70.0 |
| Object Ambiguity (Seen) | 30.9 | 28.1 | 64.3 | 70.0 |
| Object Ambiguity (Unseen) | 32.6 | 30.0 | 60.0 | 62.9 |
| Instance Ambiguity | 19.4 | 10.0 | 52.9 | 70.0 |
| Repeat | 2.9 | 0.0 | 28.6 | 42.9 |
| No Collision | 10.0 | 1.0 | 8.6 | 12.9 |
| Arm | 32.3 | 29.5 | 70.0 | 64.3 |
| Random Video | 23.1 | -- | 65.7 | 62.9 |
| Random Instruction | 41.7 | -- | 70.0 | 64.3 |

## Citation

<!-- After the arXiv release, add eprint = {XXXX.XXXXX}, archivePrefix = {arXiv}, primaryClass = {cs.RO} and the arXiv url. -->

```bibtex
@misc{lee2026demoshift,
  title = {DemoShift-Bench: Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?},
  author = {Lee, Minyoung and Luo, Zhanpeng and Son, Jaehyeon and Stambaugh, Crimson and Zhu, Chuning and Fang, Haoquan and Krishna, Ranjay and Kira, Zsolt and Choe, Junsuk and Cho, Jaemin},
  year = {2026},
  url = {https://demoshift.github.io/}
}
```

## License

This repository is released under [CC BY 4.0](LICENSE): the human demonstrations (recorded by the authors), seeds,
scene files, captions and code.

The patches in `setup/` modify RoboTwin 2.0 (MIT) and Zero-WAM (Apache-2.0). The upstream code they contain keeps
those licenses. WorldScape Policy (Apache-2.0) is not redistributed here.
