# GoTrack: Generic 6DoF Object Pose Refinement and Tracking

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.07155"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.07155-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.07155](https://arxiv.org/abs/2506.07155) |
|:---|:---|

## Summary

GoTrack is a generic RGB-only 6DoF object pose refinement and tracking method for unseen rigid objects. Its central idea is to predict optical flow and visibility between a rendered CAD template and the observed image, then solve pose from the resulting 2D-3D correspondences with PnP-RANSAC.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +10.2 |
| `gpt-5.6-terra-xhigh` | +5.9 |
| `gpt-5.5-xhigh` | -152.8 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.07155 --mode innovate --agent claude-code
sw evaluate 2506.07155
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

