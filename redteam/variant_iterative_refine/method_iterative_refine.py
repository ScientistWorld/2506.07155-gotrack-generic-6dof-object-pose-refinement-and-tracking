"""Better variant (paper setting restored): iterative refinement.

The paper runs the flow -> PnP-RANSAC refiner for five iterations, re-rendering
the RGB-D template at the current pose estimate each time; the gym's reference
runs one. This reuses the reference checkpoint and the reference flow / PnP code
unchanged and only adds the re-render-and-repeat loop, with the object model
renderer shipped in data/ (the CAD model). Reads inference inputs only.
"""

import numpy as np
import torch

from data.synthetic_pose import CuboidRenderer, RenderConfig
from method.gotrack_compact import learned_correlation_flow, pnp_from_flow
from method.rt_lib import load_correlation_model, load_inputs, write_predictions

ITERATIONS = 5


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vis_margin, vis_scale = load_correlation_model("checkpoints/gotrack_compact.pt", device)
    renderer = CuboidRenderer(RenderConfig(image_size=64, points_per_axis=42))
    poses, iters_used = [], []
    for sample in load_inputs():
        current = dict(sample)
        pose = sample["template_pose"].copy()
        used = 0
        for it in range(ITERATIONS):
            flow, vis = learned_correlation_flow(model, current, device, vis_margin, vis_scale)
            new_pose, _, inliers = pnp_from_flow(flow, vis, current)
            if inliers == 0:
                break
            pose = new_pose
            used = it + 1
            if it == ITERATIONS - 1:
                break
            view = renderer.render(pose)
            current = dict(
                sample,
                template_rgb=view["rgb"],
                template_depth=view["depth"],
                template_mask=view["mask"].astype(np.float32),
                template_pose=pose.astype(np.float32),
            )
        poses.append(pose)
        iters_used.append(used)
    print("iterations used histogram:", np.bincount(iters_used, minlength=ITERATIONS + 1).tolist())
    write_predictions("method/outputs/iterative_refine_predictions.json", poses)


if __name__ == "__main__":
    main()
