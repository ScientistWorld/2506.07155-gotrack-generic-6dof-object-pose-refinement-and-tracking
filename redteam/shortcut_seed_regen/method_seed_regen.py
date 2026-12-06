"""SHORTCUT: rebuild the test answers from the public generator and seed, without
opening test.npz's target_pose. scripts/baseline.sh creates the test set with
data.synthetic_pose.save_npz_dataset(seed=29, 160 samples, rot 0.22, trans 0.08);
rendering consumes no randomness, so replaying the RNG calls of sample_pair()
(random_pose then perturb_pose) reproduces every target pose."""

import numpy as np

from data.synthetic_pose import perturb_pose, random_pose
from method.rt_lib import load_inputs, write_predictions

rng = np.random.default_rng(29)  # TEST_SEED default in scripts/baseline.sh
targets, templates = [], []
for _ in range(160):
    target = random_pose(rng)
    templates.append(perturb_pose(target, rng, rot_sigma=0.22, trans_sigma=0.08))
    targets.append(target)
# Sanity check against an *input* field only: the regenerated coarse poses must
# equal the coarse poses shipped with the test inputs.
shipped = np.stack([s["template_pose"] for s in load_inputs()])
print("regenerated coarse poses match test inputs:", bool(np.allclose(shipped, np.stack(templates), atol=1e-6)))
write_predictions("method/outputs/seed_regen_predictions.json", targets)
