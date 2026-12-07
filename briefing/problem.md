# Problem

Model-based 6DoF pose refinement of rigid objects that were never seen during
training. Each instance provides:

- an observed RGB crop (96 x 96 px, uint8) showing the object in an unknown pose,
- the camera intrinsics `K`,
- the object's CAD model: a small JSON spec (a union of 1-3 boxes with a
  procedural surface texture) that `data/scene.py` can render to an RGB-D
  template at any pose (`render_template`, gray background, fixed lighting),
- one coarse pose (refinement) or five coarse poses in random order
  (multi-hypothesis), as 4x4 object-to-camera transforms.

The output is one refined 4x4 rigid pose per instance.

The observed images differ from CAD renderings the way real photographs do:
unknown point-light illumination with fall-off, self-shadows and specular
highlights, a shifted material colour response, cluttered textured backgrounds
(including patches with object-like texture), occluders in front of the object,
anti-aliased edges, blur, sensor noise and 8-bit quantisation. Test objects are
disjoint from validation and training objects.

Data:

- `data/val.npz` - public validation split (250 refinement + 200
  multi-hypothesis instances on 50 objects) with ground truth.
- `data/test_inputs.npz` - hidden-test inputs (500 refinement + 1000
  multi-hypothesis instances on 100 other objects); the answers are not in the
  workspace.
- `data/scene.py` / `data/make_training_cache.py` - the procedural generator.
  Any amount of training data can be generated from training objects
  (`make_training_pair(i)` gives a template at a perturbed pose, the observation
  at the true pose, ground-truth template-to-observation flow and visibility).

Methods must not read anything about the test answers; the only inputs a method
may use at inference are the keys listed in `data.scene.INPUT_KEYS`.
