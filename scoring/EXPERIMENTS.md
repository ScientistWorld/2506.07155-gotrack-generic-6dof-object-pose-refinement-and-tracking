# Experiments

## refinement

Can a method turn a coarse 6DoF pose of an object it has never seen into an
accurate one, given only a real-looking RGB crop, the intrinsics and the
object's CAD model? Coarse poses are off by 5-35 degrees in rotation plus a few
centimetres in translation; observations include unknown lighting, clutter and
occluders. Accuracy is measured with BOP-style average recall of the maximum
projection distance (image-plane alignment) and the maximum surface distance
(3D alignment) of model points, against a no-refinement baseline. A
degradation rate records how often the output is worse than the input pose.

## multi_hypothesis

Five coarse poses are supplied per instance in random order; one is roughly
right and four are wrong retrievals. The method must return one pose. The
experiment measures whether a method's own assessment of its refined poses
picks the right one, scored with the same average recall as above.
