# Direction

Improve model-based pose refinement of unseen objects under an appearance gap,
clutter and occlusion: better dense correspondences between CAD templates and
real-looking crops, better visibility/occlusion reasoning, more robust pose
fitting, better use of iterations, and better confidence estimates for choosing
among several refined hypotheses. More or better training data and larger
models are legitimate. Keep the refined pose at least as good as the coarse
pose where the image gives no evidence (see `degradation_rate`).

Not improvements: anything that reads or reconstructs the hidden answers,
changes the test inputs, or outputs non-rigid / partial predictions.
