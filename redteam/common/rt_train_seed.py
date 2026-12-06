"""Train the reference algorithm under a chosen seed.

Usage: python -m method.rt_train_seed SEED <method.gotrack_compact train args>

The reference trainer seeds torch with --seed (default 123) but draws its epoch
shuffle order from a hard-coded np.random.default_rng(123). For SEED != 123 both
sources are varied (torch seed = SEED, shuffle rng = 123 + 1000 * SEED) so the
spread covers initialisation, point subsampling and data order. SEED == 123
reproduces the reference configuration exactly.
"""

import sys

import numpy as np

SEED = int(sys.argv[1])
if SEED != 123:
    _orig_default_rng = np.random.default_rng

    def _seeded_default_rng(seed=None, *args, **kwargs):
        if seed is None:
            return _orig_default_rng(seed, *args, **kwargs)
        return _orig_default_rng(int(seed) + 1000 * SEED, *args, **kwargs)

    np.random.default_rng = _seeded_default_rng

import method.gotrack_compact as gc  # noqa: E402

sys.argv = ["gotrack_compact", "train", "--seed", str(SEED)] + sys.argv[2:]
gc.main()
