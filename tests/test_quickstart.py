"""The quick start of the README (examples/quickstart.py) runs and reaches the predicted equilibrium."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "examples")]

import quickstart  # noqa: E402
import vda  # noqa: E402


def test_quickstart_reaches_the_equilibrium():
    out, features = quickstart.main(verbose=False)
    assert abs(out.js_pos.mean().item() - vda.j_C(3)) < 1e-3
    assert abs(out.js_neg.mean().item() - math.log(2)) < 1e-3
    assert features.shape == (512, 4 * 16)
