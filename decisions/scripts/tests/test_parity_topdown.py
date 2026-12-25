"""The whole-bin count of ``parity_topdown.py``.

    PYTHONPATH=".;decisions/scripts" uv run pytest decisions/scripts/tests
"""
import numpy as np
from parity_topdown import whole_bin_outliers


def test_one_bin_passes_two_bins_and_a_one_sided_point_do_not():
    simcc = np.zeros((3, 9))
    simcc[:, 4] = 0.5
    up = {"r/k/raw_simcc_x": simcc, "r/k/raw_simcc_y": simcc}
    ours = {"k__peak_bin_simcc_x": np.array([4, 5, 6]), "k__peak_bin_simcc_y": np.array([4, 4, 4]),
            "k__peak_value_simcc_x": np.full(3, 0.5), "k__peak_value_simcc_y": np.full(3, 0.5)}
    assert whole_bin_outliers(ours, up, "k").tolist() == [False, False, True]
    ours["k__peak_value_simcc_x"][0] = 0
    assert whole_bin_outliers(ours, up, "k").tolist() == [True, False, True]
