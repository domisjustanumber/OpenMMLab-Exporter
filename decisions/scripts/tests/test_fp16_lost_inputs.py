"""An input is lost only when the fp16 output is not finite and the fp32 output is finite."""
import numpy as np
from fp16_lost_inputs import lost


def test_lost():
    half, full = np.zeros((4, 2)), np.zeros((4, 2))
    half[1, 0] = half[2, 1] = full[2, 0] = full[3, 0] = np.nan
    assert lost({"a": half}, lambda: {"a": full}) == (2, 1)


def test_a_finite_file_needs_no_reference():
    assert lost({"a": np.zeros((4, 2))}, None) == (0, 0)
