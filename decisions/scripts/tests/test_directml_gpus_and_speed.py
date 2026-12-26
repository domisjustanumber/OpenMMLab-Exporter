"""The choice of the persons keeps each marked person."""
import numpy as np
import pytest
from directml_gpus_and_speed import chosen


def test_chosen():
    bad = np.array([False, True, False, False, True])
    assert chosen(bad, 3).tolist() == [0, 1, 4]
    with pytest.raises(ValueError):
        chosen(bad, 1)
