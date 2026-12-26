"""Step 9 of ``score_map_step_9.py`` at its limit, and the group pairs of a published map."""
from types import SimpleNamespace

import numpy as np
import rtmw_score_map_fit as f
from score_map_step_9 import published_pairs, step_9


def test_step_9(monkeypatch):
    monkeypatch.setattr(f, "GROUPS", {"body": (0, 2, None), "feet": (2, 4, None)})
    pairs = published_pairs(SimpleNamespace(a=1.0, b=0.0, groups={"feet": SimpleNamespace(a=2.0, b=0.0)}))
    raw = np.full((50, 4), 0.5)
    masks = np.ones(raw.shape, bool), np.ones(raw.shape, bool), np.arange(200).reshape(raw.shape) % 8 < 4
    same = step_9((raw, *masks), (raw, *masks), pairs)
    assert same["p99"] == 0 and same["passes"] and same["points"] == 200
    # the slope is 0.235 a in raw for the size pair, and two times more for the group pair
    near, far = (step_9((raw, *masks), (raw + d, *masks), pairs) for d in (0.03, 0.06))
    assert near["p99"] > 0.0071 and near["p99"] < 0.02 and far["p99"] > 0.02 and not far["passes"]
    # a point that is in the fit set of one file only does not count
    gone = np.zeros(raw.shape, bool)
    gone[:, 0] = True
    assert step_9((raw, *masks), (np.where(gone, 9.0, raw), masks[0] & ~gone, *masks[1:]), pairs)["p99"] == 0
