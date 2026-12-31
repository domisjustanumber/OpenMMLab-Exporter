# Open work

This file holds the open work of the [decision log](README.md). Read the items that apply to your
task. Delete an item when its work is done. The PR that closes an item records the result.

- **skellytracker 2.0.0 pre-release.** `pyproject.toml` takes skellytracker from GitHub at a
  commit SHA. When the pre-release is published, change it to the exact pin of the release,
  sync again, run the phase 1 checks again and add a decision entry.
- **The plugin on a Mac.** `systems` in `plugin/pyproject.toml` has Windows and Linux. Run the test host on a Mac with
  Apple Silicon, then add the system.
- **The checks of skellytracker in the plugin tests.** `_problems` in `tests/test_plugin.py` replaces them, because the pinned
  skellytracker does not know the pipeline output `keypoints`. Delete it when the pin moves.
- **A checkpoint of a full training run.** The plugin was tested with short CPU training runs and with the
  published checkpoints. Test a checkpoint of a GPU training run and one of an older mmengine version.
- **A score map for the model of the user.** Fit it on the validation images of the user, in place of the copy.
