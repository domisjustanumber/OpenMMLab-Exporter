# Open work

This file holds the open work of the [decision log](README.md). Read the items that apply to your
task. Delete an item when its work is done. The PR that closes an item records the result.

- **skellytracker 2.0.0 pre-release.** `pyproject.toml` takes skellytracker from GitHub at a
  commit SHA. When the pre-release is published, change it to the exact pin of the release,
  sync again, run the phase 1 checks again and add a decision entry.
- **The self-check of the plugin** ([ADR-QJM4](entries/QJM4-the-converter-plugin.md) item 9). The code imports
  `onnxruntime`, and `plugin/pyproject.toml` does not have it. An installed plugin stops there. The rule in
  `AGENTS.md` section 4 does not permit the package. It needs the word of the user.
- **The plugin on other systems.** `systems` in `plugin/pyproject.toml` has only Windows. Run the test host on
  Linux and on a Mac with Apple Silicon, then add each system.
- **A checkpoint of a full training run.** The plugin was tested with short CPU training runs and with the
  published checkpoints. Test a checkpoint of a GPU training run and one of an older mmengine version.
- **A score map for the model of the user.** Fit it on the validation images of the user, in place of the copy.
