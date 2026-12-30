# V5NJ — A plain Python 3.11 environment on Windows gives the same ONNX files as the export container

**Status:** evidence, 2026-12-30 (the user approved the trial and its downloads; no PR).

## Decision

This trial changes no decision. The export environment is still the container of
[ADR-Z73T](Z73T-export-environment.md). The trial answers a question of the plan for a converter plugin: can a plugin export an
OpenMMLab model with no Docker?

## Evidence

One Windows 11 PC, one run of the final script for each size, Python 3.11.16, no container, no compiler, CPU only. The
[package list](../evidence/V5NJ-packages.txt) has torch 2.0.0, mmcv 2.1.0, mmdet 3.3.0, mmpose 1.3.2 and onnx 1.13.1, as the
container has. It takes 1.3 GB on the disk.

- **The files.** [`no_container_export.py`](../scripts/no_container_export.py) exported 37 fp32 files: batch 3 of the 25 sizes, and
  batches 1, 2 and 6 of the first size of each family. The SHA-256 of 37 of 37 is that of `lineage.json`. The other 63 fp32 files
  were not exported. The host makes the fp16 files from the fp32 files, with no container, so this trial did not make them.
- **Time.** With two exports at a time and two threads each, an export takes 0.5 s to 12.4 s, and the median is 2.5 s. Five
  exports at a time stopped with a memory error on a PC with other work.
- **Only the checkpoint.** 22 of the 25 checkpoints hold the config of the model. The other 3 are distilled RTMW models
  (`m`, `l-256`, `l-384`). They hold the config of the distiller, so the script read the config file in the installed mmpose
  package. Each pose checkpoint also holds its point names and its skeleton in `meta.dataset_meta`.
- **The checkpoint can run code.** The script unpickles with an allow-list of 8 names. The weights are equal to those of a full
  `torch.load` for 25 of 25 checkpoints. A made checkpoint with a function call is refused in the two file formats of torch.
  `weights_only=True` of torch 2.0.0 is not sufficient: it refuses the numpy values in `meta`.
- **The config can run code, also when it is read as data.** The script reads the config text with no `exec`. The result is equal to
  that of `Config.fromstring` for 25 of 25 checkpoints. But mmengine 0.10.7 imports and calls each dotted name in a `type`: a model
  config with the type `subprocess.getoutput` ran its command. So the script also has an allow-list of model types.
- **Two config styles.** The RTMW `x` checkpoints have the newer style, with class paths as types. mmpose refuses its own
  `torch.nn.SiLU` there, so the script changes it to `SiLU`.
- **Parity.** The upstream side of the parity run, in this environment, passes for `rtmpose-coco17-body7` `t` in fp32 and fp16.
  The array files have other bytes than the recorded ones. The OpenCV versions are different.
- **The lock file.** `uv lock` gives a hash for each package for Windows, macOS on Apple Silicon and Linux. The mmcv index has no
  hashes, so mmcv needs a direct link to its wheel for each system. `chumpy` has only a source package. mmpose 1.3.2 does not
  import it, so an override leaves it out.

Not measured: a run on a Mac or on Linux, and a checkpoint of a real training run of a user. Such a checkpoint can hold the state
of the optimizer and the training log, which need more names than the 8. A model with a type
that is not in the list of the four families is refused.
