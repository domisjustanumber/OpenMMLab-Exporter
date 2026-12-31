# B355 — The plugin reads less of a checkpoint, compares more strictly, and shares its code with the other converters

**Status:** accepted, 2026-12-30 (user, relayed by the coordinating session: a strict code review of each repository, "fix
any issues it finds", and one plugin interface for all converters; no PR).

This entry is for version 0.1.1 of the plugin. It adds to [ADR-QJM4](QJM4-the-converter-plugin.md) and
[ADR-58GP](58GP-onnx-runtime-in-the-plugin.md). Items 3 and 4 replace the limit of ADR-QJM4 item 9.

## Decision

1. **Only the parts of the network.** `checkpoint.py` keeps only the keys of `PARTS` from the model of a config. It drops each
   other key, for example `metainfo`. It drops `init_cfg` from each part. A picture step in a test pipeline that FreeMoCap does not do stops the import.
2. **No change of an allowed function.** The reader puts each allowed Python function in an object that a pickle cannot
   change. The zip reader of torch, not the one of Python, finds a TorchScript file.
3. **The limit of the fp32 file.** The largest difference of an output is at most 1e-4 of (its largest value + 0.01).
   The plugin tells the user the largest difference.
4. **An fp16 file.** The plugin also writes an fp16 file. The nodes `Pow` and `ReduceSum` stay float32. The plugin does not write
   the file when a number in the network is above 32752. It deletes the file when more than 1 % of the values of an
   output differ by more than 5 % of the largest value. The import continues with the fp32 file, and the user gets a notice.
5. **A wrong answer.** An answer that the user can correct shows the screen again with the reason. It does not end the import.
6. **The shared kit.** `freemocap-plugin-kit` 0.1.0.dev3 gives the names, the licences, the places of the files, the pipeline of a
   detector and the zip. `tools/pack_plugin.py` is deleted.
7. **Linux.** `systems` has `linux-x86_64`.
8. **Tests.** `tests/plugin_env.py` runs in the environment of the plugin. `tests/test_plugin.py` starts it, and starts the plugin in
   the test host. A CI job installs that environment.

## Reason

- Item 1: mmpose opens the file that `metainfo` names with `mmengine.Config.fromfile`, which runs it
  ([code](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/datasets/utils.py)).
  A prepared checkpoint ran a Python file in this way in version 0.1.0.
- Item 2: a pickle can set attributes on a function of torch, and torch then writes a text file to a path that the
  pickle gives. A zip comment can hide a TorchScript file from the `zipfile` module.
- Item 3: a detector gives scores of about 1e-4 for noise. The old limit used at least 1 as the largest value. So it accepted a
  detector with zeros in its class layer.
- Item 4: ONNX Runtime on a CPU calculates fp16 nodes in float32. So the comparison does not show each number that is too large,
  and the plugin measures the numbers in the fp32 file.

## Evidence

- `tests/plugin_env.py` has a made file for each fault of items 1 to 4, and none runs code or writes a file.
- On Windows, 9 imports passed in the test host with the checks of skellytracker, and it gave no advice. The fp32 files of
  5 of them are equal to the files of version 0.1.0. The largest difference was 0.0013 % of the largest value.
- [`plugin_files_gpu.py`](../scripts/plugin_files_gpu.py) compared 9 fp32 files and their 9 fp16 files, of 6 imports, with the
  fp32 file on the CPU EP. It ran one time, on 2026-12-31, on an NVIDIA GeForce RTX 3070 with ONNX Runtime 1.30.0, in a form
  with fixed paths. The input was one batch of random numbers. In all 54 comparisons, no value differed by more than 5 % of
  the largest value. The largest difference, for fp32 and fp16: 2.6 % and 3.9 % on `trt-rtx`, 1.4 % and 2.4 % on `cuda`,
  0.0011 % and 4.2 % on `directml`.
- The coordinating session converted a model with version 0.1.0 on Linux, in a container with no GPU (reported, not repeated here).

## Open work

[`open-work.md`](../open-work.md) has the items of the plugin.
