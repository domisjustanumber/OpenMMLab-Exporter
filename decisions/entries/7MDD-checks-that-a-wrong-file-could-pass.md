# 7MDD — Checks that a wrong file could pass are stricter, and an output names a commit that holds all of its code

**Status:** accepted, 2026-12-30 (user, relayed by the coordinating session: a strict code review of each repository, and "fix
any issues it finds"; no PR).

## Decision

1. **Raw limit of a detector.** The parity run of an object detector fails when the largest raw difference of the fp32 file
   from the upstream model is above `RAW_LIMIT`: 0.05 for boxes and 0.0001 for scores. The final limit does not change: it is
   the export error, as [ADR-0XHV](0XHV-parity-yolox-and-rtmw.md) says. The fp16 file has no such gate, because
   `checks.fp16` compares it with the fp32 file.
2. **Lost points in step 9 of the score map.** `checks.score_map` counts the points that are in the fit set of the fp32 file
   and have an fp16 score that is not finite. One such point fails the file. The recipe and the limits of the
   step do not change.
3. **The code of an output.** `head_of_clean_code()` also examines `plugin/openmmlab_plugin` and `docker`. The export and the
   parity run use the networks of the plugin ([ADR-QJM4](QJM4-the-converter-plugin.md)), and the Dockerfile gives the export
   image. The fields file uses the same check, and the command gets the skellytracker checkout as an argument.
4. **The checkpoints.** The export stops when a file in `weights/` does not have the SHA-256 of its adapter.
5. **The tracked files.** A test compares the sidecars and the lineage records of `exports/` with the values of the code.
6. **The last good payload.** The parity run and the writer of input B make the full new folder first. Then the new folder
   takes the place of the old one.
7. **fp32 on a GPU.** `checks.fp16 fp32` does the comparison of skellyspecs ADR-JVH3: the fp32 file on a GPU EP against the
   same file on the CPU EP, with the limits of the fp16 comparison. It refuses a batch with two equal inputs, and a number of
   inputs that does not fill each batch.

## Reason

- Item 1: the package and the final limit use the same ONNX file. Thus an export error makes its own limit larger. A made file
  with each box 50 px away passed.
- Item 2: a score that is NaN is not in the fit set, so no limit sees it. A made run with 75 % of the scores NaN passed.
- Item 3: since the plugin has the networks, a change of them that is not in a commit did not stop the parity run.
- Item 5: five changed values in the tracked files passed all tests.

## Evidence

No published file changes. The tests in `tests/` have a made case for each item from 1 to 6.

The parity run of `yolox-person` ran one time with item 1, on 2026-12-31, on the 6 sizes and 17 images. All
passed. The largest raw difference of an fp32 file was 0.00089 for boxes and 0.000023 for scores.

Item 7 ran one time, on 2026-12-31, on the 25 b3 fp32 files, on `trt-rtx`, `cuda` and `directml` of an NVIDIA GeForce RTX 3070 with
ONNX Runtime 1.30.0: `uv run python -m openmmlab_exporter.checks.fp16 fp32 <family> exports <coco> trt-rtx,cuda,directml 100`.
Each of the 75 comparisons passed, with 117 images for a detector and 153 persons for a point model. No node ran on the CPU EP, and no
input was lost. The largest values of a family and EP, in the order of the limits 0.05 and 10 %:

| Family | `trt-rtx` | `cuda` | `directml` |
|---|---|---|---|
| `yolox-person` | 0.00036, 0.30 % | 0.000097, 0.46 % | 9.3e-08, 0 % |
| `rtmpose-coco17-body7` | 0.0013, 0.88 % | 0.0011, 0.69 % | 1.2e-06, 0 % |
| `rtmpose-halpe26` | 0.0018, 1.08 % | 0.0018, 0.98 % | 1.5e-06, 0 % |
| `rtmw-wholebody133` | 0.0012, 1.01 % | 0.0012, 0.98 % | 5.5e-07, 0 % |

## Alternatives rejected

- The raw limit also for fp16: the recorded raw error of the scores is up to 0.015, with a limit of 0.002, and the files pass
  the comparison with fp32 on each GPU EP.
