# 0032 — RTMW-L config pairing, and the backbone checkpoints are not needed

**Status:** accepted, 2026-10-21. Fixes a bug from before the migration.

## Decision

1. **Each RTMW checkpoint uses the config that the upstream metafile pairs it with**
   (mmpose v1.3.2 `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml`):

   | Size | Config | Checkpoint |
   |---|---|---|
   | m | `rtmw-m_8xb1024-270e_cocktail14-256x192.py` | `rtmw-dw-l-m_…-256x192` |
   | l-256 | `rtmw-l_8xb1024-270e_cocktail14-256x192.py` (was `rtmw-x_8xb704`) | `rtmw-dw-x-l_…-256x192` |
   | x-256 | `rtmw-x_8xb704-270e_cocktail14-256x192.py` | `rtmw-x_…-256x192` |
   | l-384 | `rtmw-l_8xb320-270e_cocktail14-384x288.py` (was `rtmw-x_8xb320`) | `rtmw-dw-x-l_…-384x288` |
   | x-384 | `rtmw-x_8xb320-270e_cocktail14-384x288.py` | `rtmw-x_…-384x288` |

   `tests/test_rtmw.py::test_each_checkpoint_uses_its_upstream_config` pins these pairs.

2. **The four `init_cfg` backbone checkpoints are never read** by an export or a source pass:
   `cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth`,
   `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth`,
   `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth`,
   `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth` (about 578 MB).
   The export loads the full model checkpoint after the model is built, and test mode does not call
   `init_weights()`. They can leave the manifest and the image (plan D25 point 3).

## Context

The legacy registry (`exporter/models.py`) loaded the `rtmw-dw-x-l` (L) checkpoints into the RTMW-X
configs. The X architecture does not match the L state dict. mmengine loads non-strictly and printed
no warning, so the unmatched parameters kept their random initialisation. The new `rtmw` adapter
copied the registry, and its test pinned the wrong pairs. No RTMW-L artifact was evaluated, because
RTMW has no accuracy pass (D6). The backbone check found the bug.

## Evidence

All runs: the published image `df-dcab32049439` (`sha256:dd6caa8d…`), or a local scratch image with
the four backbone files removed and `docker run --network none`. The scratch container also checked
that the four files were absent and that `download.openmmlab.com` was unreachable. Values are the
first 16 hex digits of the exported graph's SHA-256.

**The wrong pairing is not deterministic** (RTMW-L 384x288 with the X config):

| Run | SHA-256 |
|---|---|
| full image, run 1 | `e91c67acb53a0bd3` |
| full image, run 2 | `a8bc7509440146f1` |

The two graphs have the same nodes and the same initializer names, but different initializer values.
On the same random input, their outputs differ by up to 2.86 (`simcc_x`) and 2.20 (`simcc_y`).

**The correct pairings are deterministic and do not read the backbones:**

| Case | Full image, run 1 | Full image, run 2 | Scratch image, no network |
|---|---|---|---|
| RTMW l-384 (`rtmw-l` config) | `d0837b715c0ce394` | `d0837b715c0ce394` | `d0837b715c0ce394` |
| RTMW l-256 (`rtmw-l` config) | `e1fdeb623de230a6` | `e1fdeb623de230a6` | `e1fdeb623de230a6` |
| RTMW x-384 | `2a8a38678a77eade` | `2a8a38678a77eade` | `2a8a38678a77eade` |

A sub-agent run (script and logs kept outside the repository) gave equal mmdeploy-export SHA-256 with
and without the backbones for rtmdet-person nano (`195772fd…`) and medium (`172bad21…`), RTMW m
(`00aa0597…`) and x-256 (`3312bdb1…`), and RTMO s (`87373d31…`, confirmed again in a container that
checked the files were absent). A 200-image `tools/test.py` source pass (rtmdet-person nano, batch 3)
gave the same twelve metrics with both images (AP 0.42061).

## Follow-up: upstream URLs restored (2026-10-21)

The four configs that named `/data/pth/<backbone>` now keep the upstream `checkpoint=` lines of
mmpose v1.3.2. The lines were copied from `/root/workspace/mmpose` in the image, not typed:

| Config | Change |
|---|---|
| `rtmdet_m_640-8xb32_coco-person.py` | The upstream `checkpoint = '…cspnext-m…'` variable and `init_cfg` line. The file now equals upstream. |
| `rtmw-m_8xb1024-270e_cocktail14-256x192.py` | The upstream two-line URL. |
| `rtmw-x_8xb704-270e_cocktail14-256x192.py` | The upstream two-line URL. |
| `rtmw-x_8xb320-270e_cocktail14-384x288.py` | The upstream two-line URL, and the upstream `decode_visibility=True` in `codec`. The local copy had lost this line, and `CONFIG_SOURCES.md` did not list the change. |

The RTMW configs keep only the two documented changes: the `mmpose::` `_base_` and the val image
prefix. The config SHA-256 changes, so the export and source keys of these models change.

Evidence: exports at batch 1, fp32, with the published image `df-dcab32049439` and
`docker run --network none` on every worker container. The mmdeploy-export SHA-256 (first 16 hex
digits, from the creation records) is equal to the values above:

| Case | mmdeploy-export SHA-256 | Earlier value |
|---|---|---|
| rtmdet-person medium | `172bad2101b7e4ee` | `172bad21…` |
| RTMW m | `00aa05970c82c3ff` | `00aa0597…` |
| RTMW x-256 | `3312bdb199bddaf0` | `3312bdb1…` |
| RTMW x-384 (with `decode_visibility=True`) | `2a8a38678a77eade` | `2a8a38678a77eade` |

The init_cfg URL and the codec `decode_visibility` flag do not change the exported graph.

The config SHA-256 is a hash of the working-tree bytes. The RTMO configs were CRLF in a Windows
checkout with `core.autocrlf=true`, so their keys depended on the checkout. `.gitattributes` now
sets `eol=lf` for `mmdeploy-convert/model_cfgs/*.py` and `deploy_cfgs/*.py`, as in upstream.

## Consequences

- The RTMW-L artifacts in the 2026-10-21 pose smoke run (`l-256`, `l-384`) are wrong. Export them
  again.
- The removal of the four backbones from `download_files.py` and from the image is still to do. It
  changes the image, so the next build publishes a new `df-<sha>` image.

## Not repeated

- **A byte hash cannot show that a config does not need a file when the export is not
  deterministic.** First check that two runs on the same image give the same hash. Then compare.
- **Non-strict checkpoint loading hides an architecture mismatch.** If two exports of the same
  checkpoint differ, suspect random weights before anything else.
- **Do not copy a pairing from the legacy registry without checking the upstream metafile.**
