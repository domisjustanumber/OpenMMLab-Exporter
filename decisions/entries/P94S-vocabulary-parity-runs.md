# P94S — The yolox-person and rtmw-wholebody133 sidecars pass parity with the new sidecar names

**Status:** evidence, 2026-11-12 (the re-export request of the skellytracker spec session).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement. It is the parity result of the new versions of the bundles
`model-yolox-person@openmmlab-exporter` and `model-rtmw-wholebody133@openmmlab-exporter`. ADR-37CD of
skellytracker asks for one committed parity run at the final commit of the host code. The host code
changed in [ADR-V0K7](V0K7-sidecar-vocabulary-in-writers-and-host.md), and the decided parity scripts
read the old sidecar names. Thus two copies of the decided scripts read the new names. The gates, the
tolerances and the workers do not change. Both runs pass each gate, and each negative control fails.

## Evidence

- Scripts: [`yolox_person_parity_vocabulary.py`](../scripts/yolox_person_parity_vocabulary.py) (a copy
  of `yolox_person_parity.py`) and [`rtmw_parity_vocabulary.py`](../scripts/rtmw_parity_vocabulary.py) (a
  copy of `rtmw_parity.py`), with the unchanged workers `yolox_person_parity_worker.py` and
  `rtmw_parity_worker.py`. The copies change only the key reading (`object.decode`, `object.classes`,
  `min_score`, `keypoint.decode`, `affine_crop`) and the default output folder. The yolox copy also
  checks the verification batches 1, 2 and 6 in G6. The decided script checked 1, 2 and 4, from the
  time before [ADR-Z6J3](Z6J3-verification-batches-1-2-3-6.md). The G6 rule text names no batch.
  The `script` field of each results file keeps the literal of the decided script. The `scripts`
  record of the file names the copy.
- Host code: the code of [ADR-V0K7](V0K7-sidecar-vocabulary-in-writers-and-host.md) (commit
  `dd8a72d9730aea0cfff088da7f7b034f6d4717d2`). The later commits change only these scripts.
- Environments: the image `df-dcab32049439` (mmdet 3.3.0 and mmpose 1.3.2), and on the host
  onnxruntime-gpu 1.31.1 on CUDA with TF32 on. The sidecars are the hand-over drafts at `dd8a72d`:
  yolox SHA-256 prefix `e46f1600`, rtmw `bdcda365`. Both are byte-identical to the examples of
  skellytracker `bae63cf`.
- yolox-person: the run at commit `c0592d979b103b0c9a3cda3d8845767fe6c77739` (2026-11-12T18:02:06Z),
  with no tracked change. `gates_pass` true, `controls_all_fail` true, `all_pass` true. This includes
  G6 on the batch report of the hand-over (SHA-256 prefix `7a78b9e2`). The first run at `6bc3009`
  failed only G6, on the missing batch 4 tuples. Result file (not tracked): SHA-256 prefix `66bba2c6`.
- rtmw-wholebody133: the run at commit `6bc3009927541185e9dc80c4480aad4ed27f674d`
  (2026-11-12T17:58:45Z), all five sizes in fp32 and fp16, with no tracked change. `gates_pass` true,
  `controls_all_fail` true, `all_pass` true, `scripts_committed_unchanged` true. Batch report SHA-256
  prefix `9bb03c7b`. Result file (not tracked): SHA-256 prefix `b6539cbd`.

## Not repeated

- A decided parity script reads the sidecar keys of its time. After a sidecar rename, copy the script
  and change only the key reading. Do not edit the decided script.
