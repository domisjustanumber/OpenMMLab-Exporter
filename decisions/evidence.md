# Decision log: evidence entries

<!-- kit:evidence-intro -->
These entries are `evidence`: measurements. They are not in the read path. Scan these rows before
you make a measurement, and read the entries that apply ([Rules](README.md#rules)). An entry that an
accepted entry uses, or that a later measurement replaces, is in [historical.md](historical.md).
<!-- /kit -->

### Evidence

| # | Decision | Status |
|---|----------|--------|
| [SW09](entries/SW09-rtmw-score-map-fit.md) | `rtmw-wholebody133` `l-256` score map, score-map-fit-v1: size pair, `body` and `feet` pairs, ECE 0.0071, fp16 check passes | evidence |
| [0XHV](entries/0XHV-parity-yolox-and-rtmw.md) | Parity of `yolox-person` `m` and `rtmw-wholebody133` `l-256` through the package on the CPU EP; gates; reference files `parity/` | evidence |
| [CVN8](entries/CVN8-rtmw-m-score-map-fit.md) | `rtmw-wholebody133` `m` score map, score-map-fit-v1: size pair, `body` and `feet` pairs, ECE 0.0062, fp16 check passes | evidence |
| [537T](entries/537T-rtmw-m-graph-final-files-and-parity.md) | `rtmw-wholebody133` `m`: graph facts equal `l-256`; final files pass; parity of `m` and `yolox-person` `m` again | evidence |
| [462N](entries/462N-rtmw-l-256-and-l-384-score-map-fit.md) | `rtmw-wholebody133` `l-256` and `l-384` score maps, score-map-fit-v1: ECE 0.0071 and 0.0216, fp16 check passes; `l-256` equals SW09 | evidence |
| [BRB1](entries/BRB1-rtmw-l-sizes-graph-final-files-and-parity.md) | `rtmw-wholebody133` `l-256` and `l-384`: graph against `m` (l-384 shapes only, accepted); final files pass; parity of the three sizes passes | evidence |
| [XP23](entries/XP23-rtmw-x-and-yolox-sizes-final-files-fits-and-parity.md) | `rtmw-wholebody133` `x-256`, `x-384` and five more `yolox-person` sizes: final files, score maps, parity; no fp16 overflow on the GPU EPs | evidence |
| [XWZ1](entries/XWZ1-rtmw-and-yolox-overflow-test-fp16-comparison-and-final-parity.md) | `rtmw-wholebody133` and `yolox-person`, each size: overflow test, fp16 against fp32 on the GPU EPs, parity at the final commits | evidence |
| [A51A](entries/A51A-yolox-overflow-test-and-fp16-comparison-on-17-parity-images.md) | `yolox-person`, each size: overflow test and fp16 against fp32 on the GPU EPs, on all 17 parity images | evidence |
| [0JVJ](entries/0JVJ-rtmpose-fits-fp16-checks-batch-check-and-parity.md) | `rtmpose-coco17-body7` and `rtmpose-halpe26`, each size: score-map fits, overflow test, fp16 against fp32, parity, batch check | evidence |
| [BF7B](entries/BF7B-final-runs-with-the-gpu-limits-of-an-fp16-file.md) | The four families, each size: fp16 against fp32 with the GPU limits of skellyspecs ADR-V59Y, batch check and parity at the commits of ADR-TA7S | evidence |
| [G0WY](entries/G0WY-the-fp16-files-on-directml-on-an-rtx-3070.md) | The four families: fp16 on `directml` on an RTX 3070; step 9 on `cuda`, `trt-rtx` and `directml`; RTMW `x-256` and `x-384` lose persons on `directml` | evidence |
| [A3GM](entries/A3GM-directml-on-an-intel-gpu-and-the-speed-of-fp32-on-directml.md) | `directml` on an Intel UHD 770: RTMW `x-384` fp16 loses the same persons, and fp32 is wrong after the first person of a batch; fp32 and fp16 speed | evidence |
| [7R5N](entries/7R5N-lost-inputs-batch-check-and-parity-at-the-final-pair.md) | The fp16 files of the four families lose no input on `cuda` and `trt-rtx`; batch check and parity at the commits of WBY3 | evidence |
| [GSM8](entries/GSM8-batch-check-and-parity-with-the-accepted-review-answers.md) | Batch check and parity of the four families at the commits of G9SM: the same values and array files as in 7R5N | evidence |
| [V5NJ](entries/V5NJ-an-export-environment-with-no-container.md) | The four families: a plain Python 3.11 environment on Windows, with no container, gives the same fp32 files as the container | evidence |
