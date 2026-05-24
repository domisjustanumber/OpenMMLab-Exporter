"""Compare pth and engine evaluation results. Writes report.md.

Arguments:
  --mode quick|full      Comparison mode
  --pth <file>           Path to pth results (.json for quick, .pkl for full)
  --engine <file>        Path to engine results
  --perf-pth <json>      Performance data for pth run
  --perf-engine <json>   Performance data for engine run
  --threshold <px>       Max per-keypoint pixel deviation (default 1.0)
  --ap-delta <ap>        Max allowed AP drop (default 0.02)
  --report-dir <path>    Directory to write report.md
  --model-name <str>     Model name for report title
  --report-name <str>    Report filename (default: report.md)

Outputs report.md to --report-dir. Exits 1 if any metric exceeds threshold.
"""
import sys, os, json, argparse, pickle
import numpy as np


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _fmt_perf(perf_json):
    if not perf_json or 'eval' not in perf_json:
        return {'num_images': '—', 'total_time_sec': '—', 'images_per_sec': '—', 'precision': '—'}
    e = perf_json['eval']
    prec = e.get('precision', '—')
    batch = e.get('batch_size', 1)
    return {
        'num_images': e.get('num_images', '—'),
        'total_time_sec': f"{e.get('total_time_sec', '—')}s" if isinstance(e.get('total_time_sec'), (int, float)) else '—',
        'images_per_sec': f"{e.get('images_per_sec', '—')}" if isinstance(e.get('images_per_sec'), (int, float)) else '—',
        'precision': f"{prec}" + (f" (batch={batch})" if batch > 1 else ""),
    }


class Reporter:
    def __init__(self):
        self.lines = []
    def w(self, s=''):
        self.lines.append(s)
    def save(self, path):
        with open(path, 'w') as f:
            f.write('\n'.join(self.lines) + '\n')
        print(f'Wrote report to {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=('quick', 'full'))
    parser.add_argument('--pth', required=True)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--perf-pth')
    parser.add_argument('--perf-engine')
    parser.add_argument('--threshold', type=float, default=1.0)
    parser.add_argument('--ap-delta', type=float, default=0.02)
    parser.add_argument('--report-dir', required=True)
    parser.add_argument('--report-name', default='report.md')
    parser.add_argument('--model-name', default='unknown')
    args = parser.parse_args()

    os.makedirs(args.report_dir, exist_ok=True)

    for path in (args.pth, args.engine):
        if not os.path.exists(path):
            print(f'ERROR: {path} not found')
            sys.exit(1)

    r = Reporter()
    r.w(f'# {args.model_name}')
    r.w()

    perf_pth = load_json(args.perf_pth) if args.perf_pth else None
    perf_eng = load_json(args.perf_engine) if args.perf_engine else None
    sys_pth = perf_pth.get('system', {}) if perf_pth else {}
    sys_eng = perf_eng.get('system', {}) if perf_eng else {}
    sys_info = sys_pth if sys_pth.get('gpu_model', 'unknown') != 'unknown' else sys_eng

    pp = _fmt_perf(perf_pth)
    pe = _fmt_perf(perf_eng)

    r.w('## Performance')
    r.w(f'| Metric | PyTorch ({pp["precision"]}) | TensorRT ({pe["precision"]}) | Speedup |')
    r.w('|--------|-----------------------------|-------------------------------|---------|')
    img_p = pp['num_images']
    img_e = pe['num_images']
    ips_p = pp['images_per_sec']
    ips_e = pe['images_per_sec']
    speedup = ''
    if isinstance(perf_pth, dict) and isinstance(perf_eng, dict):
        p_val = perf_pth.get('eval', {}).get('images_per_sec', 0) or 0
        e_val = perf_eng.get('eval', {}).get('images_per_sec', 0) or 0
        if p_val > 0:
            speedup = f'{e_val/p_val:.1f}×'
    r.w(f'| Images | {img_p} | {img_e} | — |')
    r.w(f'| Total time | {pp["total_time_sec"]} | {pe["total_time_sec"]} | {speedup} |')
    r.w(f'| Images/sec | {ips_p} | {ips_e} | {speedup} |')
    vram_p = f'{perf_pth.get("eval", {}).get("vram_mb", 0)} MB' if perf_pth else '—'
    vram_e = f'{perf_eng.get("eval", {}).get("vram_mb", 0)} MB' if perf_eng else '—'
    r.w(f'| VRAM | {vram_p} | {vram_e} | — |')
    r.w()

    # Build stage timings (from run_deploy.py's stages.json)
    stages_path = os.path.join(args.report_dir, 'stages.json')
    if os.path.exists(stages_path):
        build_stages = load_json(stages_path)
        if build_stages:
            r.w('## Build Stages')
            r.w(f'| Stage | Duration (s) |')
            r.w('|-------|-------------|')
            for name in ['pytorch2onnx', 'create_calib_input_data', 'to_backend', 'total_wall_sec']:
                if name in build_stages:
                    label = {'pytorch2onnx': 'pth → ONNX', 'create_calib_input_data': 'Calibration',
                             'to_backend': 'ONNX → TRT', 'total_wall_sec': 'Total (wall clock)'}.get(name, name)
                    r.w(f'| {label} | {build_stages[name]} |')
            # Add validation time to the total
            val_time = 0
            if isinstance(perf_pth, dict) and isinstance(perf_eng, dict):
                val_time = (perf_pth.get('eval', {}).get('total_time_sec', 0) or 0) + \
                           (perf_eng.get('eval', {}).get('total_time_sec', 0) or 0)
            total_prod = build_stages.get('total_wall_sec', 0) + val_time
            if total_prod > 0:
                r.w(f'| **Total time to produce** | **{total_prod:.1f}** |')
            r.w()

    failed = False
    verdicts = []

    if args.mode == 'quick':
        pth_data = load_json(args.pth)
        eng_data = load_json(args.engine)
        if not pth_data or not eng_data:
            print('ERROR: quick mode requires valid JSON files')
            sys.exit(1)

        common = sorted(set(pth_data.keys()) & set(eng_data.keys()))
        if not common:
            print('ERROR: no common image keys between pth and engine results')
            sys.exit(1)

        first_val = pth_data.get(common[0], [])
        is_detection = isinstance(first_val, list) and len(first_val) > 0 and isinstance(first_val[0], list)

        if is_detection:
            # Detection: per-image bbox lists → IoU comparison
            ious = []
            score_deltas = []
            for k in common:
                p_boxes = pth_data.get(k, [])
                e_boxes = eng_data.get(k, [])
                if not p_boxes or not e_boxes:
                    continue
                p_arr = np.array(p_boxes)
                e_arr = np.array(e_boxes)
                for pb in p_arr:
                    best_iou = 0
                    for eb in e_arr:
                        x1 = max(pb[0], eb[0])
                        y1 = max(pb[1], eb[1])
                        x2 = min(pb[2], eb[2])
                        y2 = min(pb[3], eb[3])
                        inter = max(0, x2 - x1) * max(0, y2 - y1)
                        area_p = (pb[2] - pb[0]) * (pb[3] - pb[1])
                        area_e = (eb[2] - eb[0]) * (eb[3] - eb[1])
                        iou = inter / (area_p + area_e - inter + 1e-6)
                        if iou > best_iou:
                            best_iou = iou
                    if best_iou > 0:
                        ious.append(best_iou)
                        if len(pb) >= 5 and len(eb) >= 5:
                            score_deltas.append(abs(pb[4] - eb[4]))

            if not ious:
                print('No overlapping detections to compare')
                sys.exit(1)

            mean_iou = np.mean(ious) if ious else 0
            min_iou = np.min(ious) if ious else 0
            r.w('## Accuracy — Detection IoU')
            r.w(f'| Metric | Value |')
            r.w('|--------|-------|')
            r.w(f'| Mean IoU | {mean_iou:.4f} |')
            r.w(f'| Min IoU | {min_iou:.4f} |')
            r.w(f'| Pairs matched | {len(ious)} |')
            if score_deltas:
                mean_sd = np.mean(score_deltas)
                r.w(f'| Mean score delta | {mean_sd:.4f} |')
            r.w()

            failed = mean_iou < 0.90
            if failed:
                verdicts.append(f'Mean IoU {mean_iou:.4f} < 0.90')
            else:
                verdicts.append(f'Mean IoU {mean_iou:.4f} >= 0.90')
            max_val = min_iou
        else:
            # Pose: per-image keypoint arrays → Euclidean pixel distance
            pth_kpts = {}
            for k in common:
                v = pth_data[k]
                if isinstance(v, list):
                    pth_kpts[k] = v

            eng_kpts = {}
            for k in common:
                v = eng_data[k]
                if isinstance(v, list):
                    eng_kpts[k] = v

            common2 = sorted(set(pth_kpts.keys()) & set(eng_kpts.keys()))
            if not common2:
                print('ERROR: no common image keys with keypoint data between pth and engine results')
                sys.exit(1)

            all_pth = np.array([pth_kpts[k] for k in common2])
            all_eng = np.array([eng_kpts[k] for k in common2])

            num_kpts = all_pth.shape[1] // 3 if all_pth.ndim > 1 else 1
            pth_xy = all_pth.reshape(-1, num_kpts, 3)[..., :2]
            eng_xy = all_eng.reshape(-1, num_kpts, 3)[..., :2]
            diffs = np.sqrt(np.sum((pth_xy - eng_xy) ** 2, axis=-1))

            mean_per = np.mean(diffs, axis=0)
            max_per = np.max(diffs, axis=0)
            std_per = np.std(diffs, axis=0)

            exceeded = 0
            r.w('## Accuracy — Per-Keypoint Deviation')
            r.w(f'| Keypoint | Mean(px) | Max(px) | Std(px) | Status |')
            r.w('|----------|----------|---------|---------|--------|')
            for i in range(min(num_kpts, 25)):
                status = 'OK'
                if max_per[i] > args.threshold:
                    status = 'FAIL'
                    exceeded += 1
                r.w(f'| {i} | {mean_per[i]:.2f} | {max_per[i]:.2f} | {std_per[i]:.2f} | {status} |')
            if num_kpts > 25:
                rem = sum(1 for i in range(25, num_kpts) if max_per[i] > args.threshold)
                exceeded += rem
                r.w(f'| … ({num_kpts - 25} more) | — | — | — | {rem} FAIL |')
            r.w()

            failed = exceeded > 0
            if failed:
                verdicts.append(f'{exceeded}/{num_kpts} keypoints exceed {args.threshold}px threshold')
            else:
                verdicts.append(f'0/{num_kpts} keypoints exceed {args.threshold}px threshold')
            max_val = np.max(diffs) if 'diffs' in dir() else 0

    else:  # full mode
        with open(args.pth, 'rb') as f:
            pth_data = pickle.load(f)
        with open(args.engine, 'rb') as f:
            eng_data = pickle.load(f)

        metrics = {}
        if isinstance(pth_data, dict):
            for k, v in pth_data.items():
                if isinstance(v, (int, float)) and not k.startswith('_'):
                    metrics[k] = v

        if not metrics:
            print('ERROR: no COCO metrics found in pth results')
            sys.exit(1)

        ap_failed = False
        r.w('## Accuracy — COCO Metrics')
        r.w(f'| Metric | PyTorch | TensorRT | Delta | Status |')
        r.w('|--------|---------|----------|-------|--------|')
        for key, pth_val in sorted(metrics.items()):
            eng_val = eng_data.get(key, 0)
            delta = eng_val - pth_val
            status = 'OK'
            if 'AP' in key and abs(delta) > args.ap_delta:
                status = 'FAIL'
                ap_failed = True
            r.w(f'| {key} | {pth_val:.4f} | {eng_val:.4f} | {delta:+.4f} | {status} |')
        # Combined AP+AR score
        ap_key = next((k for k in metrics if 'AP' in k and 'AR' not in k), None)
        ar_key = next((k for k in metrics if 'AR' in k and 'AP' not in k), None)
        if ap_key and ar_key:
            pth_combined = (metrics[ap_key] + metrics[ar_key]) / 2
            eng_combined = (eng_data.get(ap_key, 0) + eng_data.get(ar_key, 0)) / 2
            delta_combined = eng_combined - pth_combined
            r.w(f'| Combined (AP+AR)/2 | {pth_combined:.4f} | {eng_combined:.4f} | {delta_combined:+.4f} | |')
        r.w()

        if ap_failed:
            verdicts.append(f'COCO AP delta exceeds {args.ap_delta}')
            failed = True
        else:
            verdicts.append(f'COCO metrics within AP delta ({args.ap_delta})')

    r.w('## System')
    r.w(f'- CPU: {sys_info.get("cpu_model", "unknown")}')
    r.w(f'- GPU: {sys_info.get("gpu_model", "unknown")}')
    r.w(f'- Driver: {sys_info.get("gpu_driver", "unknown")} · CUDA: {sys_info.get("cuda_version", "unknown")} · TensorRT: {sys_info.get("tensorrt_version", "unknown")}')
    r.w()

    r.w('## Verdict')
    if failed:
        r.w(f'**FAIL** — {"; ".join(verdicts)}')
    else:
        r.w(f'**PASS** — {"; ".join(verdicts)}')

    report_path = os.path.join(args.report_dir, args.report_name)
    r.save(report_path)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
