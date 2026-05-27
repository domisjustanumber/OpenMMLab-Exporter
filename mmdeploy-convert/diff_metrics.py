"""Compare pth and engine evaluation results. Writes report JSON + HTML.

Arguments:
  --mode quick|full      Comparison mode
  --pth <file>           Path to pth results (.json for quick, .pkl for full)
  --engine <file>        Path to engine results
  --perf-pth <json>      Performance data for pth run
  --perf-engine <json>   Performance data for engine run
  --threshold <px>       Max per-keypoint pixel deviation (default 1.0)
  --ap-delta <ap>        Max allowed AP drop (default 0.02)
  --report-dir <path>    Directory to write report files
  --model-name <str>     Model name for report title
  --report-name <str>    Report base name (default: report.json → report.json + .html)

Outputs report JSON and HTML to --report-dir. Exits 1 if any metric exceeds threshold.
"""
import sys, os, json, argparse, pickle
import numpy as np

from report_html import html_path_for, write_model_report
from report_table import (
    add_coco_primary,
    is_pose_model,
    results_columns_for_compare,
    row_from_perf,
)
from perf_report import (
    COCO_VAL_IMAGES,
    merge_perf,
    perf_from_metrics,
)


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _build_stages_section(report_dir, perf_pth, perf_eng):
    stages_path = os.path.join(report_dir, 'stages.json')
    if not os.path.exists(stages_path):
        return []
    build_stages = load_json(stages_path)
    if not build_stages:
        return []
    lines = ['## Build Stages', '', '| Stage | Duration (s) |', '|-------|-------------:|']
    for name in ['pytorch2onnx', 'create_calib_input_data', 'to_backend', 'total_wall_sec']:
        if name in build_stages:
            label = {
                'pytorch2onnx': 'pth → ONNX',
                'create_calib_input_data': 'Calibration',
                'to_backend': 'ONNX → TRT',
                'total_wall_sec': 'Total (wall clock)',
            }.get(name, name)
            lines.append(f'| {label} | {build_stages[name]} |')
    val_time = 0
    if isinstance(perf_pth, dict) and isinstance(perf_eng, dict):
        val_time = (perf_pth.get('eval', {}).get('total_time_sec', 0) or 0) + \
                   (perf_eng.get('eval', {}).get('total_time_sec', 0) or 0)
    total_prod = build_stages.get('total_wall_sec', 0) + val_time
    if total_prod > 0:
        lines.append(f'| **Total time to produce** | **{total_prod:.1f}** |')
    lines.append('')
    return lines


def _system_section(sys_info):
    return [
        '## System',
        f'- CPU: {sys_info.get("cpu_model", "unknown")}',
        f'- GPU: {sys_info.get("gpu_model", "unknown")}',
        f'- Driver: {sys_info.get("gpu_driver", "unknown")} · CUDA: {sys_info.get("cuda_version", "unknown")} · TensorRT: {sys_info.get("tensorrt_version", "unknown")}',
        '',
    ]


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
    parser.add_argument('--report-name', default='report.json',
                        help='Report filename (.json); companion .html is generated')
    parser.add_argument('--model-name', default='unknown')
    args = parser.parse_args()

    os.makedirs(args.report_dir, exist_ok=True)

    for path in (args.pth, args.engine):
        if not os.path.exists(path):
            print(f'ERROR: {path} not found')
            sys.exit(1)

    perf_pth = load_json(args.perf_pth) if args.perf_pth else None
    perf_eng = load_json(args.perf_engine) if args.perf_engine else None
    sys_pth = perf_pth.get('system', {}) if perf_pth else {}
    sys_eng = perf_eng.get('system', {}) if perf_eng else {}
    sys_info = sys_pth if sys_pth.get('gpu_model', 'unknown') != 'unknown' else sys_eng

    prec_p = (perf_pth or {}).get('eval', {}).get('precision', 'fp32')
    prec_e = (perf_eng or {}).get('eval', {}).get('precision', 'engine')
    row_pth = row_from_perf(f'PyTorch ({prec_p})', perf_pth)
    row_eng = row_from_perf(f'TensorRT ({prec_e})', perf_eng)

    failed = False
    verdicts = []
    is_detection = not is_pose_model(args.model_name)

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
        is_detection = (
            isinstance(first_val, list)
            and len(first_val) > 0
            and isinstance(first_val[0], list)
        )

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
            row_eng['quick_iou'] = mean_iou

            failed = mean_iou < 0.90
            if failed:
                verdicts.append(f'Mean IoU {mean_iou:.4f} < 0.90 (min {min_iou:.4f})')
            else:
                verdicts.append(f'Mean IoU {mean_iou:.4f} >= 0.90')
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

            all_pth = np.array([pth_kpts[k] for k in common2], dtype=np.float64)
            all_eng = np.array([eng_kpts[k] for k in common2], dtype=np.float64)

            dim = all_pth.shape[1] if all_pth.ndim > 1 else len(all_pth)
            if dim % 3 == 0:
                num_kpts, coords = dim // 3, 3
            elif dim % 2 == 0:
                num_kpts, coords = dim // 2, 2
            else:
                print(f'ERROR: unexpected keypoint flat length {dim} (expected N×2 or N×3)')
                sys.exit(1)
            pth_xy = all_pth.reshape(-1, num_kpts, coords)[..., :2]
            eng_xy = all_eng.reshape(-1, num_kpts, coords)[..., :2]
            diffs = np.sqrt(np.sum((pth_xy - eng_xy) ** 2, axis=-1))

            mean_per = np.mean(diffs, axis=0)
            max_per = np.max(diffs, axis=0)
            std_per = np.std(diffs, axis=0)

            exceeded = sum(1 for i in range(num_kpts) if max_per[i] > args.threshold)
            mean_px = float(np.mean(diffs))
            row_eng['quick_px'] = mean_px

            failed = exceeded > 0
            if failed:
                verdicts.append(f'{exceeded}/{num_kpts} keypoints exceed {args.threshold}px threshold')
            else:
                verdicts.append(f'0/{num_kpts} keypoints exceed {args.threshold}px threshold')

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

        derived = perf_from_metrics(metrics, COCO_VAL_IMAGES, 'full-pth', 'pth')
        perf_pth = merge_perf(perf_pth, derived)
        eng_derived = perf_from_metrics(
            {k: v for k, v in (eng_data if isinstance(eng_data, dict) else {}).items()
             if isinstance(v, (int, float))},
            COCO_VAL_IMAGES, 'full-engine', 'tensorrt',
        )
        perf_eng = merge_perf(perf_eng, eng_derived)

        eng_metrics = {}
        if isinstance(eng_data, dict):
            for k, v in eng_data.items():
                if isinstance(v, (int, float)) and not str(k).startswith('_'):
                    eng_metrics[k] = v

        add_coco_primary(row_pth, metrics)
        add_coco_primary(row_eng, eng_metrics)
        from coco_metrics_table import pair_ap_ar_metrics
        pth_by = {lb: (ap, ar) for lb, ap, ar in pair_ap_ar_metrics(metrics)}
        eng_by = {lb: (ap, ar) for lb, ap, ar in pair_ap_ar_metrics(eng_metrics)}
        for label in sorted(set(pth_by) & set(eng_by)):
            ap_p, _ = pth_by[label]
            ap_e, _ = eng_by[label]
            if ap_p is not None and ap_e is not None and abs(ap_e - ap_p) > args.ap_delta:
                failed = True
                verdicts.append(f'COCO AP delta exceeds {args.ap_delta} ({label})')
                break
        else:
            verdicts.append(f'COCO metrics within AP delta ({args.ap_delta})')

        if row_eng.get('box_ap') is not None and row_eng.get('ar') is None:
            is_detection = True
        elif row_eng.get('ar') is not None:
            is_detection = False

    row_eng['verdict'] = 'FAIL' if failed else 'PASS'
    row_pth['verdict'] = '—'

    extra = _build_stages_section(args.report_dir, perf_pth, perf_eng)
    extra.extend(_system_section(sys_info))
    extra.extend([
        '## Verdict',
        f'**{"FAIL" if failed else "PASS"}** — {"; ".join(verdicts)}',
        '',
    ])

    result_columns = results_columns_for_compare(is_pose=not is_detection, mode=args.mode)

    report_path = os.path.join(args.report_dir, args.report_name)
    write_model_report(
        report_path,
        args.model_name,
        [row_pth, row_eng],
        result_columns,
        extra_sections=extra,
    )
    print(f'Wrote report to {report_path} and {html_path_for(report_path)}')  # report_path is .json
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
